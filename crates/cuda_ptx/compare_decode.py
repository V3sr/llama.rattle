"""Manual byte comparisons against a trusted pre-change PTX revision.

Run from the repository root under a GPU lease, passing the reference Git
revision. Requires NumPy and the driver. Prints one JSON record per case.
"""
import ctypes as ct
import json
import sys

import numpy as np

import compare_attention as cuda


class Buffers:
    def __init__(self):
        self.ptrs = []

    def upload(self, array):
        ptr = ct.c_uint64()
        cuda.call("MemAlloc_v2", ct.byref(ptr), ct.c_size_t(array.nbytes))
        self.ptrs.append(ptr)
        cuda.call("MemcpyHtoD_v2", ptr, ct.c_void_p(array.ctypes.data), ct.c_size_t(array.nbytes))
        return ptr

    def run(self, module, name, grid, rows, threads, *args):
        func = ct.c_void_p()
        cuda.call("ModuleGetFunction", ct.byref(func), module, name.encode())
        params = [ct.c_int(v) if type(v) is int else v for v in args]
        slots = (ct.c_void_p * len(params))(*(ct.addressof(x) for x in params))
        cuda.call("LaunchKernel", func, grid, rows, 1, threads, 1, 1, 0, None, slots, None)

    def read(self, ptr, size):
        dst = ct.create_string_buffer(size)
        cuda.call("MemcpyDtoH_v2", dst, ptr, ct.c_size_t(size))
        return dst.raw

    def close(self):
        for ptr in self.ptrs:
            cuda.call("MemFree_v2", ptr)


def check(ref):
    rng = np.random.default_rng(707)
    errors = 0

    def compare(name, old, new):
        nonlocal errors
        diff = int(np.count_nonzero(np.frombuffer(old, np.uint8) != np.frombuffer(new, np.uint8)))
        errors += diff
        print(json.dumps(dict(case=name, bytes=len(old), unequal_bytes=diff)), flush=True)

    def modules(name):
        return [cuda.module(f"ptx/sm86_{name}.ptx", rev) for rev in (ref, None)]

    def floats(size):
        return buf.upload(rng.standard_normal(size, dtype=np.float32))

    def empty(size):
        return buf.upload(np.zeros(size, np.uint8))

    # Include partial prompt tiles, local ring wrap, draft noise and injection.
    dense = modules("dense_gqa")
    for rows, live, heads, kv, mode, pos, window in [
        (1, 1, 32, 2, 0, 65536, 2048), (16, 16, 32, 2, 0, 2110, 2048),
        (128, 5, 32, 2, 0, 2021, 2048), (16, 16, 32, 8, 0, 4123, 0),
        (64, 19, 32, 8, 0, 1024, 0), (16, 0, 0, 8, 2, 122, 0),
        (16, 3, 0, 8, 2, 122, 0), (16, 16, 32, 8, 1, 199, 0),
    ]:
        buf = Buffers()
        hybrid = int(window > 0)
        step = buf.upload(np.array([0, pos, pos % 2112, live], np.int32))
        valid = buf.upload(np.array([live], np.int32))
        size_q = max(1, rows * heads * 256)
        size_k = (2112 if window else pos + rows) * kv * 256
        table = floats(rows * 128)
        for layer in range(2):
            x = floats(rows * (heads * (1 + hybrid) + 2 * kv) * 128)
            qw, kw = floats(128), floats(128)
            outputs = []
            for index, mod in enumerate(dense):
                q, k, v = empty(size_q), empty(size_k), empty(size_k)
                theta = -1 if index and layer else 500000
                buf.run(mod, "qk_norm_rope_kv_store", heads + 2 * kv, rows, 64,
                        x, qw, kw, step, q, k, v, heads, kv, mode, window,
                        ct.c_float(1e-5), ct.c_double(theta), hybrid, valid, *([table] if index else []))
                outputs.append(buf.read(q, size_q) + buf.read(k, size_k) + buf.read(v, size_k))
            compare(f"rope rows={rows} live={live} pos={pos} layer={layer}", *outputs)
        buf.close()

    fused = modules("glimmer_fused")
    for width in (4096, 6656):
        for rows in (1, 16, 64, 128):
            buf = Buffers()
            size = width * rows
            initial = rng.standard_normal(size, dtype=np.float32)
            branch, post, norm = floats(size), floats(width), floats(width)
            outputs = []
            for mod in fused:
                res, tap = buf.upload(initial), empty(size * 8)
                q, sc, sums = empty(size), empty(size // 128), empty(size // 64)
                eps = ct.c_float(1e-5)
                if width == 6656:
                    buf.run(mod, "post_res_quant", rows, 1, 256, branch, post, norm, res,
                            width, ct.c_float(1e-8), eps, q, sc, sums, tap, 2 * width)
                else:
                    buf.run(mod, "res_rms_quant", rows, 1, 256, res, branch, norm, tap,
                            0, 2 * width, rows, width, eps, q, sc, sums)
                outputs.append(buf.read(res, size * 4) + buf.read(tap, size * 8) +
                               buf.read(q, size) + buf.read(sc, size // 128) + buf.read(sums, size // 64))
            compare(f"residual width={width} rows={rows}", *outputs)
            buf.close()

    # Compare the entire quantized FFN input, including scales and group sums.
    imma = modules("w4a8_imma")
    buf = Buffers()
    k, ff = 6656, 19968
    codes = rng.integers(-127, 128, k, dtype=np.int8)
    weights = buf.upload(rng.integers(0, 256, k * ff, dtype=np.uint8))
    so = rng.uniform(.001, .1, (k * ff // 128, 2)).astype(np.float16)
    so[:, 1] = rng.uniform(-10, -4, len(so))
    inputs = [buf.upload(codes), buf.upload(rng.uniform(.001, .1, k // 256).astype(np.float16)),
              buf.upload(codes.reshape(-1, 256).sum(axis=1, dtype=np.float32)), weights, buf.upload(so)]
    outputs = []
    for index, mod in enumerate(imma):
        q, sc, sums = empty(ff), empty(ff // 128), empty(ff // 64)
        if index == 0:
            tmp = empty(8 * ff)
            buf.run(mod, "w4a8_gemv", 2 * ff // 32, 1, 128, *inputs, tmp, 2 * ff, k)
            buf.run(fused[0], "swiglu_quant", ff // 256, 1, 256, tmp, 1, ff, q, sc, sums)
        else:
            buf.run(mod, "w4a8_swiglu_one", ff // 256, 1, 1024, *inputs, k, ff, q, sc, sums)
        outputs.append(buf.read(q, ff) + buf.read(sc, ff // 128) + buf.read(sums, ff // 64))
    compare("swiglu rows=1", *outputs)
    buf.close()
    for k in (4096, 12288):
        buf = Buffers()
        codes = rng.integers(-127, 128, (16, k), dtype=np.int8)
        weights = buf.upload(rng.integers(0, 256, k * 2048, dtype=np.uint8))
        so = rng.uniform(.001, .1, (k * 16, 2)).astype(np.float16)
        so[:, 1] = rng.uniform(-10, -4, len(so))
        inputs = [buf.upload(codes), buf.upload(rng.uniform(.001, .1, k // 16).astype(np.float16)),
                  buf.upload(codes.reshape(-1, 256).sum(axis=1, dtype=np.float32)), weights, buf.upload(so)]
        outputs = []
        for mod, kernel, grid, threads in [(imma[0], "w4a8_imma_split", 82, 224),
                                           (imma[1], "w4a8_imma_4096", 64, 1024)]:
            out = empty(16 * 4096 * 4)
            buf.run(mod, kernel, grid, 1, threads, *inputs, out, 4096, k)
            outputs.append(buf.read(out, 16 * 4096 * 4))
        compare(f"imma rows=16 n=4096 k={k}", *outputs)
        buf.close()

    return errors


if __name__ == "__main__":
    cuda.driver = ct.WinDLL("nvcuda") if sys.platform == "win32" else ct.CDLL("libcuda.so.1")
    cuda.call("Init", 0)
    context = ct.c_void_p()
    cuda.call("CtxCreate_v2", ct.byref(context), 0, 0)
    try:
        sys.exit(int(check(sys.argv[1]) != 0))
    finally:
        cuda.call("CtxDestroy_v2", context)
