"""GPU regression for packed Muse split attention. Run from root under GPU lock.

For short contexts identity V exposes the causal attention distribution
directly, so KL is measured on token probabilities, not on hidden states.
For longer contexts compare normalized attention vectors on random V.
"""
import ctypes as ct
import json
import sys

import numpy as np

import compare_attention as cuda


def invoke(module, name, grid, args, outputs, threads, shared):
    function = ct.c_void_p()
    cuda.call("ModuleGetFunction", ct.byref(function), module, name.encode())
    if shared:
        cuda.call("FuncSetAttribute", function, 8, shared)
    pointers = []
    params = []
    try:
        for arg in args:
            if isinstance(arg, np.ndarray):
                assert arg.flags.c_contiguous
                ptr = ct.c_uint64()
                size = ct.c_size_t(arg.nbytes)
                cuda.call("MemAlloc_v2", ct.byref(ptr), size)
                pointers.append(ptr)
                cuda.call("MemcpyHtoD_v2", ptr, ct.c_void_p(arg.ctypes.data), size)
                params.append(ptr)
            else:
                params.append(ct.c_int(arg))
        slots = (ct.c_void_p * len(params))(*(ct.addressof(v) for v in params))
        x, y = grid
        cuda.call("LaunchKernel", function, x, y, 1, threads, 1, 1, shared, None, slots, None)
        for index in outputs:
            output = args[index]
            cuda.call("MemcpyDtoH_v2", ct.c_void_p(output.ctypes.data), params[index],
                      ct.c_size_t(output.nbytes))
    finally:
        for ptr in pointers:
            cuda.call("MemFree_v2", ptr)


def launch(module, name, grid, args, shape, shared=0):
    output = np.full(shape, np.nan, np.float32)
    invoke(module, name, grid, [*args, output], [-1], 512, shared)
    return output


def gated(module, parts, gates, step, sentinel):
    rows, _, splits, _ = parts.shape
    outputs = [np.full((rows, width), sentinel, np.uint8) for width in (4096, 32, 64)]
    invoke(module, "flashdecode_gate_quant", (16, rows),
           [parts, gates, 32, splits, 8704, 4608, *outputs, step], [6, 7, 8], 256, 0)
    return np.concatenate(outputs, axis=1)


def pack(x, size):
    groups = x.astype(np.float32).reshape(-1, 32)
    packed = np.empty((len(groups), size), np.uint8)
    meta = packed.view(np.float16)
    if size == 20:
        lo = groups.min(axis=1)
        scale = (groups.max(axis=1) - lo) / 15
        codes = np.rint((groups-lo[:, None]) / np.where(scale > 0, scale, 1)[:, None])
        codes = np.clip(codes, 0, 15).astype(np.uint8)
        meta[:, 1] = lo
        packed[:, 4:] = codes[:, ::2] | (codes[:, 1::2] << 4)
    else:
        scale = np.abs(groups).max(axis=1) / 127
        codes = np.rint(groups / np.where(scale > 0, scale, 1)[:, None])
        packed[:, 2:] = np.clip(codes, -127, 127) + 128
    meta[:, 0] = scale
    return packed


def combine(parts):
    mass = parts[..., 129]
    assert np.isfinite(mass).all() and (mass >= 0).all()
    peak = np.where(mass > 0, parts[..., 128], -np.inf)
    w = np.exp(peak - peak.max(axis=2, keepdims=True))
    values = np.where(mass[..., None] > 0, parts[..., :128], 0)
    return (w[..., None]*values).sum(axis=2) / (w*mass).sum(axis=2)[..., None]


def unpack_half(data, size):
    # Exact product plus bias before rounding back to half, as in kv_chunk.
    meta = data.view(np.float16)
    if size == 20:
        codes = np.empty((len(data), 32), np.uint8)
        codes[:, ::2] = data[:, 4:] & 15
        codes[:, 1::2] = data[:, 4:] >> 4
        bias = meta[:, 1:2].astype(np.float32)
    else:
        codes = data[:, 2:].astype(np.int16) - 128
        bias = 0
    values = codes * meta[:, :1].astype(np.float32) + bias
    return values.astype(np.float16).reshape(-1, 2, 128)


def reference_error(module, q, packed, args, size, prefix, splits):
    # Compare both reduction orders using identical, already rounded KV.
    # Limit the oracle to row zero. Process one KV head at a time.
    n = prefix + 1
    k, v = (unpack_half(x, size) for x in args[1:3])
    step = np.array([0, prefix, 0, 1], np.int32)
    span = ((n+splits-1)//splits + 31) & ~31
    contiguous = launch(module, "flashdecode_split", (2, splits),
                        [q[:1], k, v, step, 1, 0, splits, span], (1, 32, splits, 130), 81920)
    ref = np.empty((32, 128), np.float64)
    for h in range(2):
        heads = slice(16*h, 16*h+16)
        scores = q[0, heads].astype(np.float64) @ k[:n, h].astype(np.float64).T / np.sqrt(128)
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        ref[heads] = (weights / weights.sum(axis=1, keepdims=True)) @ v[:n, h].astype(np.float64)
    def relative(parts):
        x = combine(parts.astype(np.float64))[0]
        return float(np.linalg.norm(x-ref)/np.linalg.norm(ref))
    split_err, fp_err = relative(packed[:1]), relative(contiguous)
    assert np.isfinite(split_err) and np.isfinite(fp_err) and fp_err > 0
    return dict(split_relative_l2=split_err, fp16_relative_l2=fp_err, ratio=split_err/fp_err)


def check(module, prefix, rows, size, splits, span):
    rng = np.random.default_rng(8606)
    n = prefix + rows
    q = rng.standard_normal((rows, 32, 128), dtype=np.float32).astype(np.float16)
    k = rng.standard_normal((n, 2, 128), dtype=np.float32).astype(np.float16)
    if n <= 128:
        v = np.repeat(np.eye(n, 128, dtype=np.float16)[:, None, :], 2, axis=1)
    else:
        v = rng.standard_normal(k.shape, dtype=np.float32).astype(np.float16)
    args = [q, pack(k, size), pack(v, size), np.array([0, prefix, 0, rows], np.int32)]
    ref = launch(module, "kv_flashdecode", (2, rows), args+[32, 2, size, 1],
                 (rows, 32, 1, 130))
    shape = (rows, 32, splits, 130)
    grid = (2*((rows+15)//16), splits)
    full = launch(module, "flashdecode_split", grid, [q, k, v, args[3], rows, 0, splits, span],
                  shape, 81920)
    packed = launch(module, "kv_flashdecode_split", grid, args+[rows, size, splits],
                    shape, 81920)
    result = dict(prefix=prefix, rows=rows, group_bytes=size, splits=splits, fp16_span=span)
    gates = rng.standard_normal((rows, 8704), dtype=np.float32)
    quant = gated(module, packed, gates, args[3], 0x5a)
    for row in range(rows):
        step = np.array([0, prefix+row, 0, 1], np.int32)
        single = launch(module, "kv_flashdecode_split", (2, splits),
                        [q[row:row+1], args[1], args[2], step,
                         1, size, splits], (1, *shape[1:]), 81920)
        assert np.array_equal(single.view(np.uint32), packed[row:row+1].view(np.uint32))
        codes = gated(module, single, gates[row:row+1], step, 0xa5)
        assert np.array_equal(codes[0], quant[row])
    result["single_row_bit_equal_count"] = rows
    result["gate_quant_equal_bytes"] = quant.nbytes
    actual = combine(packed)
    if prefix >= 32768:
        result["fp64_same_kv_row0"] = reference_error(module, q, packed, args, size, prefix, splits)
    for label, parts in (("serial", ref), ("fp16", full)):
        expected = combine(parts)
        error = float(np.abs(actual-expected).max())
        result[label+"_max_abs"] = error
        assert error < (0.002 if label == "serial" else 0.15), result
        if n <= 128:
            def distribution(x):
                x = x.astype(np.float64)
                return x/x.sum(axis=-1, keepdims=True)
            p, a = distribution(expected), distribution(actual)
            positive = p > 0
            assert np.array_equal(positive, a > 0)
            assert np.array_equal(positive.sum(axis=-1), np.broadcast_to(
                np.arange(prefix+1, n+1)[:, None], (rows, 32)))
            kl = (p[positive]*np.log(p[positive]/a[positive])).sum()/(rows*32)
            assert kl < (1e-5 if label == "serial" else 0.01), result
            result[label+"_mean_kl_nats"] = float(kl)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    cuda.driver = ct.WinDLL("nvcuda") if sys.platform == "win32" else ct.CDLL("libcuda.so.1")
    cuda.call("Init", 0)
    ctx = ct.c_void_p()
    cuda.call("CtxCreate_v2", ct.byref(ctx), 0, 0)
    try:
        module = cuda.module("ptx/sm86_dense_gqa.ptx", None)
        for size in (20, 34):
            for case in [(93, 16, 41, 32), (1597, 19, 41, 1600),
                         (1309, 64, 41, 64), (2619, 128, 41, 96),
                         (32768, 16, 41, 832), (65536, 16, 41, 1600), (131072, 1, 41, 3200)]:
                check(module, case[0], case[1], size, *case[2:])
    finally:
        cuda.call("CtxDestroy_v2", ctx)
