"""Manual GPU check against trusted pre-grouping PTX from a local Git revision.

Run from the source root under the GPU lease. Requires NumPy and the driver.
Tests packed global KV, direct attention with and without noise, and dense
and sparse recurrent attention. Compare all output bytes.
"""
import ctypes as ct
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def call(name, *args):
    rc = getattr(driver, "cu" + name)(*args)
    if rc:
        raise RuntimeError(name, rc)


def module(path, ref):
    data = subprocess.check_output(["git", "show", ref + ":" + path]) if ref else Path(path).read_bytes()
    handle = ct.c_void_p()
    call("ModuleLoadData", ct.byref(handle), data)
    return handle


def compare(symbol, description, args, outputs, grid, rows, reference, candidate):
    allocated = []

    def upload(array):
        ptr = ct.c_uint64()
        call("MemAlloc_v2", ct.byref(ptr), ct.c_size_t(array.nbytes))
        allocated.append(ptr)
        call("MemcpyHtoD_v2", ptr, ct.c_void_p(array.ctypes.data), ct.c_size_t(array.nbytes))
        return ptr

    inputs = [upload(x) if isinstance(x, np.ndarray) else
              ct.c_float(x) if isinstance(x, float) else ct.c_uint64(x) for x in args]
    answers = []
    for mod, (blocks, threads), sentinel in zip(grid, (reference, candidate), (0x5a, 0xa5)):
        function = ct.c_void_p()
        call("ModuleGetFunction", ct.byref(function), mod, symbol.encode())
        buf = [np.full(n, sentinel, np.uint8) for n in outputs]
        params = inputs + [upload(x) for x in buf]
        slots = (ct.c_void_p * len(params))(*(ct.addressof(x) for x in params))
        call("LaunchKernel", function, blocks, rows, 1, threads, 1, 1, 0, None, slots, None)
        for dst, ptr in zip(buf, params[len(inputs):]):
            call("MemcpyDtoH_v2", ct.c_void_p(dst.ctypes.data), ptr, ct.c_size_t(dst.nbytes))
        answers.append(np.concatenate(buf))
    for ptr in allocated:
        call("MemFree_v2", ptr)
    different = int(np.count_nonzero(answers[0] != answers[1]))
    print(json.dumps(dict(kernel=symbol, case=description, bytes=len(answers[0]),
                          unequal_bytes=different)), flush=True)
    return different


def check(ref):
    rng = np.random.default_rng(601)
    errors = 0

    def fp(n):
        return rng.standard_normal(n, dtype=np.float32).astype(np.float16)

    def step(n, rows):
        return np.array([1, n, 0, rows], dtype=np.int32)

    def packed(groups, size):
        a = rng.integers(0, 256, (groups, size), dtype=np.uint8)
        a.view(np.float16)[:, 0] = rng.uniform(.01, .2, groups)
        if size == 20:
            a.view(np.float16)[:, 1] = rng.uniform(-2, 0, groups)
        return a

    modules = [module("ptx/sm86_dense_gqa.ptx", rev) for rev in (ref, None)]
    for kv, n, rows, size in [(2, 19, 16, 20), (2, 32768, 1, 20), (2, 131072, 1, 20),
                              (8, 17, 3, 20), (8, 4096, 1, 34), (2, 63, 2, 34)]:
        groups = (n+rows)*kv*4
        gated = int(kv == 2)
        errors += compare("kv_flashdecode", f"kv={kv} prefix={n} rows={rows} bytes={size}",
                          [fp(rows*4096), packed(groups, size), packed(groups, size),
                           step(n, rows), 32, kv, size, gated],
                          [rows*32*(130 if gated else 128)*4], modules, rows,
                          (32, 32), (kv, 32*(32//kv)))
    for kv, n, rows, noise in [(2, 19, 1, False), (2, 128, 16, False),
                               (8, 0, 16, True), (8, 89, 16, True), (8, 2048, 3, False)]:
        count = (n+rows)*kv*128
        gates = rng.standard_normal(rows*8704, dtype=np.float32) if kv == 2 else 0
        args = [fp(rows*4096), fp(count), fp(count),
                fp(rows*kv*128) if noise else 0, fp(rows*kv*128) if noise else 0,
                step(n, rows), rows, 32, kv, n+rows, 128**-.5, gates, 8704]
        for layout in [(16, 256), (kv, 32*(32//kv))]:
            desc = f"kv={kv} prefix={n} rows={rows} noise={noise} threads={layout[1]}"
            errors += compare("direct_attention_quant", desc, args, [rows*4096, rows*32, rows*64],
                              modules, rows, (16, 256), layout)
    modules = [module("ptx/sm86_hybrid_gdn.ptx", rev) for rev in (ref, None)]
    for n, rows, sparse in [(19, 8, False), (4096, 1, False), (66, 1, True)]:
        size = (n+rows)*1024
        errors += compare("hybrid_qsa", f"prefix={n} rows={rows} sparse={sparse}",
                          [fp(rows*6144), fp(size), fp(size), rng.standard_normal(rows*14336, dtype=np.float32),
                           step(n, rows), np.array([9, 3, 15, 0], np.int32) if sparse else 0, 4],
                          [rows*6144*4], modules, rows, (24, 32), (4, 192))
    return errors


if __name__ == "__main__":
    driver = ct.WinDLL("nvcuda") if sys.platform == "win32" else ct.CDLL("libcuda.so.1")
    call("Init", 0)
    ctx = ct.c_void_p()
    call("CtxCreate_v2", ct.byref(ctx), 0, 0)
    try:
        sys.exit(int(check(sys.argv[1]) != 0))
    finally:
        call("CtxDestroy_v2", ctx)

