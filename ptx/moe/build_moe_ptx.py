"""Build with nvcc and its sibling ptxas. --check leaves both artifacts intact."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "sm86_moe_w4a8.cu"
ARCHES = ("sm_80", "sm_86", "sm_89", "sm_90", "sm_120")
KERNELS = {"moe_argmax_f32", "moe_update_page", "moe_resume",
           "moe_topk_route_f32", "moe_expert_w4a8_gemv",
           "moe_expert_mxfp4_gemv", "moe_superbatch_gemm", "moe_weighted_scatter_add",
           "moe_bind", "moe_dense", "moe_norm", "moe_pack_a8",
           "moe_hc", "moe_conv", "moe_delta", "moe_attention"}


def layout(ptx):
    src = SOURCE.read_text(encoding="ascii")
    decls = dict(re.findall(r'extern "C" __global__ void (?:__maxnreg__\(\d+\) )?(\w+)\((.*?)\)', src, re.S))
    entries = re.findall(r"\.visible\s+\.entry\s+(\w+)\((.*?)\)", ptx, re.S)
    if (decls.keys() != KERNELS or len(entries) != len(KERNELS)
            or {name for name, _ in entries} != KERNELS
            or ".target sm_80" not in ptx or ".address_size 64" not in ptx
            or ".extern .func" in ptx or "dp4a." not in ptx
            or re.search(r"(?i)\.file\s|[a-z]:[\\/]|https?://|(?:^|\s)/\w+/", ptx)):
        raise ValueError("unexpected kernel set, target, dependency or embedded path")
    result = {}
    for name, params in entries:
        args = []
        offset = 0
        for arg, param in zip(decls[name].split(","), params.split(","), strict=True):
            typ, label = arg.strip().rsplit(None, 1)
            size = 8 if "*" in typ or typ == "unsigned long long" else 4
            abi = ".f32" if typ == "float" else f".u{size * 8}"
            if param.split()[:2] != [".param", abi]:
                raise ValueError((name, arg, param))
            offset = (offset + size - 1) // size * size
            args.append(dict(name=label, type=typ, ptx=abi, bytes=size, offset=offset))
            offset += size
        result[name] = args
    return result


def resources(log, arch):
    matches = re.findall(
        r"Function properties for (\w+)\s+(\d+) bytes stack frame, "
        r"(\d+) bytes spill stores, (\d+) bytes spill loads\s+"
        r"ptxas info\s*:\s*Used (\d+) registers", log)
    if len(matches) != len(KERNELS) or {m[0] for m in matches} != KERNELS:
        raise ValueError(log)
    stats = {}
    for name, *fields in sorted(matches):
        stack, stores, loads, regs = map(int, fields)
        if stack or stores or loads:
            raise ValueError(log)
        stats[name] = dict(registers=regs, stack_bytes=stack,
                           spill_stores=stores, spill_loads=loads)
        print(f"{arch} {name} {regs} registers, {stores}/{loads} spill stores/loads")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvcc", default=shutil.which("nvcc"))
    parser.add_argument("--ccbin")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not args.nvcc:
        parser.error("put nvcc on PATH or pass --nvcc")
    nvcc = Path(args.nvcc).resolve()
    assembler = nvcc.with_name("ptxas" + nvcc.suffix)
    host = ["-ccbin", args.ccbin] if args.ccbin else []
    with tempfile.TemporaryDirectory(dir=ROOT) as work:
        def run(*cmd):
            proc = subprocess.run(cmd, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT,
                                  env=dict(os.environ, TMP=work, TEMP=work, TMPDIR=work))
            if proc.returncode:
                raise RuntimeError(proc.stdout)
            return proc.stdout

        path = Path(work) / SOURCE.with_suffix(".ptx").name
        run(nvcc, *host, "-ptx", "-arch=sm_80", "-O3", SOURCE.name, "-o", path)
        original = path.read_text(encoding="ascii")
        # Match the driver JIT level of the other modules only if every
        # target has byte-identical machine code at the lower PTX version.
        ptx = re.sub(r"(?m)^\.version 9\.\d+$", ".version 9.0", original)
        abi = layout(ptx)
        cubin = Path(work) / "module.cubin"
        stats = {}
        for arch in ARCHES:
            cmd = [assembler, "-arch=" + arch, "-v", path, "-o", cubin]
            path.write_bytes(original.encode("ascii"))
            run(*cmd)
            reference = cubin.read_bytes()
            path.write_bytes(ptx.encode("ascii"))
            stats[arch] = resources(run(*cmd), arch)
            if reference != cubin.read_bytes():
                raise ValueError(f"PTX compatibility change altered code on {arch}")
        manifest = dict(target="sm_80", address_bits=64, modules={path.name: abi},
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(), resources=stats)
        files = {path.name: ptx, "moe_manifest.json": json.dumps(manifest, indent=2) + "\n"}
        for name, content in files.items():
            dest = ROOT / name
            if args.check:
                if dest.read_bytes() != content.encode("ascii"):
                    raise ValueError("stale " + name)
            else:
                dest.write_bytes(content.encode("ascii"))


if __name__ == "__main__":
    main()
