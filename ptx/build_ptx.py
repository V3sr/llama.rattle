"""Rebuild with nvcc on PATH, or pass --nvcc. No driver or GPU required."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
MODULES = ("w4a8_imma", "dense_gqa", "glimmer_fused", "dflash2", "hybrid_gdn")
ARCHES = ("sm_80", "sm_86", "sm_89", "sm_90", "sm_120")
ENTRY = r'\.visible\s+\.entry\s+(\w+)\s*\((.*?)\)'
DECL = r'extern "C" __global__ void (?:__launch_bounds__\([^)]+\) )?(\w+)\s*\((.*?)\)'


def run(cmd, tmp):
    env = dict(os.environ, TMP=str(tmp), TEMP=str(tmp), TMPDIR=str(tmp))
    p = subprocess.run(cmd, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT)
    if p.returncode:
        raise RuntimeError(p.stdout)
    return p.stdout


def assemble(assembler, path, tmp, arch):
    report = run([assembler, f"-arch={arch}", "-v", str(path), "-o", str(tmp / "check.cubin")], tmp)
    stats = {}
    for name, stack, stores, loads in re.findall(
            r"Function properties for (\w+)\s+(\d+) bytes stack frame, "
            r"(\d+) bytes spill stores, (\d+) bytes spill loads", report):
        stats[name] = tuple(map(int, (stack, stores, loads)))
    expected = re.findall(r"\.entry\s+(\w+)", path.read_text())
    registers = dict(re.findall(
        r"Function properties for (\w+)\s+[^\n]+\n[^\n]*Used (\d+) registers", report))
    if not expected or not set(expected) <= (stats.keys() & registers.keys()) or any(
            stores or loads for stack, stores, loads in stats.values()):
        raise ValueError(report)
    result = {}
    for name in expected:
        stack, stores, loads = stats[name]
        # FP64 sincos may allocate a stack frame for range reduction.
        if stack and name != "qk_norm_rope_kv_store":
            raise ValueError(report)
        regs = int(registers[name])
        result[name] = dict(registers=regs, stack_bytes=stack, spill_stores=stores, spill_loads=loads)
        print(f"{arch} {path.name} {name}: {regs} registers, {stack} stack bytes, {stores}/{loads} spill stores/loads")
    return result


def manifest(src, ptx):
    declarations = dict(re.findall(DECL, src, re.S))
    entries = re.findall(ENTRY, ptx, re.S)
    if not declarations or len(entries) != len(declarations) or set(declarations) != {n for n, _ in entries}:
        raise ValueError("missing or mangled kernel")
    if ".target sm_80" not in ptx or ".address_size 64" not in ptx or ".extern .func" in ptx:
        raise ValueError("not a standalone sm_80 module")
    result = {}
    for symbol, params in entries:
        layout = []
        offset = 0
        for c, p in zip(declarations[symbol].split(","), params.split(","), strict=True):
            typ, name = c.strip().rsplit(None, 1)
            abi = re.fullmatch(r"\.param\s+\.(\w+)\s+\w+", p.strip()).group(1)
            expected = "u64" if "*" in typ else {"int": "u32", "float": "f32", "double": "f64"}[typ]
            if abi != expected:
                raise ValueError((symbol, c, p))
            size = int(abi[1:]) // 8
            offset = (offset + size - 1) // size * size
            layout.append(dict(name=name, type=typ, ptx="." + abi, bytes=size, offset=offset))
            offset += size
        result[symbol] = layout
    return result


def utility_layout(ptx):
    names = {"argmax_f32", "rmsnorm_f32", "vec_add_f32"}
    layout = {}
    for symbol, params in re.findall(ENTRY, ptx, re.S):
        args = []
        offset = 0
        for p in params.split(","):
            abi, name = re.fullmatch(r"\.param\s+\.(u64|u32|f32)\s+(\w+)", p.strip()).groups()
            size = int(abi[1:]) // 8
            offset = (offset + size - 1) // size * size
            typ = {"u32": "unsigned int", "f32": "float", "u64": "const float*"}[abi]
            if name == "ids":
                typ = "unsigned int*"
            if name == "dst":
                typ = "float*"
            args.append(dict(name=name, type=typ, ptx="." + abi, bytes=size, offset=offset))
            offset += size
        layout[symbol] = args
    if layout.keys() != names:
        raise ValueError("unexpected inline utility symbols")
    return layout


def verify_host(modules, source):
    """Each loaded symbol must have a matching module and argument count."""
    files = {"imma": MODULES[0], "dense": MODULES[1], "fused": MODULES[2], "draft": MODULES[3], "hybrid": MODULES[4]}
    bound = re.findall(r'(\w+): symbol\((\w+), b"(\w+)\\0"\)', (source / "runtime.rt").read_text())
    signatures = {}
    for field, module, name in bound:
        if field != name or name in signatures:
            raise ValueError(f"misbound symbol {name}")
        signatures[name] = modules[f"sm86_{files[module]}.ptx"][name]
    if len(bound) != sum(map(len, modules.values())):
        raise ValueError("not every exported kernel is bound")
    seen = set()
    for path in source.glob("*.rt"):
        code = path.read_text(encoding="utf8")
        calls = re.findall(r'\.launch\((?:self\.rt\.|self\.|rt\.|e\.)?f\.(\w+),[^;]*?&\[(.*?)\]\)', code, re.S)
        if len(calls) != code.count(".launch("):
            raise ValueError(f"unrecognized launch in {path.name}")
        for name, values in calls:
            if len(values.split(",")) != len(signatures[name]) or len(signatures[name]) > 16:
                raise ValueError(f"wrong argument count for {name}")
            seen.add(name)
    if seen != signatures.keys():
        raise ValueError(f"missing launches: {signatures.keys() - seen}")
    print(f"verified {len(seen)} Rattle symbol bindings and launch arities")


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--nvcc", default=shutil.which("nvcc"))
    args.add_argument("--ccbin", help="host compiler directory if not on PATH")
    args.add_argument("--check", action="store_true", help="compare without overwriting")
    opts = args.parse_args()
    if not opts.nvcc:
        args.error("provide --nvcc")
    nvcc = Path(opts.nvcc).resolve()
    assembler = nvcc.with_name("ptxas" + nvcc.suffix)
    artifacts = {}
    modules = {}
    resources = {arch: {} for arch in ARCHES}
    with TemporaryDirectory(dir=ROOT) as directory:
        tmp = Path(directory)
        for module in MODULES:
            src = ROOT / f"sm86_{module}.cu"
            path = tmp / src.with_suffix(".ptx").name
            host = ["-ccbin", opts.ccbin] if opts.ccbin else []
            run([nvcc, *host, "-ptx", "-arch=sm_80", "--use_fast_math", "-O3",
                 src.name, "-o", path], tmp)
            ptx = path.read_text(encoding="ascii")
            # The driver JIT can lag nvcc. Keep these sm_80 modules at PTX
            # 9.0 only when the assembler proves the change preserves the
            # complete cubin. Reject any new instruction requiring newer PTX.
            compatible = re.sub(r"(?m)^\.version 9\.\d+$", ".version 9.0", ptx)
            original = {}
            if compatible != ptx:
                cubin = tmp / "check.cubin"
                for arch in ARCHES:
                    run([assembler, f"-arch={arch}", "-v", str(path), "-o", str(cubin)], tmp)
                    original[arch] = cubin.read_bytes()
                path.write_text(compatible, encoding="ascii", newline="\n")
                ptx = compatible

            if re.search(r"(?i)[A-Z]:[\\/]|https?://|\.file\s|(?:^|\s)/\w+/", ptx):
                raise ValueError("source location embedded")
            if module == "w4a8_imma":
                for instruction in ("mma.sync.aligned.m16n8k32", "cp.async.", "ldmatrix.", "dp4a."):
                    if instruction not in ptx:
                        raise ValueError(f"missing {instruction}")
            modules[path.name] = manifest(src.read_text(encoding="utf8"), ptx)
            if ".version 9.0" not in ptx:
                raise ValueError("expected PTX 9.0")
            for arch in ARCHES:
                resources[arch][path.name] = assemble(assembler, path, tmp, arch)
                if arch in original and original[arch] != cubin.read_bytes():
                    raise ValueError(f"PTX version change alters machine code for {path.name} on {arch}")
            artifacts[path.name] = ptx
        emitter = ROOT.parent / "crates/cuda_ptx/src/ptx_emit.rt"
        verify_host(modules, emitter.parent)
        if not emitter.exists():
            raise ValueError("missing Rattle PTX emitter")
        code = re.findall(r'br#"(.*?)"#', emitter.read_text(encoding="utf8"), re.S)
        if len(code) != 1:
            raise ValueError("utility PTX missing")
        utility = tmp / "inline.ptx"
        if not code[0].startswith(".version 9.0\n.target sm_80\n"):
            raise ValueError("unexpected utility PTX version or target")
        utility.write_text(code[0], encoding="ascii")
        for arch in ARCHES:
            resources[arch]["inline"] = assemble(assembler, utility, tmp, arch)
    artifacts["kernels_manifest.json"] = json.dumps(
        dict(target="sm_80", address_bits=64, modules=modules, inline=utility_layout(code[0]), resources=resources), indent=2) + "\n"
    for name, content in artifacts.items():
        if opts.check:
            if (ROOT / name).read_bytes() != content.encode("ascii"):
                raise ValueError(f"stale {name}")
        else:
            (ROOT / name).write_text(content, encoding="ascii", newline="\n")


if __name__ == "__main__":
    main()

