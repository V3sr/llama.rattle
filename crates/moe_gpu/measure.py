"""Run one Linux benchmark inside the GPU lease. Print a path-free sample."""
import hashlib
import json
from pathlib import Path
import re
import resource
import subprocess
import sys
import time


BINARY = Path("bazel-bin/crates/moe_gpu/llama_rattle_moe")
PTX = Path("ptx/moe/sm86_moe_w4a8.ptx")
LIMIT_KIB = 1024 * 1024


def run(model, options):
    start = time.monotonic_ns()
    with subprocess.Popen([BINARY, "-m", model, "--moe-cache-fit", *options],
                          stdout=subprocess.PIPE, text=True) as proc:
        try:
            status = Path(f"/proc/{proc.pid}/status")
            while True:
                try:
                    stdout = proc.communicate(timeout=0.05)[0]
                    break
                except subprocess.TimeoutExpired:
                    if proc.poll() is not None:
                        continue
                    try:
                        peak = re.search(r"VmHWM:\s+(\d+)", status.read_text())
                    except FileNotFoundError:
                        continue
                    if peak and int(peak[1]) >= LIMIT_KIB - 128 * 1024:
                        raise MemoryError("approaching RSS limit")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        if proc.returncode:
            raise RuntimeError(f"benchmark exited {proc.returncode}: {stdout}")
    elapsed = time.monotonic_ns() - start
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if peak > LIMIT_KIB:
        raise MemoryError("RSS limit exceeded")
    sample = dict(model=Path(model).name, options=options, process_ns=elapsed, peak_rss_kib=peak,
                  executable_sha256=hashlib.sha256(BINARY.read_bytes()).hexdigest(),
                  ptx_sha256=hashlib.sha256(PTX.read_bytes()).hexdigest(), steps=[])
    for line in stdout.splitlines():
        fields = {k: json.loads(v) for k, v in re.findall(r"(\w+)=(\[[^\]]*\]|\w+)", line)}
        if "step" in fields:
            if fields["copies"] + fields["hits"] != fields["groups"] or len(fields["output"]) != sample["np"]:
                raise ValueError(line)
            sample["steps"].append(fields)
        else:
            sample.update(fields)
    if not sample["steps"] or sample["pin_bytes"] > 64 << 20:
        raise ValueError(stdout)
    return sample


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], sys.argv[2:])), flush=True)
