"""Offline gate for the locked 95B benchmark. Check actual FP32 bits and cache traffic."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "docs/receipts/v010_rtx3090_moe_cli_warmup.json"
OUT = ROOT / "docs/receipts/v010_rtx3090_moe_device_loop.json"


def check(sample, baseline, np, eviction):
    assert sample["np"] == np and sample["model"] == baseline["model"]
    assert sample["sampling"] == "greedy" and sample["warmup_pass"]
    assert sample["peak_rss_mib"] < 24 * 1024
    assert all(sample[k] >= 0 for k in ("host_cache_bytes", "cached_before_kib", "cached_after_kib"))
    rows = sample["sequences"]
    assert len(rows) == len({tuple(r["prompt_ids"]) for r in rows}) == np
    assert sample["decode_tokens"] > 0 and sample["decode_ns"] > 0
    assert sample["disk_reads"] == 0
    for stats in (sample, sample["warmup_pass"]):
        assert stats["cache_misses"] == stats["host_cache_hits"] + stats["disk_reads"]
        assert stats["padded_rows"] == stats["mixed_rows"] == 0
        assert stats["prefill_tokens"] == sum(len(row["prompt_ids"]) for row in rows)
        assert stats["decode_tokens"] == sum(len(row["output_ids"])-1 for row in rows)
        assert math.isclose(stats["decode_tokens_per_second"], stats["decode_tokens"]*1e9/stats["decode_ns"])
        if np == 1:
            assert stats["cache_misses"] + stats["cache_hits"] == 280*(stats["prefill_tokens"]+stats["decode_tokens"])
    if eviction:
        assert sample["cache_bytes"] <= 4 << 30 and sample["host_cache_hits"] > 0
    else:
        assert sample["cache_misses"] == sample["route_reads"] == 0
    for row in rows:
        assert len(row["output_ids"]) == len(row["top1_logits"]) == (32 if np == 1 else 12)
        assert all(math.isfinite(x) for x in row["top1_logits"])
    ref = baseline["sequences"][0]
    assert rows[0]["prompt_ids"] == ref["prompt_ids"]
    n = len(rows[0]["output_ids"])
    assert rows[0]["output_ids"] == ref["output_ids"][:n]
    assert struct.pack(f"{n}f", *rows[0]["top1_logits"]) == struct.pack(f"{n}f", *ref["top1_logits"][:n])


CASES = (("np1", 1), ("np4", 4), ("np8", 8), ("eviction", 1))
COUNTRIES = "France Japan Italy Germany China Spain Canada India".split()


def collect(fleet, model, path, baseline):
    """Run from Windows, with one bounded Fleet lease per sample."""
    binary = "bazel-bin/crates/moe_gpu/llama_rattle_moe"
    wsl = ["wsl.exe", "-d", "Ubuntu-24.04", "--"]
    ptx = ROOT / "ptx/moe/sm86_moe_w4a8.ptx"

    def hashes():
        exe = subprocess.check_output([*wsl, "sha256sum", binary], cwd=ROOT, text=True)
        return exe.split()[0], hashlib.sha256(ptx.read_bytes()).hexdigest()

    exe_hash, ptx_hash = hashes()
    result = {"binary_sha256": exe_hash, "ptx_sha256": ptx_hash}
    for key, np in CASES:
        args = ["-m", model, "--moe-cache-fit", "-np", str(np), "-n",
                "32" if np == 1 else "12", "--warmup", "--host-cache-mib",
                "8192" if key == "eviction" else "0" if np == 1 else "4096"]
        if key == "eviction":
            args += ["--cache-mib", "4096"]
        for country in COUNTRIES[:np]:
            args += ["-p", f"The capital of {country} is"]
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp:
            raw = Path(temp).resolve() / "sample.json"
            subprocess.run([sys.executable, str(fleet), "gpu-lock", "exec", "--owner",
                            "llama-rattle-moe-device-loop", "--wait", "900", "--", *wsl,
                            "timeout", "-k", "5", "570", binary, *args, "--receipt",
                            raw.relative_to(ROOT).as_posix()], cwd=ROOT, check=True)
            sample = json.loads(raw.read_text(encoding="utf-8"))
        if hashes() != (exe_hash, ptx_hash):
            raise RuntimeError("benchmark inputs changed during measurement")
        check(sample, baseline, np, key == "eviction")
        result[key] = sample
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, metavar="NEW_JSON",
                        help="Opt in to four live GPU leases and save validated samples")
    parser.add_argument("--fleet", type=Path, default=ROOT.parent / "fleet/scripts/fleet.py")
    parser.add_argument("--model", help="WSL path to the reference GGUF")
    args = parser.parse_args()
    baseline = json.loads(BASE.read_text(encoding="utf-8"))
    if args.collect:
        if not args.model or args.collect.exists():
            parser.error("collection requires --model and a fresh output path")
        collect(args.fleet.resolve(), args.model, args.collect, baseline)
    data = json.loads((args.collect or OUT).read_text(encoding="utf-8"))
    for key, np in CASES:
        if key not in data:
            raise SystemExit(f"Missing measurement for {key}")
        check(data[key], baseline, np, key == "eviction")
        print(key, data[key]["decode_tokens_per_second"])
    assert data["np4"]["sequences"] == data["np8"]["sequences"][:4]
