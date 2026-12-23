"""Run from the repo root. prepare TOKENIZER OUT writes teacher IDs.
After gpu_smoke stream=SIZE DRAFT IDS quality-{fp16,serial,q4} < TARGET
in OUT (with ptx/ available), run report OUT. Use a GPU lock for smoke.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def prepare(tokenizer, out):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer)
    # Alternate repository documentation and implementation in four blocks.
    docs = ["README.md", "docs/BENCHMARKS.md", "docs/PROOFS.md",
            "docs/PTX_VERIFY_REPORT.md"]
    code = ["crates/spec_tree/src/" + name + ".rt"
            for name in ("tree", "verify", "suffix", "mask", "tests")]
    def encode(files):
        text = "\n".join(Path(f).read_text(encoding="utf8") for f in files)
        return tok.encode(text, add_special_tokens=False).ids
    prose, source = encode(docs), encode(code)
    assert len(prose) >= 16384 and len(source) >= 16384
    ids = [200000] + prose[:8192] + source[:8192] + prose[8192:16384] + source[8192:16400]
    assert len(ids) >= 32783
    data = np.array(ids[:32783], dtype="<u4").tobytes()
    (out/"teacher.u32").write_bytes(data)
    print(hashlib.sha256(data).hexdigest())


def compare(reference, candidate):
    def log_p(x):
        z = x - x.max(axis=1, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    p, q = log_p(reference), log_p(candidate)
    kl = (np.exp(p)*(p-q)).sum(axis=1)
    diff = np.abs(reference-candidate).max(axis=1)
    a, b = reference.argmax(axis=1), candidate.argmax(axis=1)
    return dict(kl_nats=kl.tolist(), mean_kl_nats=kl.mean(), max_abs=diff.max(),
                row_max_abs=diff.tolist(), top1_matches=int((a == b).sum()),
                reference_ids=a.tolist(), split_ids=b.tolist())


def report(out):
    result = {"teacher_sha256": hashlib.sha256((out/"teacher.u32").read_bytes()).hexdigest()}
    for p in [4096, 32768]:
        def load(mode):
            x = np.frombuffer((out/f"quality-{mode}-{p}.f32").read_bytes(), "<f4")
            assert np.isfinite(x).all()
            return x.astype(np.float64).reshape(16, 202048)
        split = load("q4")
        result[p] = {mode: compare(load(mode), split) for mode in ("fp16", "serial")}
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(sys.argv[2], Path(sys.argv[3]))
    elif sys.argv[1] == "report":
        report(Path(sys.argv[2]))
