"""Generate two tiny GLIM4002 fixtures for gpu_smoke tree-suite.

Run python dense_fixture.py OUT, then under the GPU lock run gpu_smoke
OUT/small.target OUT/small.draft 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19
tree-suite (similarly for gqa). The draft is an all-zero placeholder.
These exercise cache geometry and greedy parity, not language quality.
"""
import json
from pathlib import Path
import struct
import sys

import numpy as np


def fixture(out, name, h, heads, kv, ff, norm, draft):
    rng = np.random.default_rng(812)
    buf = bytearray(16384)
    toc = {}

    def add(key, data):
        assert len(buf) % 16 == 0
        toc[key] = dict(offset=len(buf), nbytes=len(data))
        buf.extend(bytes(len(data)) if draft else data)

    def matrix(key, n, k):
        add(key + ".packed", rng.bytes(n*k//2))
        add(key + ".so", struct.pack("<ee", 0.004, -7.5) * (n*k//256))

    def scale(key, n):
        add(key, struct.pack("<f", 1.0) * n)

    if draft:
        matrix("fc", h, h)
        scale("hidden_norm", h)
    else:
        matrix("embed_tokens", 1024, h)
        matrix("lm_head", 1024, h)
    scale("norm", h)
    q = heads * 128
    for i in range(2):
        p = f"layers.{i}."
        scale(p + "input_layernorm", h)
        scale(p + "post_attention_layernorm", h)
        if norm or draft:
            scale(p + "q_norm", 128)
            scale(p + "k_norm", 128)
        matrix(p + "qkv", q + 256*kv, h)
        if draft:
            matrix(p + "kv", 256*kv, h)
        matrix(p + "o_proj", h, q)
        matrix(p + "mlp_gu", 2*ff, h)
        matrix(p + "mlp_down", h, ff)

    meta = dict(hidden_size=h, num_hidden_layers=2, num_attention_heads=heads,
                num_key_value_heads=kv, head_dim=128, intermediate_size=ff,
                vocab_size=1024, padded_vocab_size=1024, max_position_embeddings=4096,
                rms_norm_eps=1e-6, rope_theta=1000000, block_size=16, mask_token_id=0,
                target_layer_ids=[0], tensors=toc)
    if not draft:
        meta["has_qk_norm"] = int(norm)
    table = json.dumps(meta, separators=(",", ":")).encode()
    magic = b"GLIM4D02" if draft else b"GLIM4002"
    header = magic + struct.pack("<Q", len(table)) + table
    assert len(header) <= 16384
    buf[:len(header)] = header
    (out / (name + (".draft" if draft else ".target"))).write_bytes(buf)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    directory.mkdir(parents=True, exist_ok=True)
    for draft in (True, False):
        fixture(directory, "small", 512, 4, 2, 1024, False, draft)
        fixture(directory, "gqa", 1024, 16, 2, 3072, True, draft)
