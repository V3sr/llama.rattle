"""Run after the Bazel build on Linux. Sparse payloads are never read by CUDA."""
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest


BINARY = Path("bazel-bin/crates/moe_gpu/llama_rattle_moe")


def string(value):
    return struct.pack("<Q", len(value)) + value.encode("ascii")


def shard(path, number, names):
    fields = [
        ("split.count", 2),
        ("split.no", number),
        ("split.tensors.count", 3),
    ]
    if number == 0:
        fields.extend([
            ("qwen4exp.embedding_length", 2048),
            ("qwen4exp.expert_count", 256),
            ("qwen4exp.expert_used_count", 8),
        ])
    head = struct.pack("<4sIQQ", b"GGUF", 3, len(names), len(fields) + 1)
    for key, value in fields:
        head += string(key) + struct.pack("<II", 4, value)
    head += string("qwen4exp.attention.layer_norm_rms_epsilon") + struct.pack("<If", 6, 1e-6)
    offset = 0
    for part in names:
        x, y = (512, 2048) if part == "down" else (2048, 512)
        head += string(f"blk.0.ffn_{part}_exps.weight")
        head += struct.pack("<IQQQIQ", 3, x, y, 256, 12, offset)
        offset += x * y * 144
    with path.open("wb") as f:
        f.write(head)
        f.truncate((len(head) + 31) // 32 * 32 + offset)


class DirectoryTest(unittest.TestCase):
    def test_shard_integrity(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            first = Path(tmp) / "test-00001-of-00002.gguf"
            second = Path(tmp) / "test-00002-of-00002.gguf"
            shard(first, 0, ["gate", "up"])

            def check(*args):
                return subprocess.run([BINARY, "-m", first, "--index-only", *args],
                                      text=True, capture_output=True, timeout=30)

            self.assertNotEqual(check().returncode, 0)
            self.assertNotEqual(check("--allow-partial").returncode, 0)
            shard(second, 1, ["down"])
            result = check()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("tensors=3 partial=false", result.stdout)
            self.assertNotEqual(check("-np", "9").returncode, 0)
            with second.open("r+b") as f:
                f.truncate(second.stat().st_size - 1)
            self.assertNotEqual(check().returncode, 0)
            shard(second, 1, ["up"])
            self.assertNotEqual(check().returncode, 0)
            shard(second, 0, ["down"])
            self.assertNotEqual(check().returncode, 0)


if __name__ == "__main__":
    unittest.main()
