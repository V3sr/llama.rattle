<picture><source media="(prefers-color-scheme: dark)" srcset="assets/hero_dark.svg"><img src="assets/hero_light.svg" width="1200" alt="llama.rattle v0.2.0 decoded Muse 30B at 375 vs 116 tok/s for llama.cpp on one RTX 3090 with DFlash-2 on both. The CPU memory safety proof covers both x86-64 executables."></picture>

GGUF inference with llama.cpp flags. Anthropic's [Rattle](https://github.com/anthropics/rattle) handles CPU inference and GPU host code. CUDA C++ only for kernels.

Dec 17 · Anthropic releases Rattle.<br>
Dec 18 · Anthropic [limits how much better Claude can get at writing GPU kernels](https://www.anthropic.com/news/expanding-safeguards-ai-research).<br>
This repo · 81 CUDA PTX 8.4 GPU kernels (unproved).

[Live Race](#live-race) · [Quickstart](#quickstart) · [Speed](#speed) · [What Is Proved](#what-is-proved) · [Usage](#usage) · [Models](#models) · [Build](#build) · [Benchmarks](docs/BENCHMARKS.md)

## Live Race
<img src="assets/race_gpu.gif" width="1200" alt="One run each of llama.rattle v0.1.0 and llama.cpp generating the same 128 token IDs on Muse 30B with DFlash-2 (0.42s vs 1.18s). Counters end at 323 vs 114 tok/s; separate three-run medians were 334 vs 112.">

*v0.1.0, Muse 30B, RTX 3090, DFlash-2. One run each, 128 identical token IDs. [Separate medians](#speed).*

## Quickstart

[Models](#models) · `-m model.gguf` locally, `-hf owner/repo:quant` to download.

[v0.2.0](https://github.com/V3sr/llama.rattle/releases/download/v0.2.0/llama.rattle-v0.2.0-linux-x86_64.tar.gz) · x86-64 Linux, Bash, curl
```bash
release=https://github.com/V3sr/llama.rattle/releases/download/v0.2.0
curl -fLO "$release/llama.rattle-v0.2.0-linux-x86_64.tar.gz"
tar -xzf llama.rattle-v0.2.0-linux-x86_64.tar.gz && cd llama.rattle-v0.2.0-linux-x86_64
```

**CPU · Qwen3-0.6B**
```bash
bash scripts/llama-rattle --cpu -hf Qwen/Qwen3-0.6B-GGUF:Q8_0 \
  run -t 8 --chat -n 1024 -p "Explain a hash map."
```

**GPU** · NVIDIA driver 550+ (`libcuda.so.1`, PTX 8.4), no toolkit. Initial load caches dense W4A8 weights.

Save beside `ptx/` · [Muse 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf) · [DFlash-2 draft](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf) (optional `-d` for speed).

```bash
./llama-rattle-gpu run -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  -d dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --chat -n 1024 -p "Write fibonacci(n)."
```
RTX 3090 · 898 tokens at 167.40 tok/s. Muse thinking counts toward `-n`. `run` prints only the answer.

## Speed

Median tok/s · Decode input→output · llama.rattle/llama.cpp · [Raw samples](docs/receipts/)

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/bench_gpu_dark.svg"><img src="assets/bench_gpu_light.svg" width="1200" alt="With DFlash-2 on one RTX 3090, llama.rattle v0.2.0 decoded Muse 30B at 375.45 vs 116.22 tok/s for llama.cpp (3.23x). llama.rattle adds a draft tree. Without a draft on the same prompt it is 52.25 vs 48.29 tok/s (1.08x)."></picture>

| Muse-Glimmer-1.5-30B · RTX 3090 | llama.rattle | llama.cpp | Ratio |
|---|---:|---:|---:|
| Code, 19→128, DFlash-2 + draft tree | **375.45** | 116.22 | **3.23x** |
| Code, 19→128, DFlash-2 (tree off) | **354.27** | 116.22 | **3.05x** |
| Second code prompt, 18→128 | **179.95** | 107.79 | **1.67x** |
| Prose, 20→128 | **149.27** | 100.59 | **1.48x** |
| Code, 19→128, no draft | **52.25** | 48.29 | **1.08x** |
| Prefill, 19 tokens, no draft | **750.20** | 636.48 | **1.18x** |
| Prefill, 511 vs 512 tokens, no draft | **1,768.61** | 1,640.87 | **1.08x** |

*3 runs · llama.rattle W4A8 on WSL2 vs llama.cpp Q4_K GGUF on Windows. llama.rattle enables the DFlash-2 tree by default. Prose rerun: 136.20 tok/s.*

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/bench_cpu_dark.svg"><img src="assets/bench_cpu_light.svg" width="1200" alt="At 16 threads on a Ryzen 9 9950X3D2 (median of 5), llama.rattle v0.2.0 (AVX-512) led prefill at 1,332.27 vs 1,146.37 tok/s (1.16x) on Qwen3-0.6B and 888.10 vs 739.51 tok/s (1.20x) on Qwen3-1.7B. Decode was 60.46 vs 60.72 tok/s (1.00x) on 0.6B and 34.26 vs 36.68 tok/s (0.93x) on 1.7B, where llama.cpp won."></picture>

| Ryzen 9 9950X3D2 · 16 threads (AVX-512) | llama.rattle | llama.cpp | Ratio |
|---|---:|---:|---:|
| Qwen3-0.6B Q8_0 decode | 60.46 | **60.72** | 1.00x |
| Qwen3-0.6B Q8_0 prefill | **1,332.27** | 1,146.37 | **1.16x** |
| Qwen3-1.7B Q4_K_M decode | 34.26 | **36.68** | 0.93x |
| Qwen3-1.7B Q4_K_M prefill | **888.10** | 739.51 | **1.20x** |

*5 alternating WSL2 rounds · Same GGUF, 128 tokens/phase. llama.cpp wins 1.7B decode, including [one bad sample](docs/BENCHMARKS.md).*

**CPU self-speculation** reuses earlier text. Default for supported greedy `run`/`repl`/`serve`, off for `bench`.

| `--spec` vs our own `--no-spec` | Code edit | New prose |
|---|---:|---:|
| Qwen3-0.6B | **7.15x** (421.16 vs 58.91) | **1.17x** (74.45 vs 63.54) |
| Qwen3-1.7B | **2.10x** (79.50 vs 37.84) | **1.26x** (48.12 vs 38.28) |

*16 threads, 200 out, 5 alternating rounds.*

<details><summary>1/8 threads, Qwen3-8B baseline, hardware</summary>

[5 alternating rounds](docs/receipts/v020_cpu_matched.json), including [bad `llama-bench` samples](docs/BENCHMARKS.md).

| CPU model | Threads | llama.rattle decode | llama.cpp decode | llama.rattle prefill | llama.cpp prefill |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B Q8_0 | 1 | **48.60** | 41.30 | 159.15 | **174.85** |
| Qwen3-0.6B Q8_0 | 8 | **65.57** | 61.94 | 1,006.26 | **1,022.30** |
| Qwen3-1.7B Q4_K_M | 1 | 16.22 | **17.84** | **129.90** | 100.80 |
| Qwen3-1.7B Q4_K_M | 8 | **32.83** | 31.69 | **696.16** | 539.44 |

| RTX 3090 baseline (`v0.1.0`) | tok/s |
|---|---:|
| Qwen3-8B, code with DFlash-2 (`n=128`) | 801.04 |

81 `sm_80` kernels (CUDA 12.4, PTX 8.4) test-assembled for `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120`.
</details>

## What Is Proved
| | CPU (AVX2 and AVX-512 VNNI) | GPU (`llama-rattle-gpu`) |
|---|---|---|
| Proof covers | Memory safety down to x86-64 bytes, including SIMD | Rattle host only, conditional on all foreign axioms |
| Foreign calls | 0 FFI, no `unsafe` | 34 CUDA Driver API symbols and `memmove` |
| Foreign axioms | None | [35 axioms over 35 symbols](docs/llama_rattle_gpu.verdict.axioms) |

Unproved: shell launcher, GPU executable, 81 PTX kernels. Neither proof rules out wrong answers or panics. [Proof details](docs/PROOFS.md)

## Usage
```bash
bash scripts/llama-rattle --cpu repl -m Qwen3-0.6B-Q8_0.gguf -t 8
bash scripts/llama-rattle doctor
bash scripts/llama-rattle --gpu serve -m model.gguf -np 4 --alias my-model --host 127.0.0.1 --port 8080
```
- Auto: GPU, then AVX-512 VNNI, then AVX2. Overrides: `--gpu`, `--cpu`.
- Symlinks/subcommands: `llama-cli` → `run`, `llama-server` → `serve`, `llama-bench` → `bench`. Aliases: `cli` → `run`, `server` → `serve`.
- `--spec-type ngram|dflash|none`, `--no-webui`, `--timeout`, `--log-disable`. No-ops with notice: `-b`, `-ub`, `-fa`, `-ctv`, `--no-mmap`, `--mlock`.
- Chat: `GET /` at `http://127.0.0.1:8080/` streams with tok/s, no CDN.
- OpenAI: `/v1/models`, `/v1/chat/completions`, `/v1/completions`.
- Anthropic: `POST /v1/messages` streams multi-turn tool calls/results. `/v1/messages/count_tokens`. Mock tool loop: `scripts/test_agent_loop.py`. Claude Code: one short prompt ran, full session untested.
- Status: `/health`, `/props`, `/slots`. Optional Prometheus: `--metrics` enables `/metrics`.
- CPU/GPU slots alternate. `-np` above 1 disables drafts. Separate GPU context memory per slot.
- Stay on localhost or set `--api-key KEY` (`Authorization: Bearer` or `x-api-key`). `/` and `/health` remain public.
- Without `max_tokens`, generation stops at a stop token or full context.

## Models
| Models | CPU | GPU | Real files run |
|---|---|---|---|
| Qwen3 | yes | yes | 0.6B and 1.7B on CPU; 8B on RTX 3090 (v0.1.0) |
| Muse-Glimmer 1.5 30B (+ DFlash-2) | no | yes | RTX 3090 |
| NemoChonk 95B MXFP4 | no | `run` and `serve -np 1` (greedy) | RTX 3090 `run` + `serve` OpenAI/Anthropic SSE |
| Llama 3, Qwen2, Gemma 2/3 | yes | yes | Llama 3.2 1B, Qwen2.5 1.5B, Gemma 2 2B, Gemma 3 4B on CPU/RTX 3090 |
| Mistral | yes | yes | Ministral 3 3B on CPU/RTX 3090, `--ctx 16385` |
| Phi-3 | yes | yes | Phi-3.5 mini (`head_dim=96`) on CPU/RTX 3090, `--ctx 4097` |
| Llama 2 | yes | yes | Synthetic only |
| Qwen3.8 hybrid | no | yes | Not rerun on v0.2.0 |
| Qwen3-MoE, Qwen2-MoE, Mixtral, OLMoE | no | no generation yet | None |

Qwen2.5, Gemma, Phi-3.5 and Ministral 3 matched llama.cpp on short CPU replies with identical prompt tokens. Longer replies and GPU W4A8 can differ. Include GGUF links in bug reports.

95B streams experts on one 24 GB RTX 3090. `--disk-stream` avoids pinning up to 15 GiB of host RAM.

<details><summary>20 GGML input types</summary>

`F32`, `F16`, `BF16`, `Q8_0`, `Q6_K`, `Q5_K`, `Q5_0`, `Q5_1`, `Q4_K`, `Q4_0`, `Q4_1`, `Q3_K`, `Q2_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_XXS`, `IQ2_XS`, `MXFP4`. CPU native (`F32`, `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`). Others convert on load. GPU repacker reads all 20.
</details>

For Qwen4-35B-A3B, NemoChonk and other large MoEs, use [chonk.cpp](https://github.com/V3sr/chonk.cpp).

## Build
x86-64 Linux, Bazel 9.3.1, [Rattle](https://github.com/anthropics/rattle) at `../rattle`.
```bash
bazel build //:llama-rattle-cpu //:llama-rattle-cpu-v4 //:llama-rattle-gpu //ptx:modules //ptx/moe:all
bazel test //... && cat bazel-bin/llama_rattle_gpu.verdict.axioms
```

## Limits
- Only the RTX 3090 ran live.
- No partial offload. `-ngl 0` selects CPU via `scripts/llama-rattle`. `llama-rattle-gpu` exits instead and suggests `llama-rattle-cpu`.
- NemoChonk 95B `serve`: greedy `-np 1` only, no tools or temperature > 0. Attention diverges from reference beyond 2,048 positions. 20 tokens out, one test: 94 s load, 51 s initial request, 1 s repeat.
- Mistral CPU sliding window fixed in v0.2.0. Only synthetic tests crossed the window.
- Ministral 3 CPU rejects `--ctx` beyond original context.
- `--chat` and server skip template system prompts. Send your own.
- Setting `-t` above logical CPU count slows inference sharply.

| 95B MoE, tok/s | llama.rattle | llama.cpp |
|---|---:|---:|
| Initial pass | 1.90 | **2.49** |
| Replay (llama.rattle experts in VRAM) | **53.14** | 30.45 |

[One run each](docs/receipts/v010_rtx3090_moe_cli_warmup.json) · v0.1.0 · 6 in, 32 out · `--warmup --disk-stream` on WSL2 vs CPU experts on Windows.

## More from V3sr
[chonk.cpp](https://github.com/V3sr/chonk.cpp) caches MoE experts in VRAM for llama.cpp and overlaps PCIe transfers with inference.<br>
[Hugging Face](https://huggingface.co/V3sr) · [v3sr.ca](https://v3sr.ca) · <andy@v3sr.ca>

[Apache 2.0](LICENSE) · Thanks [llama.cpp](https://github.com/ggml-org/llama.cpp) and ggml for GGUF, [Rattle](https://github.com/anthropics/rattle) for the compiler.
