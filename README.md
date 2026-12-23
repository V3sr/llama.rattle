
<picture><source media="(prefers-color-scheme: dark)" srcset="assets/hero_dark.svg"><img src="assets/hero_light.svg" width="1200" alt="llama.rattle v0.1.0 decoded Muse 30B at 334 vs 112 tok/s for llama.cpp on one RTX 3090 with DFlash-2 on both. The CPU memory safety proof covers both x86-64 executables."></picture>

llama.rattle is a llama.cpp-style GGUF engine that uses Anthropic's [Rattle](https://github.com/anthropics/rattle) instead of C++ for CPU inference and GPU host code. Only the GPU kernels use CUDA C++. Both CPU binaries (AVX2 and AVX-512) are proved memory safe down to the x86-64 bytes. Familiar llama.cpp flags, fewer models.

Dec 17 · Anthropic releases Rattle.<br>
Dec 18 · Anthropic [limits how much better Claude can get at writing GPU kernels](https://www.anthropic.com/news/expanding-safeguards-ai-research).<br>
This repo · 72 GPU kernels.

[Live Race](#live-race) · [Quickstart](#quickstart) · [Speed](#speed) · [What Is Proved](#what-is-proved) · [Usage](#usage) · [Models](#models) · [Build](#build) · [Benchmarks](docs/BENCHMARKS.md)

## Live Race
<img src="assets/race_gpu.gif" width="1200" alt="One run each of llama.rattle v0.1.0 and llama.cpp generating the same 128 token IDs on Muse 30B with DFlash-2 (0.42s vs 1.18s). Counters end at 323 vs 114 tok/s; separate three-run medians were 334 vs 112.">

*Muse 30B, RTX 3090, DFlash-2 on both. Same 128 token IDs, one run each. [Medians](#speed) use separate runs.*

## Quickstart

Standard GGUFs work. Use `-m model.gguf` locally or `-hf owner/repo:quant` to download. GPU supports fewer [models](#models).

Download [v0.1.0](https://github.com/V3sr/llama.rattle/releases/download/v0.1.0/llama.rattle-v0.1.0-linux-x86_64.tar.gz) on x86-64 Linux with Bash and curl.
```bash
release=https://github.com/V3sr/llama.rattle/releases/download/v0.1.0
curl -fLO "$release/llama.rattle-v0.1.0-linux-x86_64.tar.gz"
tar -xzf llama.rattle-v0.1.0-linux-x86_64.tar.gz && cd llama.rattle-v0.1.0-linux-x86_64
```

**CPU example** · Qwen3-0.6B
```bash
bash scripts/llama-rattle --cpu -hf Qwen/Qwen3-0.6B-GGUF:Q8_0 \
  run -t 8 --chat -n 1024 -p "Explain a hash map."
```
**GPU example** · Muse 30B with DFlash-2. NVIDIA driver 580 or newer (`libcuda.so.1`). No toolkit needed. First load repacks and caches dense weights as W4A8.

Save both files beside `ptx/`: [Muse 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf) · [DFlash-2 draft](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf). The draft (`-d`) is optional and adds speed.

```bash
./llama-rattle-gpu run -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  -d dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --chat -p "Write fibonacci(n)."
```

On an RTX 3090, this prompt ran at 80 to 128 tok/s (256 tokens). We measured [334 tok/s](#speed) on a different code prompt.

## Speed

Median tok/s · Ratio = llama.rattle / llama.cpp · [Raw samples](docs/receipts/)

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/bench_gpu_dark.svg"><img src="assets/bench_gpu_light.svg" width="1200" alt="With DFlash-2 on one RTX 3090, llama.rattle v0.1.0 decoded Muse 30B at 334.20 vs 112.31 tok/s for llama.cpp (2.98x). Without a draft on the same prompt, the two are about even at 47.90 vs 46.93 tok/s (1.02x)."></picture>

| Muse-Glimmer-1.5-30B · RTX 3090 | llama.rattle | llama.cpp | Ratio |
| - | -: | -: | -: |
| Decode, 19 in / 128 out, DFlash-2 on both | **334.20** | 112.31 | **2.98x** |
| Decode, 19 in / 128 out, no draft | 47.90 | 46.93 | 1.02x |
| Prefill, 19 tokens, no draft | **707.51** | 615.00 | **1.15x** |
| Prefill, 512 tokens, no draft | **1,760.68** | 1,618.38 | **1.09x** |

*3 runs. llama.rattle W4A8 on WSL2 vs llama.cpp Q4_K GGUF on Windows. About even without a draft.*

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/bench_cpu_dark.svg"><img src="assets/bench_cpu_light.svg" width="1200" alt="At 16 threads on a Ryzen 9 9950X3D2 (median of 10), llama.rattle v0.1.0 (AVX-512) led prefill at 1,321.86 vs 1,165.87 and 1,099.47 vs 868.90 tok/s, with decode at 73.83 vs 65.88 and 43.42 vs 42.15."></picture>

| Ryzen 9 9950X3D2 · 16 threads (AVX-512) | llama.rattle | llama.cpp | Ratio |
| - | -: | -: | -: |
| Qwen3-0.6B Q8_0 decode | **73.83** | 65.88 | **1.12x** |
| Qwen3-0.6B Q8_0 prefill | **1,321.86** | 1,165.87 | **1.13x** |
| Qwen3-1.7B Q4_K_M decode | 43.42 | 42.15 | 1.03x |
| Qwen3-1.7B Q4_K_M prefill | **1,099.47** | 868.90 | **1.27x** |

*10 alternating rounds on WSL2, same GGUF, 128 tokens per phase. 1.7B decode is within noise. At 1 thread, llama.cpp wins 0.6B prefill and 1.7B decode.*

**CPU self-speculation** reuses earlier text. On by default for supported greedy `run`, `repl` and `serve`, off for `bench`.

| `--spec` vs our own `--no-spec` | Rust edit | New prose |
| - | -: | -: |
| Qwen3-0.6B | 4.9x | 1.06x |
| Qwen3-1.7B | 3.1x | 1.10x |

*16 threads, 200 output tokens, median of 10 alternating rounds.*

<details><summary>1 and 8 threads, GPU prompts and hardware</summary>

10 alternating rounds for 0.6B at 1 thread, 5 otherwise. 1.7B decode ties at 8 threads.

| CPU model | Threads | llama.rattle decode | llama.cpp decode | llama.rattle prefill | llama.cpp prefill |
| - | -: | -: | -: | -: | -: |
| Qwen3-0.6B Q8_0 | 1 | **50.67** | 48.04 | 152.16 | **167.05** |
| Qwen3-0.6B Q8_0 | 8 | **78.67** | 73.35 | **967.73** | 820.84 |
| Qwen3-1.7B Q4_K_M | 1 | 16.32 | **18.14** | **123.42** | 99.94 |
| Qwen3-1.7B Q4_K_M | 8 | 42.56 | 42.40 | **718.42** | 531.04 |

| RTX 3090 with DFlash-2 | tok/s |
| - | -: |
| Muse 30B, chat code | 235.82 |
| Muse 30B, prose | 170.60 |
| Qwen3-8B, code | 801.04 |

Only the RTX 3090 ran v0.1.0. We test-assembled one `sm_80` PTX set for `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120`.
</details>

## What Is Proved

<picture><source media="(prefers-color-scheme: dark)" srcset="assets/proof_arch_dark.svg"><img src="assets/proof_arch_light.svg" width="1200" alt="The CPU proof covers both x86-64 executables, including AVX2 and AVX-512 assembly. The GPU host proof relies on 49 axioms for 34 CUDA symbols and memmove. All 72 PTX kernels and the GPU executable are unproved; 72 of 72 pass our static checker."></picture>

| | CPU (AVX2 and AVX-512 VNNI) | GPU (`llama-rattle-gpu`) |
| - | - | - |
| Proof covers | Memory safety of both x86-64 binaries, including SIMD assembly | Rattle host code only, assuming every foreign axiom holds |
| Foreign calls | No FFI or `unsafe` engine code | 34 CUDA Driver API symbols and `memmove` |
| Foreign axioms | None | [49 axioms over 35 symbols](docs/llama_rattle_gpu.verdict.axioms) |

The launcher, GPU executable and all 72 kernels are unproved. 72 of 72 pass static checks. These don't prove runtime bounds, math or memory safety. Neither proof rules out wrong answers or panics. [Proof details](docs/PROOFS.md)

## Usage
```bash
bash scripts/llama-rattle --cpu repl -m Qwen3-0.6B-Q8_0.gguf -t 8
bash scripts/llama-rattle doctor
bash scripts/llama-rattle --gpu serve -m model.gguf -d draft.gguf --host 127.0.0.1 --port 8080
```
From any directory, the launcher finds `ptx/` and picks GPU, AVX-512 VNNI or AVX2. Override with `--cpu` or `--gpu`.

Keep `/v1/chat/completions` on localhost or set `--api-key KEY`. Without `max_tokens`, generation stops at a stop token or full context.

## Models

| Backend | Models | Serving |
| - | - | - |
| CPU | Dense Qwen2, Qwen3, Llama, Mistral, Phi-3, Gemma 2 and 3 | `serve -np 4` interleaves up to four replies |
| GPU | Qwen3, Muse-Glimmer, Qwen3.8 hybrid GDN | One reply at a time |
| GPU MoE | NemoChonk 95B MXFP4 | `run` only. Greedy, 256 positions including prompt |

95B streams experts on one 24 GB RTX 3090. Use `--disk-stream` to avoid pinning up to 15 GiB of host RAM.

<details><summary>20 GGML input types</summary>

`F32`, `F16`, `BF16`, `Q8_0`, `Q6_K`, `Q5_K`, `Q5_0`, `Q5_1`, `Q4_K`, `Q4_0`, `Q4_1`, `Q3_K`, `Q2_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_XXS`, `IQ2_XS`, `MXFP4`. CPU runs five natively (`F32`, `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`) and converts the rest on load. The GPU repacker reads all 20.
</details>

## Build
On x86-64 Linux, install Bazel 9.3.1 and check out [Rattle](https://github.com/anthropics/rattle) at `../rattle`.
```bash
bazel build //:llama-rattle-cpu //:llama-rattle-cpu-v4 //:llama-rattle-gpu //ptx:modules //ptx/moe:all
bazel test //... && cat bazel-bin/llama_rattle_gpu.verdict.axioms
```

## Limits

No CPU/GPU layer split. Dense and hybrid GPU models reject `-ngl 0`. Use `llama-rattle-cpu` instead.

| 95B MoE, tok/s | llama.rattle | llama.cpp |
| - | -: | -: |
| First pass | 1.90 | **2.49** |
| Replay (llama.rattle experts in VRAM) | **53.14** | 30.45 |

[One run each](docs/receipts/v010_rtx3090_moe_cli_warmup.json), 6 tokens in, 32 out. llama.rattle used `--warmup --disk-stream` on WSL2, llama.cpp used CPU experts on Windows.

## More from V3sr
[chonk.cpp](https://github.com/V3sr/chonk.cpp) caches MoE experts in VRAM for llama.cpp and overlaps PCIe transfers with inference.<br>
[Hugging Face](https://huggingface.co/V3sr) · [v3sr.ca](https://v3sr.ca) · <andy@v3sr.ca>

[Apache 2.0](LICENSE) · Thanks to the [llama.cpp](https://github.com/ggml-org/llama.cpp) and ggml authors for GGUF and to the [Rattle](https://github.com/anthropics/rattle) team for the compiler.
