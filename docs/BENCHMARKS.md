# Benchmarks

Every number on this page comes from a JSON receipt in [`docs/receipts`](receipts). A receipt holds the raw samples, so anyone can compute each median again. Ratios are llama.rattle divided by llama.cpp, so above 1.00x means that llama.rattle is faster.

## Machine

| Part | Used |
| - | - |
| CPU | AMD Ryzen 9 9950X3D2, 16 cores, 32 threads |
| GPU | NVIDIA GeForce RTX 3090, 24 GB. Driver: 610.88 (PTX 9.0 requires driver 580 or newer) |
| OS | Ubuntu 24.04 x86-64 under WSL2 for llama.rattle and for llama.cpp on the CPU. Windows 11 for llama.cpp on CUDA |
| llama.rattle | v0.1.0 release binaries: `llama-rattle-cpu` (AVX2), `llama-rattle-cpu-v4` (AVX-512 VNNI) and `llama-rattle-gpu` |
| llama.cpp | Stock upstream. CPU build: `a507443`, `-march=native`. CUDA build: `e86f02bcd` (build 12995), `-ngl 99 -fa on` |

## Method

- **Runs.** One warmup run is thrown away before timed samples. GPU runs report the median of 3 timed runs (single runs are marked `(r=1)`). CPU runs alternate engines within every round (rotating order each round and logging CPU load before each round) for 10 rounds on all 16-thread rows, 0.6B at 1 thread, and all `--spec` comparisons, and 5 rounds on the remaining 1- and 8-thread rows. Earlier 3-run sequential CPU receipts had wide run-to-run spread and were replaced by these interleaved runs on the same unchanged binaries.
- **Same session.** Both engines run on the same machine, in the same session, on the same prompt. A result without such a control says so.
- **Greedy.** Both engines pick the most likely token, so the output can be compared token by token.
- **Decode excludes prefill.** The first token comes out of prefill, so decode timing starts after it.
- **Weights.** On the CPU both engines load the same GGUF file. On the GPU llama.rattle runs W4A8 weights under WSL2, and llama.cpp runs a Q4_K GGUF file on Windows.

## CPU

`p=128`, `n=128`, tokens per second. Both llama.rattle binaries have no FFI, no `unsafe` and no axioms (see [`PROOFS.md`](PROOFS.md)). Ratios below compare AVX-512 (`llama-rattle-cpu-v4`, selected by default on this CPU) to llama.cpp. Each receipt records the per-round order and WSL CPU load alongside every raw sample.

### Qwen3-0.6B Q8_0

| Threads (rounds) | AVX2 decode | AVX-512 decode | llama.cpp decode | AVX-512 ratio | AVX2 prefill | AVX-512 prefill | llama.cpp prefill | AVX-512 ratio | Receipts |
| - | -: | -: | -: | -: | -: | -: | -: | -: | - |
| 1 (`r=10`) | 50.97 | 50.67 | 48.04 | 1.05x | 153.16 | 152.16 | 167.05 | 0.91x | [`v3`](receipts/v010_cpu_v3_qwen3_0.6b_t1.json), [`v4`](receipts/v010_cpu_v4_qwen3_0.6b_t1.json) |
| 8 (`r=5`) | 77.09 | 78.67 | 73.35 | 1.07x | 876.71 | 967.73 | 820.84 | 1.18x | [`v3`](receipts/v010_cpu_v3_qwen3_0.6b_t8.json), [`v4`](receipts/v010_cpu_v4_qwen3_0.6b_t8.json) |
| 16 (`r=10`) | 74.03 | 73.83 | 65.88 | 1.12x | 1,449.76 | 1,321.86 | 1,165.87 | 1.13x | [`v3`](receipts/v010_cpu_v3_qwen3_0.6b_t16.json), [`v4`](receipts/v010_cpu_v4_qwen3_0.6b_t16.json) |

llama.cpp control: [`v010_cpu_llamacpp_qwen3_0.6b.json`](receipts/v010_cpu_llamacpp_qwen3_0.6b.json). At 1 thread, `llama-bench` logged one `0.00` prefill sample (round 4) and one `381.05` decode clock-jump sample (round 8); the 10-round medians above include all 10 raw samples (`167.72` prefill and `46.75` decode excluding those two glitches).

### Qwen3-1.7B Q4_K_M

| Threads (rounds) | AVX2 decode | AVX-512 decode | llama.cpp decode | AVX-512 ratio | AVX2 prefill | AVX-512 prefill | llama.cpp prefill | AVX-512 ratio | Receipts |
| - | -: | -: | -: | -: | -: | -: | -: | -: | - |
| 1 (`r=5`) | 15.87 | 16.32 | 18.14 | 0.90x | 95.63 | 123.42 | 99.94 | 1.23x | [`v3`](receipts/v010_cpu_v3_qwen3_1.7b_q4km_t1.json), [`v4`](receipts/v010_cpu_v4_qwen3_1.7b_q4km_t1.json) |
| 8 (`r=5`) | 41.97 | 42.56 | 42.40 | 1.00x | 579.76 | 718.42 | 531.04 | 1.35x | [`v3`](receipts/v010_cpu_v3_qwen3_1.7b_q4km_t8.json), [`v4`](receipts/v010_cpu_v4_qwen3_1.7b_q4km_t8.json) |
| 16 (`r=10`) | 43.28 | 43.42 | 42.15 | 1.03x | 935.30 | 1,099.47 | 868.90 | 1.27x | [`v3`](receipts/v010_cpu_v3_qwen3_1.7b_q4km_t16.json), [`v4`](receipts/v010_cpu_v4_qwen3_1.7b_q4km_t16.json) |

llama.cpp control: [`v010_cpu_llamacpp_qwen3_1.7b_q4km.json`](receipts/v010_cpu_llamacpp_qwen3_1.7b_q4km.json). At 16 threads, `llama-bench` logged one `135.42` decode clock-jump sample (round 6); the 10-round median above includes all 10 raw samples (`42.04` excluding round 6).

### Speculative decoding (`--spec`)

16 threads, `n=200`, 10 interleaved rounds (`--spec` and `--no-spec` alternating order each round), AVX-512 binary. Speculation copies from earlier text, so it helps most on code edits (172/200 and 153/200 tokens accepted) and gives a small gain on novel prose (17/200 and 15/200 tokens accepted; `--no-spec` disables it). Output matched greedy decoding token for token in all four cases.

| Model and prompt | `--no-spec` | `--spec` | Ratio | Same tokens | Receipts |
| - | -: | -: | -: | - | - |
| Qwen3-0.6B Q8_0, code edit | 67.14 | 326.81 | 4.87x | 200/200 | [`spec`](receipts/v010_cpu_v4_spec_0.6b_edit.json), [`no-spec`](receipts/v010_cpu_v4_nospec_0.6b_edit.json) |
| Qwen3-1.7B Q4_K_M, code edit | 38.51 | 121.29 | 3.15x | 200/200 | [`spec`](receipts/v010_cpu_v4_spec_1.7b_edit.json), [`no-spec`](receipts/v010_cpu_v4_nospec_1.7b_edit.json) |
| Qwen3-0.6B Q8_0, novel prose | 75.95 | 80.43 | 1.06x | 200/200 | [`spec`](receipts/v010_cpu_v4_spec_0.6b_prose.json), [`no-spec`](receipts/v010_cpu_v4_nospec_0.6b_prose.json) |
| Qwen3-1.7B Q4_K_M, novel prose | 33.88 | 37.10 | 1.10x | 200/200 | [`spec`](receipts/v010_cpu_v4_spec_1.7b_prose.json), [`no-spec`](receipts/v010_cpu_v4_nospec_1.7b_prose.json) |

## GPU: RTX 3090

### Muse-Glimmer-1.5-30B against llama.cpp

All four rows are paired in the same session (`r=3`, greedy). The two decode rows use the same 19-token code prompt on both engines (`llama-server` for llama.cpp); the two prefill rows pair against `llama-bench`.

| Workload | llama.rattle | llama.cpp | Ratio | Receipts |
| - | -: | -: | -: | - |
| Code (`p=19`, `n=128`), DFlash-2 on both | 334.20 | 112.31 | 2.98x | [`rattle`](receipts/v010_rtx3090_muse30b_dflash2_code_paired.json), [`llama.cpp`](receipts/v010_rtx3090_llamacpp_muse30b_dflash2_code_paired.json) |
| Code (`p=19`, `n=128`), no draft on either | 47.90 | 46.93 | 1.02x | [`rattle`](receipts/v010_rtx3090_muse30b_nodraft_code_paired.json), [`llama.cpp`](receipts/v010_rtx3090_llamacpp_muse30b_nodraft_code_paired.json) |
| Prefill, `p=19`, no draft | 707.51 | 615.00 | 1.15x | [`rattle`](receipts/v010_rtx3090_muse30b_nodraft_p19_paired.json), [`llama.cpp`](receipts/v010_rtx3090_llamacpp_muse30b_prefill_paired.json) |
| Prefill, `p=512`, no draft | 1,760.68 | 1,618.38 | 1.09x | [`rattle`](receipts/v010_rtx3090_muse30b_nodraft_p512_paired.json), [`llama.cpp`](receipts/v010_rtx3090_llamacpp_muse30b_prefill_paired.json) |

### Without a llama.cpp control

| Workload | Decode | Prefill | Receipt |
| - | -: | -: | - |
| Muse-30B, chat code (`n=128`, DFlash-2) | 235.82 | 876.83 | [`v010_rtx3090_muse30b_dflash2_chat.json`](receipts/v010_rtx3090_muse30b_dflash2_chat.json) |
| Muse-30B, prose (`n=128`, DFlash-2) | 170.60 | 1,520.36 | [`v010_rtx3090_muse30b_dflash2_prose.json`](receipts/v010_rtx3090_muse30b_dflash2_prose.json) |
| Muse-30B, 64K context, Q4 KV cache (`n=64`, `gpu_smoke`, sequential synthetic token IDs `1..65536`; Q4 KL not measured) | 39.35 | 1,201.72 | [`v010_rtx3090_muse30b_64k_q4.json`](receipts/v010_rtx3090_muse30b_64k_q4.json) |
| Qwen3-8B code, `--spec-tree` (`n=128`) | 848.34 | 1,319.00 | [`v010_rtx3090_qwen3_8b_spectree_code.json`](receipts/v010_rtx3090_qwen3_8b_spectree_code.json) |
| Qwen3-8B code, DFlash-2 (`n=128`) | 801.04 | 1,321.68 | [`v010_rtx3090_qwen3_8b_dflash2_code.json`](receipts/v010_rtx3090_qwen3_8b_dflash2_code.json) |

### 95B mixture of experts

`NemoChonk-Nano-95B-A7B-Preview-Q4_K_M-MXFP4.gguf` is 51.2 GB, more than twice the memory of the card. It has 512 experts, of which each token uses 10. Decoding is greedy only and covers up to 256 positions, prompt included. Both engines ran in the same session on `"The capital of France is"` (`n=32`, `r=1`). llama.rattle streams experts from disk under WSL2 into a VRAM cache (`329.21 MiB` peak process RSS; OS page cache uncontrolled). llama.cpp ran on Windows 11 with `--cpu-moe -t 8 -ngl 99` and memory-mapped host experts.

| Engine and mode | First pass | Warm / replay pass | Receipt |
| - | -: | -: | - |
| `llama-rattle-gpu --warmup --disk-stream`, `n=32` `(r=1)` | 1.90 | 53.14 | [`v010_rtx3090_moe_cli_warmup.json`](receipts/v010_rtx3090_moe_cli_warmup.json) |
| `llama.cpp` (`llama-server --cpu-moe -t 8 -ngl 99`), `n=32` `(r=1)` | 2.49 | 30.45 | [`v010_rtx3090_llamacpp_moe_paired.json`](receipts/v010_rtx3090_llamacpp_moe_paired.json) |

## Other GPUs

llama.rattle ships one `.target sm_80` PTX 9.0 kernel set (requiring NVIDIA driver 580 or newer) that is test-assembled by `ptxas` with zero register spills for five architectures: `sm_80`, `sm_86`, `sm_89`, `sm_90` and `sm_120`. For v0.1.0, only `sm_86` (RTX 3090) was tested on live hardware; the other four architectures are built and spill-checked, not live-tested on v0.1.0.

The PTX kernels themselves are unproved. [`PTX_VERIFY_REPORT.md`](PTX_VERIFY_REPORT.md) says what the static checker covers and what it leaves out.

## Traces

A trace records when each token of one real answer arrived. Both traces below are paired v0.1.0 runs on the 19-token code prompt (`n=128`, DFlash-2 on both engines, 128 of 128 token IDs identical). [`scripts/render_race_video.py`](../scripts/render_race_video.py) draws a race from two of them.

| Engine | Total time | Trace |
| - | -: | - |
| llama.rattle | 420.24 ms | [`trace_gpu_llama_rattle_v010.jsonl`](traces/trace_gpu_llama_rattle_v010.jsonl) |
| llama.cpp | 1,184.75 ms | [`trace_gpu_llama_cpp_dflash2_v010.jsonl`](traces/trace_gpu_llama_cpp_dflash2_v010.jsonl) |

## Run it yourself

[`scripts/bench_matched.py`](../scripts/bench_matched.py) times both engines in turns on one machine and writes the receipt and both traces.

```sh
python scripts/bench_matched.py cpu --stock-dir llama.cpp/build/bin --rattle bazel-bin/llama_rattle_cpu \
    --stock-model model.gguf --prompt-file prompt.txt
```
