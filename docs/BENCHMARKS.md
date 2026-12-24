# Benchmarks

Median tok/s · Ratio = llama.rattle / llama.cpp unless labeled (>1.00x favors llama.rattle) · [Samples and receipts](receipts)

## Machine

| Part | Used |
| - | - |
| CPU | AMD Ryzen 9 9950X3D2, 16 cores, 32 threads |
| GPU | NVIDIA GeForce RTX 3090, 24 GB. Driver: 610.88 (v0.1.0 shipped PTX 9.0 / driver 580+; v0.2.0 ships PTX 8.4 / driver 550+) |
| OS | Ubuntu 24.04 x86-64 under WSL2 for llama.rattle and for llama.cpp on the CPU. Windows 11 for llama.cpp on CUDA |
| llama.rattle | `v0.2.0` (`0/0/35` axioms, `81/81` static PTX 8.4 checks, `405/405` `0/0` spills) plus `v0.1.0` baseline rows where labeled |
| llama.cpp | Stock upstream. CPU build: `a507443`, `-march=native`. CUDA build: `e86f02bcd` (build 12995), `-ngl 99 -fa on` |

## Method

- Discard 1 warmup. GPU median of 3 unless marked `r=1`. CPU engines rotate each round. Log CPU load before each round.
- v0.2.0: 5 alternating rounds for 12 base measurements (AVX-512, pre-release, `llama-bench`, AVX2), 8 `run` regression checks and 4 `--spec` comparisons.
- v0.1.0: 10 rounds at 16 threads, 0.6B at 1 thread and all `--spec` comparisons. Other 1- and 8-thread rows use 5.
- Same machine, session and prompt unless noted. Greedy decoding picks the most likely token for token-by-token comparisons. Decode timing excludes prefill and its opening token.
- CPU uses identical GGUFs. Muse GPU compares W4A8 on WSL2 against Q4_K GGUF on Windows.

## CPU

`p=128`, `n=128`. Ratios use this CPU's default AVX-512 (`llama-rattle-cpu-v4`). Both binaries have [zero FFI, unsafe code or axioms](PROOFS.md).

### v0.1.0 baseline · Qwen3-0.6B Q8_0

| Threads (rounds) | AVX2 decode | AVX-512 decode | llama.cpp decode | AVX-512 ratio | AVX2 prefill | AVX-512 prefill | llama.cpp prefill | AVX-512 ratio | Receipts |
| - | -: | -: | -: | -: | -: | -: | -: | -: | - |
| 1 (`r=10`) | 50.97 | 50.67 | 48.04 | 1.05x | 153.16 | 152.16 | 167.05 | 0.91x | [`v3`](receipts/v010_cpu_v3_qwen3_0.6b_t1.json), [`v4`](receipts/v010_cpu_v4_qwen3_0.6b_t1.json) |
| 8 (`r=5`) | 77.09 | 78.67 | 73.35 | 1.07x | 876.71 | 967.73 | 820.84 | 1.18x | [`v3`](receipts/v010_cpu_v3_qwen3_0.6b_t8.json), [`v4`](receipts/v010_cpu_v4_qwen3_0.6b_t8.json) |
| 16 (`r=10`) | 74.03 | 73.83 | 65.88 | 1.12x | 1,449.76 | 1,321.86 | 1,165.87 | 1.13x | [`v3`](receipts/v010_cpu_v3_qwen3_0.6b_t16.json), [`v4`](receipts/v010_cpu_v4_qwen3_0.6b_t16.json) |

llama.cpp control: [`v010_cpu_llamacpp_qwen3_0.6b.json`](receipts/v010_cpu_llamacpp_qwen3_0.6b.json). 1-thread medians include `llama-bench` glitches: `0.00` prefill (round 4), `381.05` decode (clock jump, round 8). Excluding them gives `167.72` and `46.75` respectively.

### v0.1.0 baseline · Qwen3-1.7B Q4_K_M

| Threads (rounds) | AVX2 decode | AVX-512 decode | llama.cpp decode | AVX-512 ratio | AVX2 prefill | AVX-512 prefill | llama.cpp prefill | AVX-512 ratio | Receipts |
| - | -: | -: | -: | -: | -: | -: | -: | -: | - |
| 1 (`r=5`) | 15.87 | 16.32 | 18.14 | 0.90x | 95.63 | 123.42 | 99.94 | 1.23x | [`v3`](receipts/v010_cpu_v3_qwen3_1.7b_q4km_t1.json), [`v4`](receipts/v010_cpu_v4_qwen3_1.7b_q4km_t1.json) |
| 8 (`r=5`) | 41.97 | 42.56 | 42.40 | 1.00x | 579.76 | 718.42 | 531.04 | 1.35x | [`v3`](receipts/v010_cpu_v3_qwen3_1.7b_q4km_t8.json), [`v4`](receipts/v010_cpu_v4_qwen3_1.7b_q4km_t8.json) |
| 16 (`r=10`) | 43.28 | 43.42 | 42.15 | 1.03x | 935.30 | 1,099.47 | 868.90 | 1.27x | [`v3`](receipts/v010_cpu_v3_qwen3_1.7b_q4km_t16.json), [`v4`](receipts/v010_cpu_v4_qwen3_1.7b_q4km_t16.json) |

llama.cpp control: [`v010_cpu_llamacpp_qwen3_1.7b_q4km.json`](receipts/v010_cpu_llamacpp_qwen3_1.7b_q4km.json). 16-thread decode includes a `llama-bench` clock jump (`135.42`, round 6). Excluding it gives `42.04`.

### v0.1.0 speculative decoding (`--spec`)

AVX-512, 16 threads, `n=200`, 10 rounds alternating `--spec` and `--no-spec`. Reusing earlier text helped edits most (172/200 and 153/200 accepted vs 17/200 and 15/200 for new prose). All four matched greedy decoding.

| Model and prompt | `--no-spec` | `--spec` | Ratio | Same tokens | Receipts |
| - | -: | -: | -: | - | - |
| Qwen3-0.6B Q8_0, code edit | 67.14 | 326.81 | 4.87x | 200/200 | [`spec`](receipts/v010_cpu_v4_spec_0.6b_edit.json), [`no-spec`](receipts/v010_cpu_v4_nospec_0.6b_edit.json) |
| Qwen3-1.7B Q4_K_M, code edit | 38.51 | 121.29 | 3.15x | 200/200 | [`spec`](receipts/v010_cpu_v4_spec_1.7b_edit.json), [`no-spec`](receipts/v010_cpu_v4_nospec_1.7b_edit.json) |
| Qwen3-0.6B Q8_0, novel prose | 75.95 | 80.43 | 1.06x | 200/200 | [`spec`](receipts/v010_cpu_v4_spec_0.6b_prose.json), [`no-spec`](receipts/v010_cpu_v4_nospec_0.6b_prose.json) |
| Qwen3-1.7B Q4_K_M, novel prose | 33.88 | 37.10 | 1.10x | 200/200 | [`spec`](receipts/v010_cpu_v4_spec_1.7b_prose.json), [`no-spec`](receipts/v010_cpu_v4_nospec_1.7b_prose.json) |

## GPU: RTX 3090

### v0.2.0: Muse-Glimmer-1.5-30B against llama.cpp (same session)

[Paired runs](receipts/v020_rtx3090_matched.json) · `r=3`, 1 warmup discarded, greedy, `n=128`. [Token matches](receipts/v020_parity.json) compare llama.rattle's on-device DFlash-2 tree (`K=16`, highest priority node next), linear draft, autoregressive decoding and `step_many` across all three prompts. They do not compare engines.

| Workload | llama.rattle (`v0.2.0`) | llama.cpp (CUDA) | Ratio | Notes |
| - | -: | -: | -: | - |
| Code (`p=19`, `n=128`), tree DFlash-2 (default) | **375.45** | 116.22 | **3.23x** | `112/225` accepted (15 rounds), `128/128` identical |
| Code (`p=19`, `n=128`), linear DFlash-2 | **354.27** | 116.22 | **3.05x** | `112/225` accepted (15 rounds), `128/128` identical |
| Raw chat code (`p=18`, `n=128`), tree DFlash-2 (default) | **179.95** | 107.79 | **1.67x** | `160.93` linear; `128/128` identical |
| Raw prose (`p=20`, `n=128`), tree DFlash-2 (default) | **149.27** | 100.59 | **1.48x** | `+28.4%` vs linear `116.23` (`89/570`, 38 rounds); `128/128` identical |
| Code (`p=19`, `n=128`), no draft on either | **52.25** | 48.29 | **1.08x** | `+9.1%` vs v0.1.0 `47.90` |
| Prefill, `p=19`, no draft | **750.20** | 636.48 | **1.18x** | paired vs `llama-bench.exe` |
| Prefill, `p=511` (rattle) vs `p=512` (llama.cpp), no draft | **1,768.61** | 1,640.87 | **1.08x** | paired vs `llama-bench.exe` (`511` prompt tokens in rattle) |

[Quickstart](receipts/v020_rtx3090_matched.json) · `--chat -n 1024`, `r=1`, 898 tokens. Tree **167.40 tok/s** vs linear 148.82 (+12.5%). Identical SHA-256 for the 173-character answer after thinking.

[Same-session pre-release comparison](receipts/v020_rtx3090_chat_vs_sealed.json) · DFlash-2, `r=3`, `n=128`.

- `--chat` fibonacci (`p=67`, same prompt as v0.1.0 `235.82`): **`284.33 tok/s`** default (`237.99` linear) vs `213.50` pre-release (`1.33x`, `+20.6%` vs `v0.1.0`).
- `--chat` stack prose (`p=58`, same prompt as v0.1.0 `170.60`): **`198.51 tok/s`** default (`163.30` linear) vs `150.13` pre-release (`1.32x`, `+16.4%` vs `v0.1.0`).
- Raw chat code (`p=18`): **`179.75 tok/s`** default (`159.35` linear) vs `130.89` pre-release (`1.37x`).
- Raw prose (`p=20`): **`136.20 tok/s`** default (`116.65` linear) vs `147.72` pre-release (`0.92x`). Accepted drafts fell from `92/525` to `81/690` linear and `89/570` default. Round times were `24.76 ms`, `23.85 ms` and `24.73 ms` respectively. Floating-point summation order may have changed greedy choices.

## v0.2.0 CPU · 5 alternating rounds, `0/0` axioms

[Matched sweep](receipts/v020_cpu_matched.json) · `p=128`, `n=128`. AVX2 and AVX-512 matched [64/64 greedy tokens](receipts/v020_parity.json) on both models.

| Model | Threads | AVX2 decode | AVX-512 decode | llama.cpp decode | AVX-512 vs llama.cpp | AVX2 prefill | AVX-512 prefill | llama.cpp prefill | AVX-512 vs llama.cpp |
| - | -: | -: | -: | -: | -: | -: | -: | -: | -: |
| Qwen3-0.6B Q8_0 | 1 | 43.93 | 48.60 | 41.30 | 1.18x | 153.54 | 159.15 | 174.85 | 0.91x |
| Qwen3-0.6B Q8_0 | 8 | 66.82 | 65.57 | 61.94 | 1.06x | 923.00 | 1,006.26 | 1,022.30 | 0.98x |
| Qwen3-0.6B Q8_0 | 16 | 62.89 | 60.46 | 60.72 | 1.00x | 1,314.90 | 1,332.27 | 1,146.37 | 1.16x |
| Qwen3-1.7B Q4_K_M | 1 | 16.25 | 16.22 | 17.84 | 0.91x | 98.47 | 129.90 | 100.80 | 1.29x |
| Qwen3-1.7B Q4_K_M | 8 | 34.96 | 32.83 | 31.69 | 1.04x | 508.75 | 696.16 | 539.44 | 1.29x |
| Qwen3-1.7B Q4_K_M | 16 | 33.67 | 34.26 | 36.68 | 0.93x | 869.97 | 888.10 | 739.51 | 1.20x |

[All 5 samples](receipts/v020_cpu_matched.json) count, including two `llama-bench` decode glitches. Without `0.00` at 0.6B/8 threads, llama.cpp gets `63.50` (`1.03x`). Without `122.84` at 1.7B/16 threads, it still wins at `35.62` (`0.96x`).

Same-session `run --no-spec --temp 0 -c 512 -n 64` vs pre-release, 5 alternating rounds. All 8 outputs matched bit for bit.

| Model | 16 threads | 8 threads | 1 thread |
|---|---|---|---|
| 1.7B Q4_K_M | 38.66 vs 38.55 (1.003x) | 38.99 vs 40.80 (0.956x) | 17.01 vs 16.91 (1.006x) |
| 0.6B Q8_0 | 71.12 vs 72.12 (0.986x) | 70.59 vs 67.54 (1.045x) | 49.54 vs 51.35 (0.965x) |
| Gemma-2-2B Q4_K_M | 22.13 vs 22.21 (0.996x) | 21.65 vs 21.26 (1.018x) | |

AVX-512 self-speculation · `t=16`, `n=200`, 5 alternating rounds.

| Prompt | `--spec` | `--no-spec` | Ratio | Accepted |
|---|---:|---:|---:|---:|
| 0.6B edit | 421.16 | 58.91 | 7.15x | 181/200 |
| 0.6B prose | 74.45 | 63.54 | 1.17x | 42/200 |
| 1.7B edit | 79.50 | 37.84 | 2.10x | 115/200 |
| 1.7B prose | 48.12 | 38.28 | 1.26x | 55/200 |

## v0.2.0: 6/6 dense Hugging Face models on RTX 3090 + 95B MoE `serve`

Receipts: [`v020_rtx3090_6of6_real_ggufs.json`](receipts/v020_rtx3090_6of6_real_ggufs.json) and [`v020_rtx3090_moe95b_serve.json`](receipts/v020_rtx3090_moe95b_serve.json).

- **Dense HF GGUFs** · CPU + RTX 3090, `--chat`, `r=1`. GPU rates: `Llama-3.2-1B-Instruct` (`541.45 tok/s`, 48 tok), `Qwen2.5-1.5B-Instruct` (`339.25 tok/s`, 48 tok), `Ministral-3-3B-Instruct-2512` (`261.30 tok/s`, 48 tok; also ran at `--ctx 16385` `313.11 tok/s`, 16 tok), `Phi-3.5-mini-instruct` (`head_dim=96`, `219.88 tok/s`, 48 tok; also ran at `--ctx 4097` `278.51 tok/s`, 16 tok), `Gemma-2-2B-it` (`167.85 tok/s`, 45 tok), `Gemma-3-4B-it` (`128.53 tok/s`, 48 tok). Both gave coherent replies on all 6. GPU W4A8 repacking can change tokens vs direct CPU Q4_K.
- **NemoChonk-Nano-95B `serve`** · `-np 1 -c 2048 --metrics`, `r=1`. Startup `94.27s` over WSL 9p. `/health` and `/v1/models` returned `200 OK`. `/metrics` and Web UI `GET /` passed. Cold `50.58s`, repeat `1.01s`, both `content="42"` with 20 completion tokens (reset check passed). Warm SSE: OpenAI `0.89s`, Anthropic `/v1/messages` `0.90s`.

## v0.1.0 baseline: Muse-Glimmer-1.5-30B against llama.cpp

Same session, `r=3`, greedy. Both engines decoded the same 19-token code prompt. llama.cpp used `llama-server` for decode and `llama-bench` for prefill.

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

`NemoChonk-Nano-95B-A7B-Preview-Q4_K_M-MXFP4.gguf` is 51.2 GB, more than twice the memory of the card. It has 512 experts, of which each token uses 10. In v0.1.0, decoding was greedy only and covered up to 256 positions, prompt included. Both engines ran in the same session on `"The capital of France is"` (`n=32`, `r=1`). llama.rattle streams experts from disk under WSL2 into a VRAM cache (`329.21 MiB` peak process RSS; OS page cache uncontrolled). llama.cpp ran on Windows 11 with `--cpu-moe -t 8 -ngl 99` and memory-mapped host experts.

| Engine and mode | Initial pass | Warm / replay pass | Receipt |
| - | -: | -: | - |
| `llama-rattle-gpu --warmup --disk-stream`, `n=32` `(r=1)` | 1.90 | 53.14 | [`v010_rtx3090_moe_cli_warmup.json`](receipts/v010_rtx3090_moe_cli_warmup.json) |
| `llama.cpp` (`llama-server --cpu-moe -t 8 -ngl 99`), `n=32` `(r=1)` | 2.49 | 30.45 | [`v010_rtx3090_llamacpp_moe_paired.json`](receipts/v010_rtx3090_llamacpp_moe_paired.json) |

## Other GPUs

v0.2.0 · CUDA 12.4.131, driver 550+, PTX 8.4 `.target sm_80`. All 81 kernels passed `crates/ptx_verify` static checks. `ptxas` reported zero spills on `sm_80`, `sm_86`, `sm_89`, `sm_90` and `sm_120` (405/405 pairs). Only RTX 3090 (`sm_86`) ran live. [Runtime global bounds remain unproved](PROOFS.md).

## Traces

[`scripts/render_race_video.py`](../scripts/render_race_video.py) draws the race from paired v0.1.0 token arrival times. Same 19-token code prompt, DFlash-2 on both, `n=128`, 128/128 identical IDs.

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
