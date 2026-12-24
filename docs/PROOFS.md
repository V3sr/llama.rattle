# What is proved, and what is trusted

**Both CPU binaries are proved memory safe down to the x86-64 bytes (0 FFI).** The GPU host proof depends on 35 foreign axioms. The GPU executable and all 81 PTX kernels remain unproved. Neither proof rules out wrong answers or panics.

Rattle turns `requires` and `ensures` contracts into AnTT theorems. `bazel build` fails if a crate cannot prove them.

## Trust boundary

| | CPU: `llama-rattle-cpu` (AVX2) and `llama-rattle-cpu-v4` (AVX-512 VNNI) | GPU: `llama-rattle-gpu` |
|---|---|---|
| Scope | Whole program from MIR to x86-64 bytes for each instruction set | Rattle host code only, if every foreign contract holds; no verdict covers the GPU executable |
| Foreign code | No FFI or `unsafe` | 35 axioms for 35 symbols (1:1, 34 CUDA Driver API symbols in `libcuda.so` plus `memmove`) |
| Axioms | None | Build prints and saves [all 35](llama_rattle_gpu.verdict.axioms) |
| Parsing | `format` proves bounds | `format` proves GGUF v3 and packed W4A8 bounds |
| Arithmetic | Proved integer dot products and memory bounds through AVX2 (`meet`, `meet_six`) and AVX-512 VNNI (`meet_vnni8`, `meet_six_vnni8`) `asm fn` tiles. Floating-point accuracy tested | Tested 128/128 speculative token matches on Muse 30B and coherent replies across 6 HF dense families. GPU W4A8 and CPU Q4_K weights differ numerically |
| Static checks | | PTX 8.4, 81/81 passed, 0 deferred. 405/405 pairs with 0 spills across `sm_80..sm_120` |
| Speculation | Proves greedy tokens assuming `rows_exact` (tested, not proved) | Proved tree shape and host commit arithmetic. Host checks counts from unproved PTX drafting and verification |
| KV cache | Every row fits its buffer | Proved host table sizing. Kernel addresses unchecked by the proof |

One false axiom voids the GPU host guarantee. Each contract takes one or two lines in `crates/cuda_ptx/src/driver.rt`, re-exported by `crates/moe_gpu/src/cuda_driver.rt`.

**GPU assumptions:** runtime global load/store bounds, buffer contents, host launch integration, `ptxas`, `libcuda.so`, hardware and floating-point accuracy. No kernel has proved runtime global bounds.

**Both builds trust** the AnTT kernel and elaborator, source-to-MIR front end, MIR semantics, `std` contracts, x86-64 and Linux models, build driver and Bazel.

The unproved shell launcher `scripts/llama-rattle` checks `/proc/cpuinfo` before selecting AVX-512. Each verdict assumes all required CPU features.

## Theorems

`#[total]` functions always terminate and return (given their `requires`), without panic, overflow or out-of-bounds reads.

### `crates/format`: file headers

All functions are `#[total]` (parsers accept arbitrary bytes; `le_u*_at` require in-bounds `off`).

| Function | What is stated |
|---|---|
| `parse_gguf_header` | Equals `parse_gguf_spec`: 24 bytes, the magic `GGUF`, version 3, two counts. Anything else is `None` |
| `read_gguf_string_bounds` | Equals its spec, and an accepted string ends inside the buffer |
| `validate_tensor_range` | An accepted range has `data_base + offset + nbytes <= file_len` |
| `align_up` | The result is the next multiple of `align`, or `None` if that doesn't fit 64 bits |
| `parse_w4a8_header` | An accepted table of contents is 1 byte to 2 MiB long and ends inside the file |
| `validate_toc_entry` | `true` exactly when `data_offset + rel_off + nbytes <= file_len` |
| `le_u16_at`, `le_u32_at`, `le_u64_at` | Equal the little-endian word at that offset, which has to be inside the buffer |

### `crates/state`: cache, rollback and speculation

All functions except `settle_round` are `#[total]` (given their `requires`).

| Function or theorem | What is stated |
|---|---|
| `swa_ring_slot` | The slot is `position % ring_len`, and inside the ring |
| `prefill_chunk_size` | A chunk has 1 to 128 tokens and at most what is left. A chunk of 128 ends within the window and its 64 slots of padding |
| `kv_slot_offset` | An accepted row is `(layer * max_ctx + position) * stride`, and all of it is inside the table |
| `verify_draft_prefix` | Length of the longest draft prefix matching target choices |
| `apply_commit_rollback` | Old length + accepted tokens + 1 bonus token, bounded by `max_ctx` |
| `spec-lossless`, `accepted-lossless`, `round-lossless`, `spec-progress`, `spec-lossless-cut`, `kv-rollback` | Induction over rounds proves greedy output for any drafter **assuming `rows_exact`**. `settle_round` connects proof and implementation |
| `suffix_window_width`, `kv_quant_row_bytes`, `gdn_state_offset`, `gdn_snapshot_offset` | Window width, bytes of an FP16, Q8 or Q4_1 cache row, and bounds of the live and rollback buffers of Gated DeltaNet |

`kv_quant_row_bytes`, `gdn_state_offset`, `gdn_snapshot_offset` and `le_u16_at` are proved library functions that the engines don't call.

### `crates/cpu_kernels` and `crates/cpu_simd`: CPU arithmetic

- **`cpu_kernels`** proves exact overflow-free `dot_i8_32`, valid `argmax` indices and KV slot/row bounds. `verify_batch_at` checks draft rows and rolls back rejected tokens.
- **AVX2** · `cpu_simd/meet` proves `asm fn` tiles `meet` (Q4_K) and `meet_six` (Q6_K) from integer sums (`IsMet`, `IsSixMet`) to machine code.
- **AVX-512 VNNI** · `cpu_simd/meet_vnni` proves `meet_vnni8` and `meet_six_vnni8` (same contracts and integer results as AVX2; 24 EVEX `vpdpbusd` instructions in `llama-rattle-cpu-v4`, 0 axioms), plus proved library function `q4k_vnni` (unused by the engine).

### `crates/ptx_verify`: rules of the static PTX checker

- **20 `pub` AnTT theorems and lemmas, 0 axioms:** `nat-trichotomy`, `nat-ne-order`, `aligned-sum`, `aligned-mul`, `global-access-physical`, `step-mul`, `stride-disjoint-1d`, `mixed-radix-2d-disjoint`, `mixed-radix-3d-disjoint`, `linear-tid-bound`, `linear-tid-injective`, `grid-1d-bounds-and-disjoint`, `single-writer-race-free`, `parity-split`, `cp-async-parity-disjoint`, `host-separation-non-aliasing`, `taint-join-uniform`, `quotient-uniformity`, `quotient-uniformity-mod` and `two-thread-safety-meta`.
- **11 `#[total]` checkers** with contracts proved against these rules.

[Static checks](PTX_VERIFY_REPORT.md) · CUDA 12.4, 159 uniform barriers, 82 `cp.async` copies, 5 architectures, 0/0 spills. The proofs cover checker rules and contracts only.

### Other crates

- **`spec_tree`**: a draft tree is well formed, its depth is bounded, and its ancestor masks are sound and complete (`is_valid_tree`, `anc_mask_bit_self`, `tree_depth_bound`, `mask_sound`, `mask_complete`, `path_down`). The heap that picks its nodes stays ordered (`heap_top`, `pop_perm`).
- **`ggml_quants`**: sizes of blocks, rows and matrices don't overflow, for all 20 GGML types.
- **`gguf_repack`**: bounds of the conversion from GGUF to W4A8.
- **`model_registry`**: `plan_layer_split` (`-ngl`) adds up to all layers and puts as many on the GPU as fit.
- **`grammar`**: token masks stay in bounds, an empty mask has a fallback, and the parser stops.
- **`hf_fetch`**: `-hf` file paths are sanitized and shard numbers are in bounds.
- **`repl_server`**: bounds of the repeat-penalty ring, of the vocabulary and of the `-np` slots.
- **`moe_cache`**: bounds of the expert router, invariants of the cache, and a cache size within the memory budget. Its `eviction_victim` is a proved library function that the engine doesn't call.

## What is not proved

- **`rows_exact`** assumes a batched row picks the same token as alone. Floating-point summation order can change results. Tests compare both bit for bit.
- **Kernel behavior.** Static checks cover barriers, read-only parameters, fixed-offset alignment, declared shared/local bounds and `cp.async` staging. Device arithmetic remains trusted. Machine-checked W4A8 PTX correctness is future work (possible approach: Lean 4, `TensorLean`, arXiv:2612.05654).
- **Correct inference or panic freedom.** Non-total functions can fail `assert!`. Any program can exhaust memory or stack.
- **Speed and side channels.**

## Check it yourself

```sh
# Prove and build both CPU programs.
bazel build //:llama-rattle-cpu //:llama-rattle-cpu-v4

# A program with axioms gets a .verdict.axioms file, so this finds none.
ls bazel-bin/llama_rattle_cpu*.verdict.axioms

# Prove and build the GPU host code, and read what it assumes.
bazel build //:llama-rattle-gpu
cat bazel-bin/llama_rattle_gpu.verdict.axioms

# Run all host and contract test suites.
bazel test //...
```
