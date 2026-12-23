# What is proved, and what is trusted

llama.rattle is written in Rattle, whose compiler turns contracts (`requires`, `ensures`) into AnTT theorems and refuses to build a crate that doesn't meet them. A successful `bazel build` is the proof check. This page lists those theorems, what they leave out, and what you have to trust.

In short:

- **The two CPU programs are proved memory safe down to the bytes of the x86-64 executable**, with no FFI, no `unsafe` and no axioms.
- **The Rattle host code of the GPU program is proved only if every foreign contract is true.** There is one axiom for each foreign function that is used.
- **The GPU PTX kernels and the GPU executable remain unproved.** All 72 of 72 production `.ptx`-file kernels pass a static checker whose rules are proved. Passing it is not a proof of the kernel.

## Trust boundary

| | CPU: `llama-rattle-cpu` (AVX2) and `llama-rattle-cpu-v4` (AVX-512 VNNI) | GPU: `llama-rattle-gpu` |
|---|---|---|
| Foreign code | None: no FFI and no `unsafe` | `libcuda.so` and `memmove`: 49 axioms for 35 foreign symbols, of which 34 are from the CUDA Driver API |
| What the verdict covers | The whole program, from MIR to the bytes of the x86-64 executable, for each binary's instruction set | The Rattle host code, if every foreign contract is true. No theorem covers the resulting GPU executable |
| Axioms | None | One for each foreign function that is used. The build prints them and writes them to [`llama_rattle_gpu.verdict.axioms`](llama_rattle_gpu.verdict.axioms) |
| File parsing | Proved bounds (`format`) | Proved bounds (`format`), for GGUF v3 files and for packed W4A8 containers |
| Arithmetic of the model | Rattle, including proved AVX2 and AVX-512 VNNI `asm fn` kernels. Memory safety and the integer dot products are proved. Floating-point accuracy is tested | PTX kernels, which are unproved. All 72 of 72 production `.ptx`-file kernels pass the static checker in `crates/ptx_verify` (see [`PTX_VERIFY_REPORT.md`](PTX_VERIFY_REPORT.md)) |
| Speculative decoding | `spec-lossless` proves that speculation commits exactly the greedy tokens, **assuming `rows_exact`**: a row of a batch picks the same token as that row alone. `rows_exact` is tested, not proved | The shape of the draft tree is proved in `crates/spec_tree`. Drafting and verification run in unproved PTX. The host checks the counts they return and commits with proved arithmetic |
| KV cache | Each row is proved to be inside its buffer | The host sizes each table with proved arithmetic. Which addresses a kernel then touches is not proved |

The exact limit on the GPU side:

> GPU PTX kernels and the GPU executable remain unproved; runtime global load/store addresses, buffer contents, host launch-site integration, `ptxas`, `libcuda.so`, GPU hardware, and FP accuracy remain trusted; runtime global memory bounds are not proved for any kernel.

One false axiom voids every guarantee of the GPU build, including memory safety. Read `crates/cuda_ptx/src/driver.rt` and `crates/moe_gpu/src/cuda_driver.rt`, where each foreign contract is one or two lines.

Every build also trusts what every Rattle program does: the AnTT kernel and elaborator, the front end that turns source into MIR, the semantics of MIR, the contracts of `std`, the models of x86-64 and Linux, the build driver and Bazel.

The launcher `scripts/llama-rattle` is a shell script outside the proof. It reads `/proc/cpuinfo` and picks the AVX-512 program only if the CPU has every feature that program needs. The verdict of each program covers runs on a CPU with its instruction set.

## Theorems

"Total" means that a function always returns: it can't panic, overflow, read out of bounds or loop forever.

### `crates/format`: file headers

Every function here is total, for any input bytes.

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

Every function here is total.

| Function or theorem | What is stated |
|---|---|
| `swa_ring_slot` | The slot is `position % ring_len`, and inside the ring |
| `prefill_chunk_size` | A chunk has 1 to 128 tokens and at most what is left. A chunk of 128 ends within the window and its 64 slots of padding |
| `kv_slot_offset` | An accepted row is `(layer * max_ctx + position) * stride`, and all of it is inside the table |
| `verify_draft_prefix` | The accepted length is the longest prefix on which the draft equals the target's choices |
| `apply_commit_rollback` | The new length is the old one, plus accepted tokens, plus 1 for a bonus token, and at most `max_ctx` |
| `spec-lossless`, `accepted-lossless`, `round-lossless`, `spec-progress`, `spec-lossless-cut`, `kv-rollback` | By induction, any number of speculative rounds with any drafter commits exactly the tokens of greedy decoding, **assuming `rows_exact`**. `settle_round` ties the theorem to the code |
| `suffix_window_width`, `kv_quant_row_bytes`, `gdn_state_offset`, `gdn_snapshot_offset` | Window width, bytes of an FP16, Q8 or Q4_1 cache row, and bounds of the live and rollback buffers of Gated DeltaNet |

`kv_quant_row_bytes`, `gdn_state_offset`, `gdn_snapshot_offset` and `le_u16_at` are proved library functions that the engines don't call.

### `crates/cpu_kernels` and `crates/cpu_simd`: CPU arithmetic

- **`cpu_kernels`**: `dot_i8_32` is the exact integer dot product and can't overflow. `argmax` returns a valid index. The slots and rows of the KV cache are in bounds. `verify_batch_at` checks a batch of drafted tokens row by row and rolls back what it rejects.
- **`cpu_simd/meet` (AVX2)**: `meet` for `Q4_K` and `meet_six` for `Q6_K` are `asm fn` tiles, proved from the integer sum they compute (`IsMet`, `IsSixMet`) down to their machine code.
- **`cpu_simd/meet_vnni` (AVX-512 VNNI)**: `meet_vnni8` and `meet_six_vnni8` are proved down to EVEX `vpdpbusd` machine code. They meet the same `IsMet` and `IsSixMet` contracts as the AVX2 tiles, so both give the same integers.

### `crates/ptx_verify`: rules of the static PTX checker

- **20 `pub` AnTT theorems and lemmas, 0 axioms:** `nat-trichotomy`, `nat-ne-order`, `aligned-sum`, `aligned-mul`, `global-access-physical`, `step-mul`, `stride-disjoint-1d`, `mixed-radix-2d-disjoint`, `mixed-radix-3d-disjoint`, `linear-tid-bound`, `linear-tid-injective`, `grid-1d-bounds-and-disjoint`, `single-writer-race-free`, `parity-split`, `cp-async-parity-disjoint`, `host-separation-non-aliasing`, `taint-join-uniform`, `quotient-uniformity`, `quotient-uniformity-mod` and `two-thread-safety-meta`.
- **11 `#[total]` checkers** whose contracts are proved against those rules.

The theorems are about the rules and the checkers, not about the kernels. [`PTX_VERIFY_REPORT.md`](PTX_VERIFY_REPORT.md) has the full list of kernels, the checks and their limits.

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

- **`rows_exact`.** `spec-lossless` assumes that each row of a batch picks the same token as that row alone. Floating-point sums can depend on their order, so tests compare the two bit for bit.
- **The GPU kernels.** The static checker covers uniform barriers, writes to read-only parameters, alignment of fixed offsets, declared `.shared` and `.local` bounds, and the order of `cp.async` copies. It doesn't work out which global addresses a kernel touches at run time, look at what is in a buffer, or check a launch as it happens.
- **Correct inference and freedom from panics.** Functions that aren't total can panic on a failed `assert!`. Any program can run out of memory or stack.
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

# Run all test suites, including the static checker on every production PTX file.
bazel test //...
```
