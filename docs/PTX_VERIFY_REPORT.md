# Static PTX checks (`crates/ptx_verify`, v0.2.0)

**81/81 production kernels passed, 0 deferred.** The proofs cover checker rules and contracts. All 81 kernels and the GPU executable remain unproved, including runtime global memory bounds.

`ptx_verify` uses Rattle and AnTT with no FFI, `unsafe` or axioms.

1. **20 public AnTT theorems and lemmas** cover alignment, bounds, disjoint accesses, barriers and double buffers.
2. **11 `#[total]` checkers** in `src/kernel_check.rt` prove their contracts against these rules at build time.
3. **PTX 8.4/9.0 parser and analyzer** (`src/parser.rt`, `src/analyzer.rt`, `src/certs.rt`) apply the checkers and reject unknown input. Tests assess parsing accuracy. No proof covers it.

## Result

| Module | Kernels | Pass | Deferred | Uniform barriers | `cp.async` copies |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `ptx/sm86_glimmer_fused.ptx` | 5 | 5 | 0 | 26 | 0 |
| `ptx/sm86_hybrid_gdn.ptx` | 16 | 16 | 0 | 21 | 0 |
| `ptx/moe/sm86_moe_w4a8.ptx` | 16 | 16 | 0 | 7 | 0 |
| `ptx/sm86_dense_gqa.ptx` | 14 | 14 | 0 | 30 | 0 |
| `ptx/sm86_dflash2.ptx` | 13 | 13 | 0 | 22 | 0 |
| `ptx/sm86_w4a8_imma.ptx` | 17 | 17 | 0 | 53 | 82 |
| **Total** | **81** | **81** | **0** | **159** | **82** |

All six CUDA 12.4.131 modules declare `.version 8.4`, `.target sm_80`, `.address_size 64`. `ptxas` reported 0/0 register spills for 405/405 pairs across 5 architectures (`sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120`). Only RTX 3090 ran live.

Excluded from totals: 3 checked kernel fixtures stored as text in `crates/cuda_ptx/src/ptx_emit.rt` and never launched.

## What the checker checks

- **Header and instructions.** Expected version, target, address size and manifest parameters. Fixed opcode and special-register lists. No indirect branches, unknown calls or predicated memory/barrier instructions.
- **Barriers.** Control-flow post-dominators check that all or no threads in a block reach each barrier (158 `bar.sync`, 1 `bar.red.or.pred`).
- **Read-only parameters.** No stores through pointers derived from them.
- **Alignment.** Fixed global and shared offsets must be multiples of access width.
- **Shared and local memory.** Fixed offsets fit declared `.shared` and `.local` arrays. No shared races between barriers.
- **`cp.async`.** Commit and wait before reading. Double-buffer halves must be disjoint.
- **Atomics.** Only `atom.global.add.f32`, with no plain store to its target.

## The 81 kernels

**`sm86_glimmer_fused.ptx` (5):** `embed_lookup`, `embed_prenorm_quant`, `post_res_quant`, `res_rms_quant`, `swiglu_quant`

**`sm86_hybrid_gdn.ptx` (16):** `gdn_ba`, `gdn_delta`, `gdn_verify`, `gdn_gate`, `gdn_commit`, `gdn_checkpoint`, `gdn_conv`, `gdn_filter`, `hybrid_rope`, `hybrid_qsa`, `hc_residual`, `qsa_rank`, `qsa_select`, `hc_normalize`, `hc_project`, `hc_mix`

For 4 barriers in `gdn_conv` and `gdn_filter`, `quotient-uniformity-mod` proves the preceding branch uniform. The checker requires `block.x == 128`, making `ctaid.x * 128 + tid.x > 4095` equivalent to `ctaid.x >= 32` throughout each block.

**`sm86_moe_w4a8.ptx` (16):** `moe_resume`, `moe_update_page`, `moe_argmax_f32`, `moe_topk_route_f32`, `moe_expert_mxfp4_gemv`, `moe_expert_w4a8_gemv`, `moe_superbatch_gemm`, `moe_weighted_scatter_add`, `moe_bind`, `moe_dense`, `moe_norm`, `moe_pack_a8`, `moe_hc`, `moe_conv`, `moe_delta`, `moe_attention`

**`sm86_dense_gqa.ptx` (14):** `qk_norm_rope_kv_store`, `direct_attention_quant`, `flashdecode_split`, `kv_flashdecode_split`, `flashdecode_gate_quant`, `kv_pack`, `kv_flashdecode`, `dense_store`, `dense_attention`, `dense_activation`, `dense_scale`, `dense_product`, `dense_residual`, `compact_tree_all`

**`sm86_dflash2.ptx` (13):** `setup_noise`, `f16_projection`, `conv_quant`, `conv_res_quant`, `draft_norm_quant`, `draft_store`, `draft_split`, `draft_combine_quant`, `selector_walk`, `advance_greedy`, `verify_greedy`, the draft-tree selector, `verify_tree_greedy`

**`sm86_w4a8_imma.ptx` (17):** `quantize_act_int8`, `w4a8_gemv`, `w4a8_gemv_split`, `lm_head_one`, `w4a8_swiglu_one`, `w4a8_imma_4096`, `lm_head_reduce`, `reduce_splitk`, `draft_top16`, `draft_top16_reduce`, `w4a8_swiglu16`, `w4a8_imma`, `w4a8_imma_split`, `w4a8_persistent64_split`, `lm_head_block`, `w4a8_prefill64`, `w4a8_prefill128`

The last seven use multi-stage `cp.async` pipelines.

## The 20 theorems

Statements and proofs in `proofs/Safety.antt`. Definitions in `specs/Lib.antt`.

| Theorem | What it says |
| :--- | :--- |
| `nat-trichotomy`, `nat-ne-order` | Two numbers are equal or one is smaller, without classical axioms |
| `aligned-sum`, `aligned-mul` | Adding an aligned offset, or multiplying by an aligned stride, keeps alignment |
| `global-access-physical` | An access that meets `global_access_safe` is aligned, inside its buffer, and doesn't wrap around 64 bits |
| `step-mul` | `a < b` gives `a * s + s <= b * s` |
| `stride-disjoint-1d` | Different indices touch different bytes if the stride is at least the width |
| `mixed-radix-2d-disjoint`, `mixed-radix-3d-disjoint` | The same for pairs and triples of indices |
| `linear-tid-bound`, `linear-tid-injective` | `cta * bx + tid` is in range, and different threads get different numbers |
| `grid-1d-bounds-and-disjoint` | In a 1D grid whose size fits 32 bits, accesses are in bounds, aligned and disjoint |
| `single-writer-race-free` | If only one thread may write, two different threads can't both write |
| `parity-split`, `cp-async-parity-disjoint` | The buffer being filled and the buffer being read never overlap |
| `host-separation-non-aliasing` | If the buffers of a launch are disjoint, a write to one can't touch another |
| `taint-join-uniform` | A combined value is uniform exactly when both of its parts are |
| `quotient-uniformity`, `quotient-uniformity-mod` | Thread bounds checks are uniform within a block when block size divides the limit |
| `two-thread-safety-meta` | Puts the rules together for any two different threads |

`two-thread-safety-meta` has premises about addresses and buffers. The checker leaves these premises open for production kernels.

## The 11 checkers

`intervals_disjoint`, `check_global_access`, `check_shared_access`, `check_launch_non_aliasing`, `check_mixed_radix_2d`, `check_mixed_radix_3d`, `check_linear_1d_grid`, `check_cp_async_double_buf`, `taint_join`, `check_barrier_uniform` and `check_quotient_uniform`. Each is total.

## Tests

- `ptx_verify_prod_test` · `bazel test //crates/ptx_verify:all` produced the counts above.
- `ptx_verify_test` · `bazel test //...` passed unit tests and rejected deliberately broken inputs.

| Mutant | Rejected as |
| :--- | :--- |
| Access past the end of a `.shared` array | `SharedOutOfBounds` |
| Misaligned fixed offset | `MisalignedAccess` |
| Missing `bar.sync`, or shared memory read before `cp.async.wait_group` | `SharedDataRace`, `CpAsyncProtocolViolation` |
| `bar.sync` that only some threads reach | `DivergentBarrier` |
| Store through a read-only parameter | `WriteToReadOnlyParam` |
| Overlapping buffers in one launch | `LaunchResidualViolation` |

Direct checker tests cover global buffer overrun, misaligned base, overlapping strides, undersized double buffers, 32-bit grid overflow and block sizes that don't divide the limit. PTX and launch tests reject disallowed opcodes, indirect branches, `atom.global.cas.b32`, `atom.global.add.u32` and wrong block sizes.

To reproduce a proof failure, remove `if off % width != 0 { return false; }` from `check_global_access`. `bazel build //crates/ptx_verify:ptx_verify` fails with a counterexample.

## What remains trusted

- **Global loads and stores.** The checker neither derives runtime addresses from registers nor inspects buffer contents such as indirect indices.
- **Launches.** The host skips checks on loaded modules and launch arguments.
- **PTX interpretation.** Parser, analyzer, PTX semantics and thread interleaving model.
- **Below PTX.** `ptxas`, `libcuda.so`, cross-stream event order, GPU hardware and floating-point accuracy.
