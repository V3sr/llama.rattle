# Static PTX checks (`crates/ptx_verify`)

All **72 of 72** production `.ptx`-file kernels pass the static PTX checker. The rules it applies are proved. The kernels are not.

> GPU PTX kernels and the GPU executable remain unproved; runtime global load/store addresses, buffer contents, host launch-site integration, `ptxas`, `libcuda.so`, GPU hardware, and FP accuracy remain trusted; runtime global memory bounds are not proved for any kernel.

`ptx_verify` is written in Rattle and AnTT, with no FFI, no `unsafe` and no axioms. It has three parts:

1. **20 `pub` AnTT theorems and lemmas** about alignment, bounds, disjoint accesses, barriers and double buffers.
2. **11 `#[total]` checkers** (`src/kernel_check.rt`) whose contracts are proved against those rules when the crate is built.
3. **A PTX 9.0 parser and analyzer** (`src/parser.rt`, `src/analyzer.rt`, `src/certs.rt`) that reads the `.ptx` files and applies the checkers. It rejects whatever it doesn't recognize. That it reads PTX correctly is tested, not proved.

## Result

| Module | Kernels | Pass | Deferred | Uniform barriers | `cp.async` copies |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `ptx/sm86_glimmer_fused.ptx` | 5 | 5 | 0 | 23 | 0 |
| `ptx/sm86_hybrid_gdn.ptx` | 16 | 16 | 0 | 21 | 0 |
| `ptx/moe/sm86_moe_w4a8.ptx` | 16 | 16 | 0 | 7 | 0 |
| `ptx/sm86_dense_gqa.ptx` | 7 | 7 | 0 | 25 | 0 |
| `ptx/sm86_dflash2.ptx` | 11 | 11 | 0 | 18 | 0 |
| `ptx/sm86_w4a8_imma.ptx` | 17 | 17 | 0 | 50 | 64 |
| **Total** | **72** | **72** | **0** | **144** | **64** |

All six `.ptx` modules declare `.version 9.0`, `.target sm_80`, and `.address_size 64`. Of the 144 uniform barriers, 4 (in `gdn_conv` and `gdn_filter`) are discharged by the AnTT `quotient-uniformity-mod` theorem at `block.x == 128`. The crate also checks 3 small kernels that `crates/cuda_ptx/src/ptx_emit.rt` holds as text. They are a test fixture that is never launched, so they aren't in the count.

## What the checker checks

- **Header and instructions.** The PTX version, target and address size are as expected. Each opcode and special register is on a fixed list. There are no indirect branches, unknown calls, or predicated memory or barrier instructions. The parameters match the kernel's manifest.
- **Barriers.** Every `bar.sync` is reached by all threads of a block or by none, from the post-dominators of the control-flow graph.
- **Read-only parameters.** No store goes through a pointer that comes from a read-only parameter.
- **Alignment.** The fixed offset of each global and shared access is a multiple of its width.
- **Shared and local memory.** Fixed offsets stay inside the declared `.shared` and `.local` arrays, and threads don't race on shared memory between two barriers.
- **`cp.async`.** Each copy is committed and waited for before its data is read, and the two halves of a double buffer don't overlap.
- **Atomics.** Only `atom.global.add.f32` is allowed, and only where no plain store goes to the same target.

## The 72 kernels

**`sm86_glimmer_fused.ptx` (5):** `embed_lookup`, `embed_prenorm_quant`, `post_res_quant`, `res_rms_quant`, `swiglu_quant`

**`sm86_hybrid_gdn.ptx` (16):** `gdn_ba`, `gdn_delta`, `gdn_verify`, `gdn_gate`, `gdn_commit`, `gdn_checkpoint`, `gdn_conv`, `gdn_filter`, `hybrid_rope`, `hybrid_qsa`, `hc_residual`, `qsa_rank`, `qsa_select`, `hc_normalize`, `hc_project`, `hc_mix`

`gdn_conv` and `gdn_filter` branch on `ctaid.x * 128 + tid.x > 4095` before a barrier. With blocks of 128 threads that is the same as `ctaid.x >= 32`, so all threads of a block agree. `quotient-uniformity-mod` proves it, and the checker requires `block.x == 128` for these two.

**`sm86_moe_w4a8.ptx` (16):** `moe_resume`, `moe_update_page`, `moe_argmax_f32`, `moe_topk_route_f32`, `moe_expert_mxfp4_gemv`, `moe_expert_w4a8_gemv`, `moe_superbatch_gemm`, `moe_weighted_scatter_add`, `moe_bind`, `moe_dense`, `moe_norm`, `moe_pack_a8`, `moe_hc`, `moe_conv`, `moe_delta`, `moe_attention`

**`sm86_dense_gqa.ptx` (7):** `qk_norm_rope_kv_store`, `direct_attention_quant`, `flashdecode_split`, `kv_flashdecode_split`, `flashdecode_gate_quant`, `kv_pack`, `kv_flashdecode`

**`sm86_dflash2.ptx` (11):** `setup_noise`, `f16_projection`, `conv_quant`, `conv_res_quant`, `draft_norm_quant`, `draft_store`, `draft_split`, `draft_combine_quant`, `selector_walk`, `advance_greedy`, `verify_greedy`

**`sm86_w4a8_imma.ptx` (17):** `quantize_act_int8`, `w4a8_gemv`, `w4a8_gemv_split`, `lm_head_one`, `w4a8_swiglu_one`, `w4a8_imma_4096`, `lm_head_reduce`, `reduce_splitk`, `draft_top16`, `draft_top16_reduce`, `w4a8_swiglu16`, `w4a8_imma`, `w4a8_imma_split`, `w4a8_persistent64_split`, `lm_head_block`, `w4a8_prefill64`, `w4a8_prefill128`

The last seven use a double buffer of `cp.async` copies.

## The 20 theorems

They are stated and proved in `proofs/Safety.antt`, over the definitions in `specs/Lib.antt`.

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
| `quotient-uniformity`, `quotient-uniformity-mod` | If the block size divides the limit, a bounds check on the thread number gives all threads of a block the same answer |
| `two-thread-safety-meta` | Puts the rules together for any two different threads |

`two-thread-safety-meta` has premises about addresses and buffers. The checker doesn't establish them for the production kernels, so the theorem isn't a statement about those kernels.

## The 11 checkers

`intervals_disjoint`, `check_global_access`, `check_shared_access`, `check_launch_non_aliasing`, `check_mixed_radix_2d`, `check_mixed_radix_3d`, `check_linear_1d_grid`, `check_cp_async_double_buf`, `taint_join`, `check_barrier_uniform` and `check_quotient_uniform`. Each is total.

## Tests

`bazel test //crates/ptx_verify:all` runs two suites:

- **`ptx_verify_prod_test`** runs the checker on the bytes of the six `.ptx` files and fails unless 72 of 72 kernels pass.
- **`ptx_verify_test`** has 10 of 10 unit and negative mutant tests passing. The mutants are broken on purpose, and the checker has to reject them:

| Mutant | Rejected as |
| :--- | :--- |
| Access past the end of a `.shared` array | `SharedOutOfBounds` |
| Misaligned fixed offset | `MisalignedAccess` |
| Missing `bar.sync`, or shared memory read before `cp.async.wait_group` | `SharedDataRace`, `CpAsyncProtocolViolation` |
| `bar.sync` that only some threads reach | `DivergentBarrier` |
| Store through a read-only parameter | `WriteToReadOnlyParam` |
| Overlapping buffers in one launch | `LaunchResidualViolation` |

Others give bad numbers straight to the checkers: a global access past the end of its buffer, a misaligned base, overlapping strides, a double buffer that is too small, a grid that overflows 32 bits, and a block size that doesn't divide the limit. The rest are PTX with a disallowed opcode, an indirect branch, `atom.global.cas.b32` or `atom.global.add.u32`, and a launch with the wrong block size.

The proofs have a negative check too, which you can repeat by hand. Remove `if off % width != 0 { return false; }` from `check_global_access`, and `bazel build //crates/ptx_verify:ptx_verify` fails with a counterexample.

## What remains trusted

- **Global addresses and buffer contents.** The checker doesn't work out the address of each global load and store from its register arithmetic, and it doesn't look at what a buffer holds, such as indices that a kernel reads and then follows.
- **Launches.** The host doesn't run the checker on the module it loads or on the arguments it launches with.
- **The reading of PTX.** The parser, the analyzer, and the model of how PTX behaves and how threads interleave.
- **Everything below PTX.** `ptxas`, `libcuda.so`, event order between streams, the GPU hardware and floating-point accuracy.
