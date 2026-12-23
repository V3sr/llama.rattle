"""Pass **CUDA_LINK to the final rattle_binary, alongside deps on cuda_ptx."""

CUDA_LINK = dict(
    cc_deps = ["//crates/cuda_ptx:cuda_driver"],
    foreign_stack = 4 << 20,
    axioms = ["cuda_ptx::driver::*"],
)
