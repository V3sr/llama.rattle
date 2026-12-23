"""The processor of the programs and crates in AVX-512 VNNI."""

# The crate of the machine code and the program above it both have to name this. If neither does, the reference runs.
PROCESSOR = "x86-64-v4+vbmi2+vnni+vpopcntdq"
