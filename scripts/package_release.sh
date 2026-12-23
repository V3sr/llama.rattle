#!/usr/bin/env bash
# Builds dist/llama.rattle-v<VERSION>-linux-x86_64.tar.gz and dist/SHA256SUMS.txt.
#
#     bash scripts/package_release.sh
#
# Needs Linux on x86-64, Bazel, and GNU tar. `bazel build` proves what it builds, so a crate whose proof fails stops
# the release here. The same commit and the same executables give the same archive, byte for byte.
# It publishes nothing.
set -euo pipefail
export LC_ALL=C

cd "$(dirname "${BASH_SOURCE[0]}")/.."

fail() {
    echo "package_release: $*" >&2
    exit 1
}

[[ "$(uname -sm)" == "Linux x86_64" ]] || fail "this needs Linux on x86-64"
VERSION="$(sed -n 's/^ *version = "\([0-9.]*\)",$/\1/p' MODULE.bazel | head -n 1)"
[[ -n "$VERSION" ]] || fail "MODULE.bazel has no version"

NAME="llama.rattle-v$VERSION-linux-x86_64"
DIST="$PWD/dist"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
STAGE="$WORK/$NAME"

# ---- Build. Stale outputs survive a failed build, so only the exit status counts, and `set -e` acts on it.

bazel build //:llama-rattle-cpu //:llama-rattle-cpu-v4 //:llama-rattle-gpu //ptx:modules //ptx/moe:all
BIN="$(bazel info bazel-bin)"

# ---- Stage

mkdir -p "$STAGE/ptx/moe" "$STAGE/docs" "$STAGE/scripts"
install -m 755 "$BIN/llama_rattle_cpu" "$STAGE/llama-rattle-cpu"
install -m 755 "$BIN/llama_rattle_cpu_v4" "$STAGE/llama-rattle-cpu-v4"
install -m 755 "$BIN/llama_rattle_gpu" "$STAGE/llama-rattle-gpu"
install -m 755 scripts/llama-rattle "$STAGE/scripts/llama-rattle"
install -m 755 scripts/llama-rattle-hf.sh "$STAGE/scripts/llama-rattle-hf.sh"
install -m 644 ptx/sm86_*.ptx ptx/kernels_manifest.json "$STAGE/ptx/"
install -m 644 ptx/moe/sm86_moe_w4a8.ptx ptx/moe/moe_manifest.json "$STAGE/ptx/moe/"
install -m 644 docs/PROOFS.md "$STAGE/docs/"
install -m 644 LICENSE "$STAGE/"
# What the GPU executable's verdict assumes about libcuda.so.
install -m 644 "$BIN/llama_rattle_gpu.verdict.axioms" "$STAGE/docs/llama_rattle_gpu.verdict.axioms"
if [[ -f README.md ]]; then
    install -m 644 README.md "$STAGE/"
fi

# ---- Check what is about to ship

# Both CPU verdicts have no axioms, so a list of them means that foreign code got in.
[[ ! -s "$BIN/llama_rattle_cpu.verdict.axioms" ]] || fail "the CPU executable assumes axioms"
[[ ! -s "$BIN/llama_rattle_cpu_v4.verdict.axioms" ]] || fail "the AVX-512 CPU executable assumes axioms"
# The launcher and the programs each have a copy of the version. The AVX-512 program is left out, since it may not run
# on this CPU, and it is built from the same source as the other.
for program in llama-rattle-cpu scripts/llama-rattle; do
    said="$("$STAGE/$program" --version)" || fail "$program doesn't start"
    [[ "$said" == "llama.rattle $VERSION" ]] || fail "$program says '$said', but MODULE.bazel says $VERSION"
done
if grep -rlE '\[PENDING [A-Z ]+\]' "$STAGE"; then
    fail "the files above still have placeholders"
fi
# The home folder or checkout of whoever builds this is nobody else's business.
for private in "$HOME" "$PWD"; do
    if [[ "$private" != / ]] && grep -rlF -- "$private/" "$STAGE"; then
        fail "the files above contain the path $private"
    fi
done

# ---- Pack

if [[ -z "${SOURCE_DATE_EPOCH:-}" ]]; then
    SOURCE_DATE_EPOCH="$(git log -1 --format=%ct 2> /dev/null)" || fail "set SOURCE_DATE_EPOCH, since there is no commit to date the files by"
fi
mkdir -p "$DIST"
tar --create --format=ustar --sort=name --mtime="@$SOURCE_DATE_EPOCH" --owner=0 --group=0 --numeric-owner \
    --directory "$WORK" "$NAME" | gzip -9 --no-name > "$WORK/$NAME.tar.gz"
mv "$WORK/$NAME.tar.gz" "$DIST/"
cd "$DIST"
sha256sum "$NAME.tar.gz" > SHA256SUMS.txt
sha256sum --check SHA256SUMS.txt
tar --list --file "$NAME.tar.gz"
