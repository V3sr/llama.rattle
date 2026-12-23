#!/usr/bin/env bash
# Checks which of the CPU's programs scripts/llama-rattle picks. It needs no model, GPU or build.
#
# It runs a copy of the script that reads a made-up /proc/cpuinfo, beside two programs that only say their names.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

NEED="avx512f avx512dq avx512cd avx512bw avx512vl avx512vbmi avx512_vbmi2 avx512_vnni avx512_vpopcntdq"
# Names that have a needed one within them, or nearly.
OTHERS="fpu sse2 avx avx2 fma avx_vnni avx512ifma avx512_bf16 avx512_bitalg avx512_vp2intersect xavx512f avx512fx"

[[ "$(grep -c '/proc/cpuinfo' "$HERE/llama-rattle")" == 1 ]] || { echo "the script names /proc/cpuinfo more than once"; exit 1; }
sed "s#/proc/cpuinfo#$WORK/cpuinfo#" "$HERE/llama-rattle" > "$WORK/llama-rattle"

programs() {
    local name
    rm -rf "$WORK"/llama-rattle-cpu*
    for name in "$@"; do
        printf '#!/bin/sh\necho %s "$@"\n' "$name" > "$WORK/$name"
        chmod +x "$WORK/$name"
    done
}

# Writes a core for each argument, with those flags.
cores() {
    local flags
    : > "$WORK/cpuinfo"
    for flags in "$@"; do printf 'processor\t: 0\nflags\t\t: %s\nbugs\t\t:\n\n' "$flags" >> "$WORK/cpuinfo"; done
}

FAILED=0 COUNT=0
expect() {
    local what="$1" want="$2" got
    shift 2
    got="$(env -u LLAMA_RATTLE_BIN -u LLAMA_RATTLE_ISA "$@" bash "$WORK/llama-rattle" --cpu run -p hi 2> /dev/null)" || got="failed: $got"
    COUNT=$((COUNT + 1))
    if [[ "$got" == "$want run -p hi" ]]; then
        echo "ok    $what: $want"
    else
        echo "WRONG $what: \`$got\`, not $want"
        FAILED=1
    fi
}

V3=llama-rattle-cpu V4=llama-rattle-cpu-v4
programs $V3 $V4

cores "$OTHERS $NEED"
expect "all flags" $V4
expect "LLAMA_RATTLE_ISA=auto" $V4 LLAMA_RATTLE_ISA=auto
expect "LLAMA_RATTLE_ISA=avx2" $V3 LLAMA_RATTLE_ISA=avx2
expect "LLAMA_RATTLE_ISA=avx512, which isn't a value" $V3 LLAMA_RATTLE_ISA=avx512
cores "$NEED $OTHERS"
expect "all flags, first in the line" $V4

for flag in $NEED; do
    less="$(for it in $OTHERS $NEED; do [[ "$it" == "$flag" ]] || echo "$it"; done | tr '\n' ' ')"
    cores "$less"
    expect "no $flag" $V3
    cores "$OTHERS $NEED" "$less"
    expect "no $flag in the second core" $V3
done

cores "$OTHERS"
expect "none of the flags" $V3
: > "$WORK/cpuinfo"
expect "an empty cpuinfo" $V3
printf 'Features\t: %s\n' "$NEED" > "$WORK/cpuinfo"
expect "no line of flags" $V3
rm "$WORK/cpuinfo"
expect "no cpuinfo" $V3

cores "$OTHERS $NEED"
programs $V3
expect "no v4 program" $V3
programs $V3 $V4
chmod -x "$WORK/$V4"
expect "a v4 program that can't run" $V3
rm "$WORK/$V4"
mkdir "$WORK/$V4"
expect "a folder of that name" $V3

((FAILED == 0)) || exit 1
echo "all $COUNT pass"
