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

# Simulate a machine with a GPU even in CPU-only CI. Never call the real driver.
sed -i '/^has_gpu() {/a\    return 0
/^driver_too_old() {/a\    return 1' "$WORK/llama-rattle"
programs "$V3" "$V4" llama-rattle-gpu
for name in llama-cli llama-server llama-bench; do
    ln -s llama-rattle "$WORK/$name"
done
route() {
    local want="$1" name="$2" got
    shift 2
    got="$(env -u LLAMA_RATTLE_BIN -u LLAMA_RATTLE_ISA bash "$WORK/$name" "$@")" || got="failed: $got"
    COUNT=$((COUNT + 1))
    if [[ "$got" != "$want" ]]; then
        echo "WRONG $name $*: got '$got', expected '$want'"
        FAILED=1
    fi
}
cores "$NEED"
route "$V4 run -ngl 0" llama-cli -ngl 0
route "$V4 serve --gpu-layers 0" llama-server --gpu-layers 0
route "$V4 bench --n-gpu-layers 0" llama-bench --n-gpu-layers 0
cores "$OTHERS"
route "$V3 serve -ngl 0 --alias cli" llama-rattle -ngl 0 server --alias cli
route "$V3 run --gpu-layers 0 -p serve" llama-rattle --gpu-layers 0 run -p serve
route "$V3 run -cnv -ngl 0 -p server" llama-rattle cli -cnv -ngl 0 -p server
route "$V3 serve --no-warmup -ngl 0" llama-rattle server --no-warmup -ngl 0
route "$V3 run --conversation -ngl 0" llama-rattle --cpu cli --conversation -ngl 0
route "llama-rattle-gpu run -ngl 0 --ptx here" llama-cli --gpu -ngl 0 --ptx here
route "llama-rattle-gpu run -p -ngl --ptx here" llama-cli -p -ngl --ptx here

for flag in --metrics --no-mmap --mlock; do
    route "$V3 serve $flag -m local" llama-rattle "$flag" --cpu server -m local
done
# Even a value that looks like a command belongs to the option before it.
for flag in --spec-type -b --batch-size -ub --ubatch-size -np --parallel -c --ctx-size; do
    route "$V3 serve $flag run" llama-rattle "$flag" run --cpu server
done
route "$V3 serve --metrics --no-mmap --mlock --spec-type ngram -ngl 0" llama-rattle --metrics --no-mmap --mlock --spec-type ngram server -ngl 0
route "llama-rattle-gpu serve --metrics --spec-type dflash -md d --ptx here" llama-server --metrics --gpu --spec-type dflash -md d --ptx here
route "$V3 run -ngl 0 -p hi" llama-rattle llama-cli -ngl 0 -p hi
route "$V3 serve -ngl 0 --port 8080" llama-rattle llama-server -ngl 0 --port 8080
route "$V3 bench -ngl 0 -n 64" llama-rattle llama-bench -ngl 0 -n 64
route "$V3 serve --no-webui --log-disable -m local" llama-rattle --no-webui --log-disable --cpu server -m local
route "$V3 serve --timeout 30 -m local" llama-rattle --timeout 30 --cpu server -m local
route "$V3 serve --timeout run -m local" llama-rattle --timeout run --cpu server -m local

((FAILED == 0)) || exit 1
echo "all $COUNT pass"
