#!/usr/bin/env bash
# Downloads a GGUF model from Hugging Face, and runs llama-rattle-cpu or llama-rattle-gpu with it.
#
#     bash scripts/llama-rattle-hf.sh [--cpu|--gpu] OWNER/REPO[:QUANT] [COMMAND] [OPTIONS]
#
# With nothing after the model, this only downloads it and prints where it is. Otherwise the rest goes to the program:
#
#     bash scripts/llama-rattle-hf.sh Qwen/Qwen3-0.6B-GGUF:Q8_0 run --chat -p "Hello"
#
# Those programs have no network code, so this is the only part that downloads anything. It needs curl.
# Models are kept in $XDG_CACHE_HOME/llama.rattle/hf or ~/.cache/llama.rattle/hf, where `-hf` finds them. What is there
# already isn't downloaded again, and a download that was cut off goes on where it stopped.
#
#     HF_TOKEN            for a private or gated repo
#     LLAMA_RATTLE_BIN    the folder of the programs, if they are neither beside this script, nor in bazel-bin or PATH
set -euo pipefail
export LC_ALL=C

fail() {
    echo "llama-rattle-hf: $*" >&2
    exit 1
}

usage() {
    sed -n '2,/^set -/{/^#/s/^# \{0,1\}//p;}' "${BASH_SOURCE[0]}"
}

# ---- What to get

PROGRAM=llama-rattle-cpu
case "${1:-}" in
    --cpu) shift ;;
    --gpu) PROGRAM=llama-rattle-gpu; shift ;;
esac
case "${1:-}" in
    "") usage >&2; exit 1 ;;
    -h | --help | help) usage; exit 0 ;;
esac
SPEC="$1"
shift

# The same rules as in crates/hf_fetch, so that both name the same files.
is_segment() {
    [[ ${#1} -ge 1 && ${#1} -le 128 && "$1" != . && "$1" != .. && "$1" != *[!A-Za-z0-9._-]* ]]
}
is_name() {
    is_segment "$1" && [[ "$1" != *--* && "$1" != *..* && "$1" != [-.]* && "$1" != *[-.] ]]
}
is_path() {
    local rest="$1/"
    while [[ -n "$rest" ]]; do
        is_segment "${rest%%/*}" || return 1
        rest="${rest#*/}"
    done
}

NAME="${SPEC#https://}"
case "$NAME" in
    hf.co/* | huggingface.co/*) NAME="${NAME#*/}" ;;
    *) [[ "$NAME" == "$SPEC" ]] || fail "\`$SPEC\` isn't a link to hf.co or huggingface.co" ;;
esac
QUANT=""
if [[ "$NAME" == *:* ]]; then
    QUANT="${NAME#*:}"
    NAME="${NAME%%:*}"
    is_segment "$QUANT" || fail "\`$QUANT\` can't be a quant"
fi
OWNER="${NAME%%/*}"
REPO="${NAME#*/}"
[[ "$NAME" == */* ]] && is_name "$OWNER" && is_name "$REPO" ||
    fail "\`$SPEC\` isn't of the form OWNER/REPO or OWNER/REPO:QUANT"

if [[ "${XDG_CACHE_HOME:-}" == /* ]]; then
    ROOT="$XDG_CACHE_HOME/llama.rattle/hf"
else
    ROOT="${HOME:?is not set, so there is no cache folder}/.cache/llama.rattle/hf"
fi
FOLDER="$ROOT/$OWNER--$REPO"
LISTING="$FOLDER/main.listing"
SITE="https://huggingface.co"

# ---- Downloading

command -v curl > /dev/null || fail "this needs curl"
[[ "${HF_TOKEN:-}" != *[!A-Za-z0-9_-]* ]] || fail "HF_TOKEN has characters that a token can't have"

# The token goes through a pipe, since any user can read the arguments of a process. curl drops it when the site sends
# it on to another host.
fetch() {
    local shared=(-q --fail --location --show-error --proto =https --proto-redir =https --retry 5
        --connect-timeout 30 --speed-limit 1 --speed-time 60)
    if [[ -n "${HF_TOKEN:-}" ]]; then
        printf 'header = "Authorization: Bearer %s"\n' "$HF_TOKEN" | curl "${shared[@]}" --config - "$@"
    else
        curl "${shared[@]}" "$@"
    fi
}

size_of() {
    if [[ -f "$1" ]]; then wc -c < "$1" | tr -d ' '; else echo 0; fi
}

# Prints the size, the hash and the path of each file of the model that was asked for, with a tab between them.
# Every token of the JSON gets a line of its own, and the second part picks as `select_files` does.
select_files() {
    grep -oE '"([^"\\]|\\.)*"|[][{}:,]|[^][{}:,"[:space:]]+' "$1" | awk -v quant="$QUANT" -v repo="$NAME" '
        function stop(why) { print "llama-rattle-hf: `" repo "`" why > "/dev/stderr"; failed = 1; exit 1 }
        function bare(text) { return substr(text, 2, length(text) - 2) }

        # 0 for the plain tag, 1 for one after "ud-", and 2 if the tag is not a word of the name.
        function rank(name, tag,    at, from, before, after, best, found) {
            name = tolower(name); tag = tolower(tag); best = 2; from = 1
            while ((at = index(substr(name, from), tag)) > 0) {
                at += from - 1
                before = at == 1 ? "/" : substr(name, at - 1, 1)
                after = substr(name, at + length(tag), 1)
                if (index("-._/", before) && (after == "" || index("-./", after))) {
                    found = at > 3 && substr(name, at - 3, 3) == "ud-" ? 1 : 0
                    if (found < best) best = found
                }
                from = at + 1
            }
            return best
        }

        # The first name of those that fit best, or 0.
        function choose(tag,    i, r, best, place) {
            best = 2; place = 0
            for (i = 1; i <= groups; i++) {
                r = rank(name[i], tag)
                if (r < best || (r < 2 && r == best && comes_before(i, place))) { best = r; place = i }
            }
            return place
        }
        function comes_before(a, b) {
            if (name[a] "" != name[b] "") return name[a] "" < name[b] ""
            return total[a] < total[b]
        }

        function add(path, size, hash,    stem, base, index_of, count, i) {
            if (path !~ /\.gguf$/) return
            stem = substr(path, 1, length(path) - 5)
            base = tolower(stem); sub(/.*\//, "", base)
            if (base ~ /mmproj|imatrix|mtp-/) return
            index_of = 1; count = 1
            if (stem ~ /-[0-9][0-9][0-9][0-9][0-9]-of-[0-9][0-9][0-9][0-9][0-9]$/) {
                count = substr(stem, length(stem) - 4) + 0
                index_of = substr(stem, length(stem) - 13, 5) + 0
                stem = substr(stem, 1, length(stem) - 15)
                if (index_of < 1 || index_of > count || count > 256) return
            }
            for (i = 1; i <= groups; i++) if (name[i] "" == stem "" && total[i] == count) break
            if (i > groups) { groups = i; name[i] = stem; total[i] = count }
            seen[i, index_of]++
            line[i, index_of] = size "\t" hash "\t" path
        }

        $0 == "{" || $0 == "[" {
            depth++
            if (depth == 1 && $0 != "[") stop(" has a listing that is not an array")
            if (depth == 2) { kind = path = size = oid = lfs = "" }
            if (depth == 3) outer = key
            key = ""; is_value = 0; next
        }
        $0 == "}" || $0 == "]" {
            if (depth == 2 && kind != "directory") {
                if (path == "" || size !~ /^[0-9]+$/) stop(" has a listing with a file that has no path or size")
                add(path, size, lfs == "" ? oid : lfs)
            }
            depth--; is_value = 0; next
        }
        $0 == ":" { is_value = 1; next }
        $0 == "," { is_value = 0; next }
        !is_value { key = bare($0); next }
        depth == 2 && key == "type" { kind = bare($0) }
        depth == 2 && key == "path" { path = bare($0) }
        depth == 2 && key == "size" { size = $0 }
        depth == 2 && key == "oid" { oid = bare($0) }
        depth == 3 && key == "oid" && outer == "lfs" { lfs = bare($0) }

        END {
            if (failed) exit 1
            if (depth != 0) stop(" has a listing that ends too early")
            if (!groups) stop(" has no GGUF model")
            if (quant != "") {
                place = choose(quant)
                if (!place) {
                    names = ""
                    for (i = 1; i <= groups; i++) names = names "\n    " name[i]
                    stop(" has no `" quant "` model, but has" names)
                }
            } else {
                place = choose("Q4_K_M")
                if (!place) place = choose("UD-Q4_K_XL")
                if (!place) place = choose("Q4_K")
                if (!place) place = choose("Q8_0")
                if (!place) for (place = i = 1; i <= groups; i++) if (comes_before(i, place)) place = i
            }
            for (i = 1; i <= total[place]; i++) {
                if (seen[place, i] != 1) stop(" has " seen[place, i] + 0 " files for shard " i " of " total[place])
            }
            for (i = 1; i <= total[place]; i++) print line[place, i]
        }'
}

# Whether the cache has a whole file. One with no hash beside it was put there by the user.
is_cached() {
    [[ -f "$1" && "$(size_of "$1")" == "$2" ]] && { [[ ! -f "$1.etag" ]] || [[ "$(cat "$1.etag")" == "$3" ]]; }
}

download() {
    local path="$1" size="$2" hash="$3" target="$FOLDER/$1" part have
    is_segment "$hash" || fail "\`$path\` has no usable hash in the repo's listing"
    mkdir -p "$(dirname "$target")"
    part="$target.$hash.part"
    exec 9>> "$part"
    if command -v flock > /dev/null; then
        flock -n 9 || fail "another process is downloading \`$path\`"
    fi

    have="$(size_of "$part")"
    if ((have > size)); then
        : > "$part"
        have=0
    fi
    if ((have < size)); then
        echo "downloading $path ($size bytes$( ((have == 0)) || echo ", of which $have are there"))" >&2
        local options=(--output "$part" --url "$SITE/$NAME/resolve/main/$path")
        ((have == 0)) || options+=(--continue-at "$have")
        if [[ -t 2 ]]; then options+=(--progress-bar); else options+=(--silent); fi
        fetch "${options[@]}" || fail "the download of \`$path\` stopped, so run this again to go on"
    fi
    have="$(size_of "$part")"
    ((have == size)) || fail "\`$path\` has $have bytes and not $size, so run this again"
    # The hash of a file in LFS, which any model is, is the SHA-256 of its content.
    if [[ ${#hash} == 64 ]] && command -v sha256sum > /dev/null; then
        if [[ "$(sha256sum < "$part")" != "$hash "* ]]; then
            rm -f "$part"
            fail "\`$path\` doesn't have the hash of the repo's listing, so it was thrown away"
        fi
    fi
    # Written first, so that the file never stands beside the hash of an older one.
    printf '%s' "$hash" > "$target.etag"
    mv -f "$part" "$target"
    exec 9>&-
}

# Fills PATHS. Fails if the cache doesn't have all of the model.
look() {
    local size hash path
    PATHS=()
    while IFS=$'\t' read -r size hash path; do
        is_path "$path" || fail "\`$NAME\` has a file with an unsafe name"
        PATHS+=("$FOLDER/$path")
        is_cached "$FOLDER/$path" "$size" "$hash" || return 1
    done <<< "$FILES"
}

FILES=""
if [[ -f "$LISTING" ]]; then
    FILES="$(select_files "$LISTING" 2> /dev/null)" || FILES=""
fi
if [[ -z "$FILES" ]] || ! look; then
    mkdir -p "$FOLDER"
    fresh="$(mktemp "$FOLDER/listing.XXXXXX")"
    trap 'rm -f "$fresh"' EXIT
    fetch --silent --output "$fresh" --url "$SITE/api/models/$NAME/tree/main?recursive=true" ||
        fail "can't list \`$NAME\`. Check the name, and set HF_TOKEN if the repo is private or gated"
    FILES="$(select_files "$fresh")" || exit 1
    mv -f "$fresh" "$LISTING"
    if ! look; then
        while IFS=$'\t' read -r size hash path; do
            is_path "$path" || fail "\`$NAME\` has a file with an unsafe name"
            is_cached "$FOLDER/$path" "$size" "$hash" || download "$path" "$size" "$hash"
        done <<< "$FILES"
        look || fail "the cache doesn't have all of \`$NAME\`"
    fi
fi

# ---- Running

if (($# == 0)); then
    printf '%s\n' "${PATHS[@]}"
    exit 0
fi
((${#PATHS[@]} == 1)) || fail "the model is split into ${#PATHS[@]} files, and the engine reads a model from one"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN=""
for it in ${LLAMA_RATTLE_BIN:+"$LLAMA_RATTLE_BIN/$PROGRAM"} "$HERE/$PROGRAM" "$HERE/../$PROGRAM" \
    "$HERE/../bazel-bin/${PROGRAM//-/_}"; do
    if [[ -f "$it" && -x "$it" ]]; then
        RUN="$it"
        break
    fi
done
[[ -n "$RUN" ]] || RUN="$(command -v "$PROGRAM")" || fail "can't find $PROGRAM, so set LLAMA_RATTLE_BIN to its folder"

if [[ "$1" == -* ]]; then
    exec "$RUN" -m "${PATHS[0]}" "$@"
fi
COMMAND="$1"
shift
exec "$RUN" "$COMMAND" -m "${PATHS[0]}" "$@"
