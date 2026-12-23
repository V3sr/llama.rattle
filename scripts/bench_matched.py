#!/usr/bin/env python3
"""Times stock llama.cpp and llama.rattle on one machine and writes receipts.

    python scripts/bench_matched.py cpu --stock-dir llama.cpp/build/bin --rattle bazel-bin/llama_rattle_cpu \\
        --stock-model model.gguf --prompt-file prompt.txt
    python scripts/bench_matched.py gpu --fleet path/to/fleet.py --stock-dir ... --rattle bazel-bin/llama_rattle_gpu \\
        --stock-model model.gguf --rattle-model model.glim4 --draft draft.glim4 --vocab model.gguf \\
        --prompt-file prompt.txt

It writes three files to --out (receipts/):

    bench_MODE.json             every sample and its median, both commands, the machine and the weights' hashes
    trace_MODE_llama_cpp.jsonl  when each token of one real answer arrived, for render_race_video.py
    trace_MODE_llama_rattle.jsonl

Medians come from `llama-bench` and `llama-rattle bench`, which time the same work: a prompt from an empty context,
then generation from one token. Both discard a warmup. The engines take turns, and swap who goes first each round.

Traces come from both HTTP servers, since one client clock can stamp both. `llama-cli` gives no time per token.
The trace that is kept is the one whose total time is the median of --trace-runs.

A GPU run takes the machine's GPU lock for its whole length by running itself under `fleet.py gpu-lock exec`.
"""

import argparse
import contextlib
import hashlib
import http.client
import json
import os
import platform
import shlex
import socket
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

MATCHED_SCHEMA = "llama-rattle-matched/1"
TRACE_SCHEMA = "llama-rattle-trace/1"
STOCK, RATTLE = "llama.cpp", "llama.rattle"
INSIDE_LOCK = "LLAMA_RATTLE_INSIDE_GPU_LOCK"


def fail(message):
    sys.exit(f"bench_matched: {message}")


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["cpu", "gpu"])
    parser.add_argument("--stock-dir", required=True, help="the folder with llama-bench and llama-server")
    parser.add_argument("--rattle", required=True, help="the llama-rattle binary for this mode")
    parser.add_argument("--stock-model", required=True)
    parser.add_argument("--rattle-model", help="if it isn't --stock-model")
    parser.add_argument("--draft", help="llama.rattle's draft container, for gpu")
    parser.add_argument("--vocab", help="the GGUF file with llama.rattle's tokenizer, for gpu")
    parser.add_argument("--ptx", help="the folder with llama.rattle's PTX modules, for gpu")
    parser.add_argument("--stock-args", default="", help="more words for both stock programs, such as '-fa on'")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("-p", "--prompt-tokens", type=int, default=512)
    parser.add_argument("-n", "--generated-tokens", type=int, default=128)
    parser.add_argument("-r", "--repetitions", type=int, default=5, help="samples of each engine in a round")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--prompt-file", type=Path, required=True, help="the prompt of the traces")
    parser.add_argument("--trace-tokens", type=int, default=256)
    parser.add_argument("--trace-runs", type=int, default=3)
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--exec-prefix", default="", help="runs the engines through this, as 'wsl.exe -d Ubuntu --'")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds for any one program")
    parser.add_argument("--out", type=Path, default=Path("receipts"))
    parser.add_argument("--fleet", default=os.environ.get("LLAMA_RATTLE_FLEET"), help="fleet.py, or $LLAMA_RATTLE_FLEET")
    parser.add_argument("--lock-wait", type=int, default=3600, help="seconds to wait for the GPU")
    parser.add_argument("--no-gpu-lock", action="store_true", help="on a machine where nothing else uses the GPU")
    options = parser.parse_args()
    for name in ["threads", "prompt_tokens", "generated_tokens", "repetitions", "rounds", "trace_tokens", "trace_runs"]:
        if getattr(options, name) < 1:
            parser.error(f"--{name.replace('_', '-')} has to be positive")
    if options.mode == "gpu" and not (options.rattle_model and options.draft and options.vocab):
        parser.error("gpu needs --rattle-model, --draft and --vocab")
    return options


def rerun_under_gpu_lock(options):
    """The lock has to cover both engines, so that no other program runs between them."""
    if options.mode != "gpu" or options.no_gpu_lock or os.environ.get(INSIDE_LOCK):
        return
    if not options.fleet or not Path(options.fleet).is_file():
        fail("a GPU run needs --fleet with the path of fleet.py, or --no-gpu-lock if nothing else uses the GPU")
    command = [sys.executable, options.fleet, "gpu-lock", "exec", "--owner", "llama-rattle-bench"]
    command += ["--wait", str(options.lock_wait), "--", sys.executable, *sys.argv]
    code = subprocess.run(command, env={**os.environ, INSIDE_LOCK: "1"}).returncode
    if code == 75:
        fail("the GPU is still busy, so nothing was timed")
    sys.exit(code)


# ---- Running the engines


class Runner:
    def __init__(self, options):
        self.options = options
        self.prefix = shlex.split(options.exec_prefix)

    def wrap(self, command):
        # Ending the prefix's process may leave the engine running on the other side, so that gets its own limit.
        limit = ["timeout", "-k", "5", str(self.options.timeout)] if self.prefix else []
        return [*self.prefix, *limit, *command]

    def output(self, command):
        try:
            done = subprocess.run(self.wrap(command), capture_output=True, timeout=self.options.timeout + 10)
        except (OSError, subprocess.TimeoutExpired) as error:
            fail(f"{public(command)[0]}: {error}")
        if done.returncode != 0:
            fail(f"{public(command)[0]} ended with {done.returncode}:\n{done.stderr.decode(errors='replace')[-2000:]}")
        return done.stdout.decode()

    def digest(self, path):
        if self.prefix:
            return self.output(["sha256sum", path]).split()[0]
        sha = hashlib.sha256()
        try:
            with open(path, "rb") as file:
                while block := file.read(1 << 24):
                    sha.update(block)
        except OSError as error:
            fail(f"can't read the weights: {error}")
        return sha.hexdigest()


def public(command):
    """A command without where its files are, for a receipt that gets published."""
    return [word.replace("\\", "/").rsplit("/", 1)[-1] for word in command]


def stock_program(options, name):
    return f"{options.stock_dir.rstrip('/')}/{name}"


def stock_words(options):
    layers = "99" if options.mode == "gpu" else "0"
    return ["-m", options.stock_model, "-t", str(options.threads), "-ngl", layers, *shlex.split(options.stock_args)]


def rattle_words(options, command):
    words = [options.rattle, command, "--model", options.rattle_model or options.stock_model]
    words += ["--ctx", str(options.ctx)]
    if options.mode == "cpu":
        return [*words, "--threads", str(options.threads)]
    words += ["--draft", options.draft, "--vocab", options.vocab]
    return [*words, "--ptx", options.ptx] if options.ptx else words


# ---- Medians


def sizes(options, repetitions):
    return ["-p", str(options.prompt_tokens), "-n", str(options.generated_tokens), "-r", str(repetitions)]


def bench_stock(runner, options, found):
    command = [stock_program(options, "llama-bench"), *stock_words(options), *sizes(options, options.repetitions)]
    entries = json.loads(runner.output([*command, "-o", "json"]))
    prefill = [it for it in entries if it["n_prompt"] and not it["n_gen"]]
    decode = [it for it in entries if it["n_gen"] and not it["n_prompt"]]
    if len(prefill) != 1 or len(decode) != 1:
        fail("llama-bench didn't give one prompt test and one generation test")
    found["command"] = public(command)
    found["version"] = f"{decode[0].get('build_commit', '?')} ({decode[0].get('build_number', '?')})"
    found["speculative"] = False
    found["machine"] = {"cpu": decode[0].get("cpu_info", ""), "gpu": decode[0].get("gpu_info", "")}
    found["samples"]["prefill"] += prefill[0]["samples_ts"]
    found["samples"]["decode"] += decode[0]["samples_ts"]


def bench_rattle(runner, options, found):
    command = [*rattle_words(options, "bench"), *sizes(options, options.repetitions)]
    receipt = json.loads(runner.output(command))
    if receipt.get("schema") != "llama-rattle-receipt/1" or len(receipt["samples"]) != options.repetitions:
        fail("llama-rattle bench gave a receipt that this script doesn't know")
    found["command"] = public(command)
    found["version"] = receipt["version"]
    found["speculative"] = receipt["speculative"]
    found["samples"]["prefill"] += [it["prefill_tokens_per_second"] for it in receipt["samples"]]
    found["samples"]["decode"] += [it["decode_tokens_per_second"] for it in receipt["samples"]]


def bench_both(runner, options):
    found = {name: {"id": name, "samples": {"prefill": [], "decode": []}} for name in (STOCK, RATTLE)}
    engines = [(STOCK, bench_stock), (RATTLE, bench_rattle)]
    for index in range(options.rounds):
        for name, bench in engines if index % 2 == 0 else reversed(engines):
            print(f"round {index + 1} of {options.rounds}: {name}", file=sys.stderr)
            bench(runner, options, found[name])
    for it in found.values():
        it["median"] = {kind: statistics.median(samples) for kind, samples in it["samples"].items()}
    return found


# ---- Traces


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@contextlib.contextmanager
def server(runner, command, port):
    process = subprocess.Popen(runner.wrap(command), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + runner.options.timeout
        while not is_healthy(port):
            if process.poll() is not None:
                fail(f"{public(command)[0]} ended with {process.returncode} before it served anything")
            if time.monotonic() > deadline:
                fail(f"{public(command)[0]} never became ready")
            time.sleep(0.2)
        yield
    finally:
        process.terminate()
        try:
            process.wait(20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def is_healthy(port):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request("GET", "/health")
        return connection.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def stream(port, path, body, timeout):
    """Yields the time since the request was sent, and each event."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    connection.connect()
    connection.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    data = json.dumps(body).encode()
    start = time.perf_counter_ns()
    connection.request("POST", path, data, {"Content-Type": "application/json"})
    response = connection.getresponse()
    if response.status != 200:
        fail(f"{path} answered {response.status}: {response.read(500).decode(errors='replace')}")
    while line := response.readline():
        at = time.perf_counter_ns() - start
        if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
            yield at, json.loads(line[6:])
    connection.close()


def trace_stock(port, prompt, limit, timeout):
    body = {"prompt": prompt, "n_predict": limit, "temperature": 0, "top_k": 1, "stream": True}
    body |= {"cache_prompt": False, "return_tokens": True}
    tokens, prompt_tokens = [], None
    for at, event in stream(port, "/completion", body, timeout):
        if "error" in event:
            fail(f"llama-server: {event['error']}")
        if event.get("stop"):
            prompt_tokens = event.get("tokens_evaluated")
            continue
        add_tokens(tokens, at, event.get("tokens") or [], event.get("content", ""))
    return tokens, prompt_tokens


def trace_rattle(port, prompt, limit, timeout):
    body = {"prompt": prompt, "max_tokens": limit, "temperature": 0, "stream": True}
    body["stream_options"] = {"include_usage": True}
    tokens, prompt_tokens = [], None
    for at, event in stream(port, "/v1/completions", body, timeout):
        if "error" in event:
            fail(f"llama-rattle: {event['error']}")
        if "usage" in event:
            prompt_tokens = event["usage"]["prompt_tokens"]
        for choice in event["choices"]:
            add_tokens(tokens, at, event.get("tokens", []), choice["text"])
    return tokens, prompt_tokens


def add_tokens(tokens, at, ids, piece):
    if not ids:
        # Text without a token is the rest of a character that was held back.
        if tokens:
            tokens[-1]["text"] += piece
        return
    for index, token in enumerate(ids):
        tokens.append({"i": len(tokens), "t_ns": at, "id": token, "text": piece if index == 0 else ""})


def total_time(run):
    return run[0][-1]["t_ns"]


def take_trace(runner, options, name, prompt):
    port = free_port()
    if name == STOCK:
        command = [stock_program(options, "llama-server"), *stock_words(options), "-c", str(options.ctx), "-np", "1"]
        command += ["--host", "127.0.0.1", "--port", str(port)]
        take = trace_stock
    else:
        command = [*rattle_words(options, "serve"), "--listen", f"127.0.0.1:{port}"]
        take = trace_rattle
    print(f"trace: {name}", file=sys.stderr)
    with server(runner, command, port):
        take(port, prompt, 8, options.timeout)
        runs = [take(port, prompt, options.trace_tokens, options.timeout) for _ in range(options.trace_runs)]
    if any(len(tokens) < 2 for tokens, _ in runs):
        fail(f"{name} generated fewer than two tokens, so there is nothing to show")
    return sorted(runs, key=total_time)[(len(runs) - 1) // 2]


def trace_statistics(tokens):
    times = [it["t_ns"] for it in tokens]
    # Tokens that came with the first one took no measured time, so they don't count for the speed.
    decoded = len(times) - times.count(times[0])
    return {
        "tokens": len(tokens),
        "first_token_ns": times[0],
        "last_token_ns": times[-1],
        "decode_tokens_per_second": decoded * 1e9 / max(times[-1] - times[0], 1),
        "arrivals": len(set(times)),
    }


def write_trace(path, header, tokens, end):
    lines = [header, *tokens, {"end": end}]
    path.write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in lines), encoding="utf-8", newline="\n")


# ---- The receipt


def describe_weights(runner, options):
    paths = {STOCK: options.stock_model, RATTLE: options.rattle_model or options.stock_model}
    if options.draft:
        paths["draft"] = options.draft
    print("hashing the weights", file=sys.stderr)
    digests = {path: runner.digest(path) for path in set(paths.values())}
    files = {name: {"file": public([path])[0], "sha256": digests[path]} for name, path in paths.items()}
    return {"identical": files[STOCK]["sha256"] == files[RATTLE]["sha256"], "files": files}


def common_prefix(left, right):
    size = 0
    for a, b in zip(left, right):
        if a["id"] != b["id"]:
            break
        size += 1
    return size


def main():
    options = parse_arguments()
    rerun_under_gpu_lock(options)
    prompt = options.prompt_file.read_text(encoding="utf-8")
    runner = Runner(options)
    weights = describe_weights(runner, options)

    found = bench_both(runner, options)
    traces = {name: take_trace(runner, options, name, prompt) for name in (STOCK, RATTLE)}
    machine = found[STOCK].pop("machine")
    machine["os"] = platform.system()

    options.out.mkdir(parents=True, exist_ok=True)
    for name, (tokens, prompt_tokens) in traces.items():
        path = options.out / f"trace_{options.mode}_{name.replace('.', '_')}.jsonl"
        end = trace_statistics(tokens)
        header = {
            "schema": TRACE_SCHEMA,
            "engine": name,
            "version": found[name]["version"],
            "backend": options.mode,
            "clock": "client",
            "machine": machine,
            "model": weights["files"][name]["file"],
            "weights_identical": weights["identical"],
            "speculative": found[name]["speculative"],
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "prompt_tokens": prompt_tokens,
            "runs": options.trace_runs,
        }
        write_trace(path, header, tokens, end)
        found[name]["trace"] = {"file": path.name, **end}

    receipt = {
        "schema": MATCHED_SCHEMA,
        "backend": options.mode,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": machine,
        "config": {
            "prompt_tokens": options.prompt_tokens,
            "generated_tokens": options.generated_tokens,
            "samples": options.rounds * options.repetitions,
            "threads": options.threads,
            "gpu_lock": bool(os.environ.get(INSIDE_LOCK)),
        },
        "weights": weights,
        "engines": [found[STOCK], found[RATTLE]],
        "answers": {
            "prompt_tokens": {name: it[1] for name, it in traces.items()},
            "tokens": {name: len(it[0]) for name, it in traces.items()},
            "same_first_tokens": common_prefix(traces[STOCK][0], traces[RATTLE][0]),
        },
    }
    path = options.out / f"bench_{options.mode}.json"
    path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    for name in (STOCK, RATTLE):
        median = found[name]["median"]
        print(f"{name:>13}: prefill {median['prefill']:.2f} tok/s, decode {median['decode']:.2f} tok/s")
    print(f"same first tokens: {receipt['answers']['same_first_tokens']}")
    if len(set(receipt["answers"]["prompt_tokens"].values())) != 1:
        print("warning: the engines counted different prompt tokens, so check the tokenizer", file=sys.stderr)
    print(path)


if __name__ == "__main__":
    main()
