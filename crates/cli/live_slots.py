#!/usr/bin/env python3
"""Checks `serve -np 4` on a real model over TCP: three clients stream at once, and each gets what it gets alone.

    python3 crates/cli/live_slots.py bazel-bin/llama_rattle_cpu MODEL.gguf [-n TOKENS] [-t THREADS]

It starts the server on a free port and stops only that one. It exits with 1 if a check fails.
"""

import argparse
import json
import socket
import subprocess
import sys
import threading
import time

PROMPTS = [
    ("/v1/chat/completions", "Name the planets of the solar system, with a sentence about each."),
    ("/v1/chat/completions", "Write a short story about a lighthouse keeper."),
    ("/v1/completions", "The history of the printing press began"),
]


def request(port, method, path, body=None):
    """Sends a request. Gives the status, the type, and each piece of the body with the time it came."""
    data = b"" if body is None else json.dumps(body).encode()
    head = f"{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(data)}\r\n\r\n"
    with socket.create_connection(("127.0.0.1", port), timeout=120) as stream:
        stream.sendall(head.encode() + data)
        lines, times = [], []
        with stream.makefile("rb") as reader:
            status = int(reader.readline().split()[1])
            kind = ""
            while (line := reader.readline().strip()):
                name, _, value = line.decode().partition(":")
                if name.lower() == "content-type":
                    kind = value.strip()
            for line in reader:
                if line.strip():
                    times.append(time.monotonic())
                    lines.append(line.decode().rstrip("\n"))
    return status, kind, lines, times


def complete(port, which, tokens):
    path, prompt = PROMPTS[which]
    body = {"stream": True, "max_tokens": tokens, "temperature": 0}
    if path.endswith("chat/completions"):
        body["messages"] = [{"role": "user", "content": prompt}]
    else:
        body["prompt"] = prompt
    sent = time.monotonic()
    status, kind, lines, times = request(port, "POST", path, body)
    assert status == 200 and kind.startswith("text/event-stream"), (status, kind, lines[:1])
    assert all(line.startswith("data: ") for line in lines) and lines[-1] == "data: [DONE]"
    ids, stamps = [], []
    for line, at in zip(lines[:-1], times):
        event = json.loads(line[6:])
        assert "error" not in event, event
        if "tokens" in event:
            ids += event["tokens"]
            stamps.append(at)
    return {"ids": ids, "times": stamps, "sent": sent}


def active(port):
    status, _, lines, _ = request(port, "GET", "/slots")
    slots = json.loads("".join(lines))
    assert status == 200 and len(slots) == 4, slots
    return sum(slot["is_processing"] for slot in slots)


def main():
    options = argparse.ArgumentParser()
    options.add_argument("program")
    options.add_argument("model")
    options.add_argument("-n", type=int, default=48)
    options.add_argument("-t", type=int, default=8)
    options.add_argument("extra", nargs="*", help="after `--`, more options for the server")
    given = options.parse_args()

    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    command = [given.program, "serve", "-m", given.model, "-np", "4", "--port", str(port), "-t", str(given.t)]
    server = subprocess.Popen(command + given.extra)
    try:
        for _ in range(600):
            assert server.poll() is None, "the server stopped"
            try:
                if request(port, "GET", "/health")[0] == 200:
                    break
            except OSError:
                time.sleep(0.1)
        assert active(port) == 0

        alone = [complete(port, which, given.n) for which in range(3)]
        results, seen, failures = [None] * 3, set(), []

        def client(which):
            try:
                results[which] = complete(port, which, given.n)
            except Exception as error:
                failures.append(f"client {which + 1}: {error!r}")

        clients = [threading.Thread(target=client, args=(which,)) for which in range(3)]
        for thread in clients:
            thread.start()
        while any(thread.is_alive() for thread in clients):
            seen.add(active(port))
            time.sleep(0.02)
        assert not failures, failures

        start = min(result["sent"] for result in results)
        for which, result in enumerate(results):
            marks = [f"{(at - start) * 1000:.1f}" for at in result["times"]]
            alone_time = alone[which]["times"][-1] - alone[which]["times"][0]
            rate = (len(marks) - 1) / alone_time if alone_time else 0
            print(f"client {which + 1}: HTTP 200, {len(marks)} tokens, first at {marks[0]} ms, last at {marks[-1]} ms"
                  f" (alone: {rate:.1f} tokens/s)")
        order = sorted((at, which + 1) for which, result in enumerate(results) for at in result["times"])
        print("the first 24 tokens (ms:client):", " ".join(f"{(at - start) * 1000:.0f}:{who}" for at, who in order[:24]))
        whole = order[-1][0] - order[0][0]
        print(f"together: {(len(order) - 1) / whole:.1f} tokens/s; active slots seen in /slots: {sorted(seen)}")

        ends = [result["times"][-1] for result in results]
        assert all(result["times"][0] < min(ends) for result in results), "a client waited for another to finish"
        # While all three stream, nobody gets more than two tokens in a row.
        both = [who for at, who in order if max(r["times"][0] for r in results) <= at <= min(ends)]
        runs = [1]
        for before, who in zip(both, both[1:]):
            runs.append(runs[-1] + 1 if who == before else 1)
        print(f"most tokens in a row for one client while all stream: {max(runs)}")
        assert max(runs) <= 2, "the slots didn't take turns"
        for which in range(3):
            assert results[which]["ids"] == alone[which]["ids"], f"client {which + 1} got other tokens than alone"
        assert 3 in seen and max(seen) == 3 and active(port) == 0, f"wrong counts in /slots: {seen}"

        # A client that leaves gives its slot back.
        with socket.create_connection(("127.0.0.1", port), timeout=30) as gone:
            body = b'{"prompt":"One, two, three","stream":true,"max_tokens":2000}'
            gone.sendall(b"POST /v1/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
            gone.recv(4096)
            assert active(port) == 1
        for _ in range(100):
            if active(port) == 0:
                break
            time.sleep(0.05)
        assert active(port) == 0, "a client left, and its slot stayed taken"
        print("passed: each client also got the same tokens as alone, and all slots are idle again")
    finally:
        server.terminate()
        server.wait()


if __name__ == "__main__":
    try:
        main()
    except AssertionError as error:
        sys.exit(f"failed: {error}")
