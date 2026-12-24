#!/usr/bin/env python3
"""Live multi-turn tool loop against llama.rattle's Anthropic and OpenAI APIs.

    python3 scripts/test_agent_loop.py [--bin bazel-bin/llama_rattle_cpu_v4] \\
        [--model /root/track8b/models/Qwen3-1.7B-Q4_K_M.gguf]

Starts `serve` on the CPU, asks for a lookup, runs the mock tool, feeds the result back, and
checks that the model answers with the looked-up value. Both `/v1/messages` and
`/v1/chat/completions` are streamed.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BIN = ROOT / "bazel-bin" / "llama_rattle_cpu_v4"
DEFAULT_MODEL = Path("/root/track8b/models/Qwen3-1.7B-Q4_K_M.gguf")
FALLBACK_MODEL = Path("/root/llama-rattle-spike/models/Qwen3-0.6B-Q8_0.gguf")
SECRET = "bravo-42"
TOOL = {
    "name": "lookup",
    "description": "Looks up the stored value for a key. Always call this instead of guessing.",
    "parameters": {
        "type": "object",
        "properties": {"key": {"type": "string", "description": "The key to look up"}},
        "required": ["key"],
    },
}
SYSTEM = (
    "You are a tool-using assistant. You cannot know stored values yourself. "
    "Call lookup with the requested key. After the tool result arrives, reply with exactly "
    "VALUE=<the value> and nothing else."
)
USER = 'Call lookup with key "alpha" and then report VALUE=<the returned value>.'


def lookup(arguments: dict) -> str:
    key = str(arguments.get("key", ""))
    if key == "alpha":
        return SECRET
    return f"unknown key {key}"


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_health(base: str, proc: subprocess.Popen, timeout: float = 180.0) -> None:
    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited {proc.returncode} before it was ready")
        try:
            with urllib.request.urlopen(base + "/health", timeout=2) as reply:
                if reply.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            last = str(error)
        time.sleep(0.2)
    raise RuntimeError(f"server did not become healthy: {last}")


def post(base: str, path: str, body: dict, timeout: float = 180.0) -> tuple[int, str, str]:
    data = json.dumps(body).encode()
    request = urllib.request.Request(
        base + path,
        data=data,
        headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return reply.status, reply.headers.get("Content-Type", ""), reply.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.headers.get("Content-Type", ""), error.read().decode()


def parse_sse_anthropic(raw: str) -> list[tuple[str, dict]]:
    events = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        name = ""
        data = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                data = line[6:]
        if name and data:
            events.append((name, json.loads(data)))
    return events


def anthropic_turn(events: list[tuple[str, dict]]) -> tuple[str, list[dict], str]:
    kinds = [name for name, _ in events]
    if not kinds or kinds[0] != "message_start" or kinds[-1] != "message_stop":
        raise AssertionError(f"Anthropic stream is out of order: {kinds}")
    if "message_delta" not in kinds:
        raise AssertionError(f"Anthropic stream has no message_delta: {kinds}")
    text = []
    calls = []
    current = None
    stop = ""
    for name, payload in events:
        if name == "content_block_start":
            current = dict(payload["content_block"])
            current["_json"] = ""
            current["_text"] = current.get("text") or ""
        elif name == "content_block_delta":
            delta = payload["delta"]
            if current is None:
                raise AssertionError("delta before a content block")
            if delta.get("type") == "text_delta":
                current["_text"] += delta.get("text") or ""
            elif delta.get("type") == "input_json_delta":
                current["_json"] += delta.get("partial_json") or ""
        elif name == "content_block_stop":
            if current is None:
                raise AssertionError("stop before a content block")
            if current.get("type") == "tool_use":
                raw = current["_json"] or json.dumps(current.get("input") or {})
                arguments = json.loads(raw)
                if not isinstance(arguments, dict):
                    raise AssertionError(f"tool arguments are not an object: {raw}")
                calls.append({"id": current["id"], "name": current["name"], "input": arguments})
            elif current.get("type") == "text":
                text.append(current["_text"])
            current = None
        elif name == "message_delta":
            stop = (payload.get("delta") or {}).get("stop_reason") or ""
            usage = payload.get("usage") or {}
            if "output_tokens" not in usage:
                raise AssertionError(f"message_delta has no output_tokens: {payload}")
    return "".join(text), calls, stop


def parse_sse_openai(raw: str) -> list[dict]:
    events = []
    for block in raw.strip().split("\n\n"):
        line = block.strip()
        if not line.startswith("data: "):
            continue
        data = line[6:]
        if data == "[DONE]":
            continue
        events.append(json.loads(data))
    return events


def openai_turn(events: list[dict]) -> tuple[str, list[dict], str]:
    text = []
    calls: dict[int, dict] = {}
    finish = ""
    for event in events:
        choices = event.get("choices") or []
        if not choices:
            continue
        choice = choices[0]
        if choice.get("finish_reason"):
            finish = choice["finish_reason"]
        delta = choice.get("delta") or {}
        if delta.get("content"):
            text.append(delta["content"])
        for call in delta.get("tool_calls") or []:
            index = int(call.get("index", 0))
            slot = calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
            if call.get("id"):
                slot["id"] = call["id"]
            function = call.get("function") or {}
            if function.get("name"):
                slot["name"] = function["name"]
            if function.get("arguments"):
                slot["arguments"] += function["arguments"]
            if call.get("type") not in (None, "function"):
                raise AssertionError(f"tool call type is {call.get('type')}")
    assembled = []
    for index in sorted(calls):
        slot = calls[index]
        arguments = json.loads(slot["arguments"] or "{}")
        if not isinstance(arguments, dict):
            raise AssertionError(f"tool arguments are not an object: {slot['arguments']}")
        assembled.append({"id": slot["id"], "name": slot["name"], "input": arguments, "index": index})
    return "".join(text), assembled, finish


def run_anthropic(base: str) -> None:
    print("=== Anthropic /v1/messages streaming agent loop ===")
    messages = [{"role": "user", "content": USER}]
    body = {
        "model": "qwen",
        "max_tokens": 512,
        "stream": True,
        "system": [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
        "tools": [{"name": TOOL["name"], "description": TOOL["description"], "input_schema": TOOL["parameters"]}],
        "tool_choice": {"type": "any"},
        "messages": messages,
    }
    status, mime, raw = post(base, "/v1/messages", body)
    print(f"turn 1 status={status} content-type={mime}")
    print(raw)
    if status != 200:
        raise AssertionError(f"Anthropic turn 1 failed: {raw}")
    text, calls, stop = anthropic_turn(parse_sse_anthropic(raw))
    if not calls:
        raise AssertionError(f"Anthropic turn 1 made no tool call: text={text!r} stop={stop}")
    if stop != "tool_use":
        raise AssertionError(f"Anthropic turn 1 stop_reason is {stop}")
    assistant = []
    results = []
    seen = ""
    for call in calls:
        print(f"tool_use {call['name']} {json.dumps(call['input'], sort_keys=True)}")
        assistant.append({"type": "tool_use", "id": call["id"], "name": call["name"], "input": call["input"]})
        value = lookup(call["input"])
        print(f"tool_result {call['id']} -> {value}")
        results.append({"type": "tool_result", "tool_use_id": call["id"], "content": value})
        seen = value
    results.append({"type": "text", "text": f"The lookup result is {seen}. Reply with exactly VALUE={seen}."})
    messages.append({"role": "assistant", "content": assistant})
    messages.append({"role": "user", "content": results})
    body["messages"] = messages
    body["tool_choice"] = {"type": "none"}
    status, mime, raw = post(base, "/v1/messages", body)
    print(f"turn 2 status={status} content-type={mime}")
    print(raw)
    if status != 200:
        raise AssertionError(f"Anthropic turn 2 failed: {raw}")
    text, calls, stop = anthropic_turn(parse_sse_anthropic(raw))
    print(f"final text={text!r} stop={stop} extra_calls={calls}")
    if SECRET not in text:
        raise AssertionError(f"Anthropic final answer did not contain {SECRET}: {text!r}")
    if stop != "end_turn":
        raise AssertionError(f"Anthropic final stop_reason is {stop}")


def run_openai(base: str) -> None:
    print("=== OpenAI /v1/chat/completions streaming agent loop ===")
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER},
    ]
    body = {
        "model": "qwen",
        "max_tokens": 512,
        "stream": True,
        "stream_options": {"include_usage": True},
        "tools": [{"type": "function", "function": TOOL}],
        "tool_choice": "required",
        "messages": messages,
    }
    status, mime, raw = post(base, "/v1/chat/completions", body)
    print(f"turn 1 status={status} content-type={mime}")
    print(raw)
    if status != 200:
        raise AssertionError(f"OpenAI turn 1 failed: {raw}")
    text, calls, finish = openai_turn(parse_sse_openai(raw))
    if not calls:
        raise AssertionError(f"OpenAI turn 1 made no tool call: text={text!r} finish={finish}")
    if finish != "tool_calls":
        raise AssertionError(f"OpenAI turn 1 finish_reason is {finish}")
    tool_calls = []
    seen = ""
    for call in calls:
        print(f"tool_calls[{call['index']}] {call['name']} {json.dumps(call['input'], sort_keys=True)}")
        tool_calls.append(
            {
                "id": call["id"],
                "type": "function",
                "function": {"name": call["name"], "arguments": json.dumps(call["input"])},
            }
        )
    messages.append({"role": "assistant", "content": None, "tool_calls": tool_calls})
    for call in calls:
        value = lookup(call["input"])
        seen = value
        print(f"tool {call['id']} -> {value}")
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": value})
    messages.append({"role": "user", "content": f"The lookup result is {seen}. Reply with exactly VALUE={seen}."})
    body["messages"] = messages
    body["tool_choice"] = "none"
    status, mime, raw = post(base, "/v1/chat/completions", body)
    print(f"turn 2 status={status} content-type={mime}")
    print(raw)
    if status != 200:
        raise AssertionError(f"OpenAI turn 2 failed: {raw}")
    text, calls, finish = openai_turn(parse_sse_openai(raw))
    print(f"final text={text!r} finish={finish} extra_calls={calls}")
    if SECRET not in text:
        raise AssertionError(f"OpenAI final answer did not contain {SECRET}: {text!r}")
    if finish != "stop":
        raise AssertionError(f"OpenAI final finish_reason is {finish}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bin", default=str(DEFAULT_BIN))
    parser.add_argument("--model", default="")
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    binary = Path(args.bin)
    model = Path(args.model) if args.model else (DEFAULT_MODEL if DEFAULT_MODEL.exists() else FALLBACK_MODEL)
    if not binary.exists():
        print(f"missing binary {binary}", file=sys.stderr)
        return 2
    if not model.exists():
        print(f"missing model {model}", file=sys.stderr)
        return 2
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    command = [
        str(binary),
        "serve",
        "-m",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-t",
        str(args.threads),
        "--temp",
        "0",
        "-c",
        "4096",
        "--no-webui",
    ]
    print("starting", " ".join(command))
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        wait_health(base, proc)
        run_anthropic(base)
        run_openai(base)
        print("agent loop smoke passed")
        return 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        if proc.stdout:
            leftover = proc.stdout.read()
            if leftover:
                print("--- server log ---")
                print(leftover)


if __name__ == "__main__":
    sys.exit(main())
