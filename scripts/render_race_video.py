#!/usr/bin/env python3
"""Plays two recorded traces side by side: llama.cpp on the left, llama.rattle on the right.

    python scripts/render_race_video.py --traces receipts --mode cpu --out assets

It needs the trace_MODE_llama_cpp.jsonl and trace_MODE_llama_rattle.jsonl of bench_matched.py, Pillow, matplotlib
(only to find fonts) and ffmpeg, and writes race_MODE_1920x1080.mp4, race_MODE_1080x1080.mp4 and race_MODE.gif.

Time runs at its true speed from the moment each request was sent. A token appears on the first frame at or after its
own timestamp, and every number comes from those timestamps. The counter is the average since the first arrival, so it
stops at the decode speed of the trace.
A trace with `"synthetic": true` is for testing this script: its video says so, and can't go into assets/.
"""

import argparse
import bisect
import json
import math
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

SCHEMA = "llama-rattle-trace/1"
STOCK, RATTLE = "llama.cpp", "llama.rattle"
SURFACE, INK, QUIET, TRACK = "#191919", "#efefef", "#9c9c9c", "#2e2e2e"
COLORS = {STOCK: "#338ced", RATTLE: "#e76624"}
SANS = ["Inter", "Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"]
MONO = ["JetBrains Mono", "Cascadia Mono", "Consolas", "Menlo", "DejaVu Sans Mono"]
GIF_FPS = 20
GIF_WIDTH = 1440
# An average over less time than this says nothing yet.
WARMUP_SECONDS = 0.25
FRESH_SECONDS = 0.35
SHAKE_SECONDS = 0.6


def fail(message):
    sys.exit(f"render_race_video: {message}")


# ---- Traces


class Trace:
    def __init__(self, path, engine):
        if not path.is_file():
            fail(f"there is no trace at {path}: [PENDING LIVE RUN]")
        lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        if len(lines) < 4 or lines[0].get("schema") != SCHEMA or "end" not in lines[-1]:
            fail(f"{path} isn't a complete trace")
        self.header, self.tokens = lines[0], lines[1:-1]
        self.engine = engine
        times = [it["t_ns"] for it in self.tokens]
        if self.header["engine"] != engine:
            fail(f"{path} is a trace of {self.header['engine']}, not {engine}")
        if [it["i"] for it in self.tokens] != list(range(len(times))) or times != sorted(times) or times[0] < 0:
            fail(f"{path} has tokens out of order")
        if lines[-1]["end"]["tokens"] != len(times):
            fail(f"{path} lost some of its tokens")

    def cut(self, count):
        self.tokens = self.tokens[:count]
        self.times = [it["t_ns"] / 1e9 for it in self.tokens]
        if self.times[-1] <= self.times[0]:
            fail(f"all tokens of {self.engine} arrive at once, so they have no speed")

    def arrived(self, now):
        return bisect.bisect_right(self.times, now)

    def speed(self, now):
        """Tokens after the first arrival, over the time since then, or None while there is too little to average."""
        if now < min(self.times[0] + WARMUP_SECONDS, self.times[-1]):
            return None
        now = min(now, self.times[-1])
        return (self.arrived(now) - self.arrived(self.times[0])) / (now - self.times[0])


def check_pair(stock, rattle):
    for key in ["backend", "clock", "machine", "prompt_sha256"]:
        if stock.header[key] != rattle.header[key]:
            fail(f"the traces differ in {key}, so they can't race")


# ---- Drawing


def font_file(families, weight="normal"):
    for family in families:
        try:
            return font_manager.findfont(font_manager.FontProperties(family=family, weight=weight), fallback_to_default=False)
        except ValueError:
            continue
    fail(f"none of these fonts is installed: {', '.join(families)}")


def blend(start, end, amount):
    pairs = zip(bytes.fromhex(start[1:]), bytes.fromhex(end[1:]))
    return tuple(round(a + (b - a) * amount) for a, b in pairs)


def lay_out(tokens, columns):
    """Wraps the whole answer once: for each line its characters, as (column, character, token)."""
    letters = [
        (letter if letter == "\n" or letter.isprintable() else " " if letter == "\t" else "", index)
        for index, token in enumerate(tokens)
        for letter in token["text"]
    ]
    letters = [it for it in letters if it[0]]
    lines, line, start = [], [], 0
    while start < len(letters):
        if letters[start][0] == "\n":
            lines.append(line)
            line, start = [], start + 1
            continue
        end = start + 1
        if letters[start][0] != " ":
            while end < len(letters) and letters[end][0] not in " \n":
                end += 1
        word = letters[start:end]
        if len(line) + len(word) > columns and line:
            lines.append(line)
            line = []
            if word[0][0] == " ":
                start = end
                continue
        for letter in word:
            if len(line) == columns:
                lines.append(line)
                line = []
            line.append(letter)
        start = end
    return [*lines, line]


class Scene:
    def __init__(self, width, height, traces, notes):
        self.width, self.height, self.traces, self.notes = width, height, traces, notes
        self.is_wide = width > height
        self.margin = 72 if self.is_wide else 44
        gutter = 72 if self.is_wide else 36
        self.column = (width - 2 * self.margin - gutter) // 2
        self.lefts = [self.margin, self.margin + self.column + gutter]
        sizes = {"title": 30, "name": 40, "speed": 168, "unit": 38, "text": 25, "note": 20} if self.is_wide else {"title": 25, "name": 34, "speed": 112, "unit": 27, "text": 20, "note": 17}
        regular, bold, mono = font_file(SANS), font_file(SANS, "bold"), font_file(MONO)
        self.fonts = {name: ImageFont.truetype({"name": bold, "speed": bold, "text": mono}.get(name, regular), size) for name, size in sizes.items()}
        self.sizes = sizes
        self.letter = self.fonts["text"].getlength("0")
        self.text_top, self.text_bottom = (430, 800) if self.is_wide else (372, 800)
        self.leading = round(sizes["text"] * 1.45)
        self.rows = (self.text_bottom - self.text_top) // self.leading
        self.lines = [lay_out(it.tokens, int(self.column / self.letter)) for it in traces]
        # The first token of each line, to find the last line that has started.
        self.starts = []
        for lines in self.lines:
            starts, last = [], 0
            for line in lines:
                last = line[0][1] if line else last
                starts.append(last)
            self.starts.append(starts)
        self.base = self.draw_base()

    def text(self, draw, x, y, value, font, color=INK, anchor="ls"):
        draw.text((x, y), value, font=self.fonts[font], fill=color, anchor=anchor)

    def number(self, draw, x, y, value, font, color=INK):
        """Digits of one width, so that a running number doesn't shake. Returns its right end."""
        digit = max(self.fonts[font].getlength(it) for it in "0123456789")
        for letter in value:
            width = digit if letter.isdigit() else self.fonts[font].getlength(letter)
            draw.text((x + width / 2, y), letter, font=self.fonts[font], fill=color, anchor="ms")
            x += width
        return x

    def draw_base(self):
        image = Image.new("RGB", (self.width, self.height), SURFACE)
        draw = ImageDraw.Draw(image)
        count = len(self.traces[0].tokens)
        self.text(draw, self.margin, 70 if self.is_wide else 62, f"Same prompt, same machine, {count} tokens each. Real time.", "title", QUIET)
        for left, trace in zip(self.lefts, self.traces):
            size = self.sizes["name"]
            y = 146 if self.is_wide else 126
            draw.rounded_rectangle((left, y - size * 0.68, left + size * 0.68, y), 4, fill=COLORS[trace.engine])
            self.text(draw, left + size * 0.95, y, trace.engine, "name")
        # Wrapped and never cut, because a caveat that is missing makes the race unfair.
        lines = []
        for note in self.notes:
            lines.append("")
            for word in note.split():
                longer = f"{lines[-1]} {word}".strip()
                if self.fonts["note"].getlength(longer) > self.width - 2 * self.margin:
                    lines.append(word)
                else:
                    lines[-1] = longer
        y = self.height - 26 - (len(lines) - 1) * self.sizes["note"] * 1.4
        for line in lines:
            self.text(draw, self.margin, y, line, "note", QUIET)
            y += self.sizes["note"] * 1.4
        return image

    def frame(self, now):
        image = self.base.copy()
        draw = ImageDraw.Draw(image)
        for index, trace in enumerate(self.traces):
            self.draw_numbers(draw, self.lefts[index], trace, now)
            self.draw_answer(draw, self.lefts[index], index, trace, now)
            self.draw_rattle(draw, index, trace, now)
        return image

    def draw_numbers(self, draw, left, trace, now):
        count, total = trace.arrived(now), len(trace.tokens)
        speed = trace.speed(now)
        baseline = 306 if self.is_wide else 244
        value = "0.0" if speed is None else f"{speed:,.0f}" if speed >= 100 else f"{speed:.1f}"
        end = self.number(draw, left - 6, baseline, value, "speed", TRACK if speed is None else INK)
        self.text(draw, end + 14, baseline, "tok/s", "unit", QUIET)
        baseline += 66 if self.is_wide else 54
        end = self.number(draw, left, baseline, f"{min(now, trace.times[-1]):.2f}", "unit")
        state = "reading the prompt" if count == 0 else "finished" if count == total else f"{count} of {total} tokens"
        self.text(draw, end + 8, baseline, f"s   {state}", "unit", QUIET)

    def draw_answer(self, draw, left, index, trace, now):
        count = trace.arrived(now)
        shown = bisect.bisect_left(self.starts[index], count)
        first = max(0, shown - self.rows)
        for row, line in enumerate(self.lines[index][first:shown]):
            y = self.text_top + row * self.leading
            column = 0
            while column < len(line) and line[column][1] < count:
                # Letters of one age are one draw call.
                age = min((now - trace.times[line[column][1]]) / FRESH_SECONDS, 1)
                end = column
                while end < len(line) and line[end][1] < count and min((now - trace.times[line[end][1]]) / FRESH_SECONDS, 1) == age:
                    end += 1
                color = blend(COLORS[trace.engine], INK, age)
                self.text(draw, left + column * self.letter, y, "".join(it[0] for it in line[column:end]), "text", color, "la")
                column = end

    def draw_rattle(self, draw, index, trace, now):
        """One segment for each token. A finished rattle shakes."""
        count, total = trace.arrived(now), len(trace.tokens)
        height = 44 if self.is_wide else 40
        top = (846 if self.is_wide else 838) + index * (height + 16)
        since = now - trace.times[-1]
        if 0 <= since < SHAKE_SECONDS:
            top += 7 * math.sin(since * 2 * math.pi * 11) * (1 - since / SHAKE_SECONDS)
        room = self.width - 2 * self.margin
        gap = 2 if room / total >= 5 else 1 if room / total >= 3 else 0
        for segment in range(total):
            x0, x1 = self.margin + segment * room / total, self.margin + (segment + 1) * room / total - gap
            color = TRACK
            if segment < count:
                age = min((now - trace.times[segment]) / FRESH_SECONDS, 1)
                color = blend("#ffffff", COLORS[trace.engine], age)
            draw.rectangle((round(x0), round(top), max(round(x1) - 1, round(x0)), round(top) + height), fill=color)


def stamp(image, font):
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).text((image.width / 2, image.height / 2), "SYNTHETIC TEST DATA", font=font, fill=(224, 17, 95, 150), anchor="mm")
    image.paste(layer, (0, 0), layer)


# ---- Video


def ffmpeg(*arguments):
    return ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *map(str, arguments)]


def run(command):
    if subprocess.run(command).returncode != 0:
        fail("ffmpeg failed")


def render(scene, path, fps, seconds, is_synthetic):
    size = f"{scene.width}x{scene.height}"
    source = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size, "-r", fps, "-i", "-"]
    # Lossless, because the MP4 and the GIF are both made from it.
    command = ffmpeg(*source, "-c:v", "libx264rgb", "-qp", 0, "-preset", "ultrafast", path)
    font = ImageFont.truetype(font_file(SANS, "bold"), scene.width // 13)
    frames = math.ceil(seconds * fps)
    # Nothing moves in the last part of the hold, so its frame is drawn once.
    still_after = max(it.times[-1] for it in scene.traces) + SHAKE_SECONDS + 1 / fps
    still = None
    # Leaving the block closes the pipe and waits, so that ffmpeg never outlives an error here.
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for index in range(frames):
            now = index / fps
            data = still
            if data is None:
                image = scene.frame(now)
                if is_synthetic:
                    stamp(image, font)
                data = image.tobytes()
                still = data if now > still_after else None
            try:
                encoder.stdin.write(data)
            except OSError:
                break
    if encoder.returncode != 0:
        fail("ffmpeg failed")


def to_mp4(source, path):
    color = ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
    run(ffmpeg("-i", source, *color, "-c:v", "libx264", "-crf", 16, "-preset", "slow", "-movflags", "+faststart", path))
    print(path)


def to_gif(source, path, folder):
    scale = f"fps={GIF_FPS},scale={GIF_WIDTH}:-1:flags=lanczos"
    palette = folder / "palette.png"
    run(ffmpeg("-i", source, "-vf", f"{scale},palettegen=stats_mode=full", "-update", 1, palette))
    run(ffmpeg("-i", source, "-i", palette, "-lavfi", f"{scale}[x];[x][1:v]paletteuse=dither=none:diff_mode=rectangle", path))
    print(path)


def make_videos(width, height, traces, notes, options, seconds, is_synthetic, folder):
    source = folder / f"{width}.mkv"
    render(Scene(width, height, traces, notes), source, options.fps, seconds, is_synthetic)
    to_mp4(source, options.out / f"race_{options.mode}_{width}x{height}.mp4")
    if width > height:
        to_gif(source, options.out / f"race_{options.mode}.gif", folder)


def disclosures(traces, mode):
    stock, rattle = traces
    machine = stock.header["machine"]
    device = " ".join((machine["gpu"] if mode == "gpu" else machine["cpu"]).split())
    if stock.header["weights_identical"]:
        weights = f"Same weights: {stock.header['model']}."
    else:
        weights = f"Different weights formats: {stock.header['model']} and {rattle.header['model']}."
    drafted = [it.engine for it in traces if it.header["speculative"]]
    if len(drafted) == 1:
        weights += f" Only {drafted[0]} uses a draft model."
    runs = stock.header["runs"]
    kept = f" Each trace is the median of {runs} runs." if runs == rattle.header["runs"] and runs > 1 else ""
    return [f"{device}. {weights}", f"Each engine ran alone, and the recordings are played together.{kept} Greedy."]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--traces", type=Path, default=Path("receipts"))
    parser.add_argument("--mode", choices=["cpu", "gpu"], required=True)
    parser.add_argument("--out", type=Path, default=Path("assets"))
    parser.add_argument("--tokens", type=int, help="races only the first tokens of both traces")
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--hold", type=float, default=2.5, help="seconds after the last token")
    options = parser.parse_args()
    if options.fps < 1 or not 0 <= options.hold <= 60 or (options.tokens is not None and options.tokens < 2):
        fail("--fps, --hold or --tokens is out of range")

    traces = [Trace(options.traces / f"trace_{options.mode}_{it.replace('.', '_')}.jsonl", it) for it in (STOCK, RATTLE)]
    check_pair(*traces)
    if traces[0].header["backend"] != options.mode:
        fail(f"these are traces of the {traces[0].header['backend']}")
    is_synthetic = any(it.header.get("synthetic") for it in traces)
    if is_synthetic and options.out.resolve().name == "assets":
        fail("synthetic traces can't be drawn into assets/")
    # Both run the same distance, even when one engine stopped sooner.
    count = min(len(it.tokens) for it in traces)
    for trace in traces:
        trace.cut(min(count, options.tokens or count))

    seconds = max(it.times[-1] for it in traces) + options.hold
    notes = disclosures(traces, options.mode)
    options.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder, ProcessPoolExecutor(2) as pool:
        shared = (traces, notes, options, seconds, is_synthetic, Path(folder))
        for job in [pool.submit(make_videos, *size, *shared) for size in [(1920, 1080), (1080, 1080)]]:
            job.result()


if __name__ == "__main__":
    main()
