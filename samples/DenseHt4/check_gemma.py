"""Probe a running Gemma Unified DenseHost on loopback with generated images and optional local speech."""

import argparse
import base64
import concurrent.futures
import json
import struct
import urllib.error
import urllib.request
import zlib
from pathlib import Path

GLYPHS = {
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
}


def png(digits):
    """Make an RGB PNG in memory. Change one glyph while keeping the question identical."""
    width, height = 768, 384
    stride = 3 * width + 1
    pixels = bytearray((b"\x00" + b"\xff" * (stride - 1)) * height)
    for i, digit in enumerate(digits):
        for y, row in enumerate(GLYPHS[digit]):
            for x, bit in enumerate(row):
                if bit == "1":
                    for j in range(36):
                        pos = (66 + 36 * y + j) * stride + 1 + (78 + (i * 6 + x) * 36) * 3
                        pixels[pos : pos + 108] = bytes(108)

    def chunk(key, data):
        return struct.pack(">I", len(data)) + key + data + struct.pack(">I", zlib.crc32(key + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(data).decode()


def text(content):
    return {"type": "text", "text": content}


def image(url):
    return {"type": "image_url", "image_url": {"url": url}}


def audio(data):
    return {"type": "input_audio", "input_audio": {"data": base64.b64encode(data).decode(), "format": "wav"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("model")
    parser.add_argument("--speech", nargs=2, action="append", metavar=("WAVE", "COLOR"), default=[])
    args = parser.parse_args()
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"

    def ask(content, stream=True):
        body = {
            "model": args.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 24,
            "stream": stream,
            "temperature": 0,
        }
        request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with client.open(request, timeout=240) as response:
            if not stream:
                return json.load(response)["choices"][0]["message"]["content"].strip()

            result = []
            for line in response:
                if line.strip() == b"data: [DONE]":
                    return "".join(result).strip()
                if line.startswith(b"data: "):
                    for choice in json.loads(line[6:]).get("choices", []):
                        result.append(choice["delta"].get("content") or "")
            raise AssertionError("Missing end of stream")

    def read(digits, prefix=""):
        parts = [text(prefix)] if prefix else []
        parts.extend([image(png(digits)), text("What is the three-digit number? Reply with only the digits.")])
        answer = ask(parts)
        if answer != digits:
            raise AssertionError((digits, answer))

    read("417")
    # Place the image across a scheduling boundary, then reuse the sequence.
    read("427", "test record passed. " * 95 + "\n")
    read("417")
    for path, color in args.speech:
        question = text("What color word does the speaker say? Respond with just that word.")
        answer = ask([audio(Path(path).read_bytes()), question], stream=False)
        if answer.lower().rstrip(".") != color.lower():
            raise AssertionError((color, answer))

    frames = [{"timestamp_ms": i * 2000, "url": png(n)} for i, n in enumerate(["417", "427"])]
    question = text("What numbers appear in order? Answer with the two numbers separated by a comma.")
    answer = ask([{"type": "video", "frames": frames}, question])
    if answer.replace(" ", "") != "417,427":
        raise AssertionError(("video", answer))

    for part in [
        image("https://example.invalid/a.png"),
        image("data:image/png;base64,AA=="),
        audio(b"\x00"),
        {"type": "video", "frames": frames[::-1]},
    ]:
        try:
            ask([part, question], stream=False)
        except urllib.error.HTTPError as error:
            if error.code != 400:
                raise
        else:
            raise AssertionError(f"Accepted invalid {part['type']}")

    def echo(code):
        question = f"Return the following integer unchanged. Respond with only the digits. {code}"
        answer = ask(question)
        if answer != code:
            raise AssertionError(f"Expected {code}, got {answer!r}")

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        # Overlap unrelated prompts of unequal lengths, then reuse the slots for images.
        list(pool.map(echo, ["314", "923817", "1562", "82037"]))
        list(pool.map(read, ["427", "417", "427", "417"]))

    log = "".join(f"module_{i}: passed 24, failed {int(i in (9, 74, 89, 116))}.\n" for i in range(145))
    task = 'Return only a JSON object with the key "total" and the sum of the failing test counts in the log '
    answer = ask(task + "as its integer value. No Markdown.\n" + log + "Return only the JSON object. No Markdown.")
    if json.loads(answer) != {"total": 4}:
        raise AssertionError(("log", answer))
    print(f"Passed images, video, {len(args.speech)} speech files, rejection, concurrency and long JSON.")


if __name__ == "__main__":
    main()
