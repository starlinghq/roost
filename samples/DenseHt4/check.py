"""Probe a running DenseHost on loopback. Python standard library, no weights."""

import argparse
import json
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("model")
    parser.add_argument("prompt")
    parser.add_argument("--system", help="Optional system message for a chat template")
    parser.add_argument("--contains", help="Required substring of the short answer")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--long", action="store_true", help="Also test chunked prefill, then repeat the short prompt")
    parser.add_argument("--long-contains", help="Required substring of the long answer")
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}/v1"
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with client.open(base + "/models", timeout=10) as response:
        if args.model not in {item["id"] for item in json.load(response)["data"]}:
            raise SystemExit("Model is missing from /v1/models")

    def complete(text, stream):
        request = {
            "model": args.model,
            "messages": [{"role": "user", "content": text}],
            "max_tokens": args.max_tokens,
            "temperature": 0,
            "stream": stream,
        }
        if args.system:
            request["messages"].insert(0, {"role": "system", "content": args.system})
        req = urllib.request.Request(
            base + "/chat/completions",
            data=json.dumps(request).encode(),
            headers={"Content-Type": "application/json"},
        )
        with client.open(req, timeout=120) as response:
            if not stream:
                reply = json.load(response)
                answer = reply["choices"][0]["message"]["content"]
                if not answer.strip():
                    raise SystemExit("Empty answer")
                print(json.dumps({"text": answer, "usage": reply["usage"]}))
                return answer, reply["usage"]["prompt_tokens"]
            parts = []
            for line in response:
                if line.strip() == b"data: [DONE]":
                    return "".join(parts), None
                if line.startswith(b"data: "):
                    for choice in json.loads(line[6:])["choices"]:
                        parts.append(choice["delta"].get("content") or "")
            raise SystemExit("Stream ended without [DONE]")

    answer, _ = complete(args.prompt, False)
    if args.contains and args.contains not in answer:
        raise SystemExit("Short answer missed the expected substring")
    if args.long or args.long_contains:
        prefix = "".join(f"Row {i} contains apple.\n" for i in range(160))
        long_answer, size = complete(prefix + args.prompt, False)
        if size < 1024:
            raise SystemExit("Prompt did not exercise a long prefill")
        if args.long_contains and args.long_contains not in long_answer:
            raise SystemExit("Long answer missed the expected substring")
    repeated, _ = complete(args.prompt, True)
    if repeated != answer:
        raise SystemExit("Streaming and nonstreaming answers differed")
    print("Streaming replay matched.")


if __name__ == "__main__":
    main()
