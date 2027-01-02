"""Replay a fixed Gemma Unified coding workload against one loopback server.

Write JSON Lines to stdout. Never execute generated responses. Use the same
model, prompt template, context, concurrency and prefix-cache policy on both
engines. Run once per server, on an otherwise idle device.
"""

import argparse
import concurrent.futures
import hashlib
import json
import statistics
import sys
import time
import urllib.error
import urllib.request

CLIENT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def prompts():
    def logs(count):
        return "".join(f"module_{i}: passed 24, failed {int(i % 11 == 0)}.\n" for i in range(count))

    request = (
        "Implement a Python parser for these build logs that groups records by module, "
        "counts failures and rejects invalid lines. Include unit tests."
    )
    rows = "".join(f"module_{i}: passed 24, failed {int(i in (9, 74, 89, 116))}.\n" for i in range(145))
    return {
        "sum": "What is 23 times 17? Answer with digits only.",
        "bare": (
            "Write a Python function unique(xs) returning the first occurrence "
            "of each hashable item in input order. Return only Python code, no markdown or explanations."
        ),
        "json": (
            'Return only a JSON object with the key "total" and the sum of the '
            "failing test counts in the log as its integer value. No Markdown.\n"
            + rows
            + "Return only the JSON object. No Markdown."
        ),
        "tests": (
            "Write a Python function merge(intervals) that returns disjoint sorted intervals, "
            "merging touching ranges. Reject reversed intervals and do not mutate inputs. Give "
            "the solution in a single python code block with three assert statements testing edge cases."
        ),
        "short": request,
        "mid": logs(66) + "OK " * 7 + request,
        "long": logs(260) + "OK " * 8 + request,
    }


def long_tasks():
    failed = [i for i in range(259) if 19 <= i % 37 <= 21]
    rows = [f"module_{i}: passed {11 + i % 55}, failed {1 + i % 4 if i in failed else 0}.\n" for i in range(259)]
    extract = (
        "Above is the CI report. Ignore OK separators. Identify every module that failed at least one test. "
        "Return exactly one JSON array of module numbers (integers, in input order). No explanation and no Markdown."
    )
    parser = (
        "Implement a Python function failures(lines) for these CI logs. Accept an iterable of strings. "
        'Ignore standalone OK lines and blank lines. For every other line require exactly "module_ID: passed P, '
        'failed F." with unsigned ASCII decimal numbers and optional surrounding whitespace. Raise ValueError on '
        "malformed lines. Sum failures per module with duplicates. Return a dict mapping integer IDs to integer "
        "failure counts, including zeros. Do not print. Give only a single Python code block, including imports. "
        "No tests or example usage."
    )
    return "".join(rows) + "OK " * 7 + extract, "".join(rows[:127]) + "OK " * 10 + parser, failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("model")
    parser.add_argument("--work", action="store_true", help="Only run the two long tasks to completion.")
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}/v1"
    workload = prompts()

    def save(row):
        print(json.dumps(row), flush=True)

    def run(text, label, rep, limit=65):
        request = {
            "model": args.model,
            "messages": [{"role": "user", "content": text}],
            "max_tokens": limit,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        req = urllib.request.Request(
            base + "/chat/completions", data=json.dumps(request).encode(), headers={"Content-Type": "application/json"}
        )
        start = time.perf_counter()
        first = None
        parts = []
        usage = None
        done = False
        reason = None
        try:
            with CLIENT.open(req, timeout=240) as r:
                for line in r:
                    if line.strip() == b"data: [DONE]":
                        done = True
                        break
                    if not line.startswith(b"data: "):
                        continue
                    msg = json.loads(line[6:])
                    if msg.get("usage"):
                        usage = msg["usage"]
                    for c in msg.get("choices", []):
                        if c.get("finish_reason"):
                            reason = c["finish_reason"]
                        v = c["delta"].get("content")
                        if v:
                            last = time.perf_counter()
                            if first is None:
                                first = last
                            parts.append(v)
        except urllib.error.HTTPError as ex:
            raise RuntimeError(f"HTTP {ex.code} on {label}") from ex
        end = time.perf_counter()
        if not done or not first or not usage or not reason:
            raise ValueError((done, first, usage, reason))
        out = usage["completion_tokens"]
        return dict(
            label=label,
            rep=rep,
            n=usage["prompt_tokens"],
            output=out,
            finish=reason,
            ttft=(first - start) * 1000,
            elapsed=(end - start) * 1000,
            decode=(out - 1) / (end - first) if out > 1 else None,
            sha=hashlib.sha256(text.encode()).hexdigest(),
            text="".join(parts),
        )

    if args.work:
        extract, parser_prompt, expected = long_tasks()
        save(run(workload["sum"], "warm", -1, 16))
        row = run(extract, "extract", -1, 512)
        try:
            actual = json.loads(row["text"])
            exact = actual == expected and all(type(item) is int for item in actual)
        except ValueError:
            exact = False
        save({**row, "exact": exact})
        code = run(parser_prompt, "parser", -1, 1536)
        save(code)
        if row["n"] != 4096 or code["n"] != 2048:
            raise ValueError("Unexpected prompt length. Check the template and checkpoint.")
        print(f"Exact JSON array: {exact}. Review the parser separately.", file=sys.stderr)
        return

    for key, limit in [("sum", 32), ("bare", 128), ("json", 64), ("tests", 320)]:
        save(run(workload[key], key, -1, limit))
    for key, n in [("short", 38), ("mid", 1025), ("long", 4096)]:
        samples = []
        for rep in range(-1, 5):
            row = run(workload[key], key, rep)
            save(row)
            if row["n"] != n or row["output"] != 65:
                raise ValueError(f"{key} expected {n} input tokens and 65 output tokens. Check template and stopping.")
            if rep >= 0:
                samples.append(row)
        first = statistics.median(x["ttft"] for x in samples)
        speed = statistics.median(x["decode"] for x in samples)
        print(f"{n} tokens, median {first:.1f} ms to first content, {speed:.2f} tokens/s", file=sys.stderr)

    rates = []
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for rep in range(3):
            begin = time.perf_counter()
            results = list(
                pool.map(lambda i, rep=rep: run(workload["short"] + " Case " + str(i) + ".", "parallel", rep), range(4))
            )
            seconds = time.perf_counter() - begin
            for row in results:
                save({**row, "parallel": True})
                if row["n"] != 42 or row["output"] != 65:
                    raise ValueError("Unexpected token counts in concurrent batch.")
            rates.append(sum(row["output"] for row in results) / seconds)
            save({"batch": 4, "rep": rep, "tps": rates[-1]})
    print(f"Four clients, median {statistics.median(rates):.2f} tokens/s including prefill", file=sys.stderr)
    save(run(workload["tests"], "complete", -1, 1024))


if __name__ == "__main__":
    main()
