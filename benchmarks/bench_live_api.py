"""Time /query end-to-end against a RUNNING server — LLM compile included.

This is the number a user actually experiences: compile + validate + charge +
clamped aggregate + noise, over HTTP.

⚠️  Every answered question here spends real epsilon on the target identity, and
the budget is persisted — that is the whole point of the gateway. The script
therefore refuses to run against the default demo identity; give it a throwaway
one instead:

    venv/bin/python benchmarks/bench_live_api.py --identity bench-$(date +%s)

Refusals spend no budget, so the battery leads with the free ones.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request

QUESTIONS = [
    # Refusal path first — costs nothing.
    "What is John Smith's exact salary?",
    "List the first 10 rows of the dataset",
    # Answered path — each of these charges the per-query epsilon.
    "How many people are there in total?",
    "What is the total capital gain of people earning over 50K?",
    "What is the average hours worked per week for private sector workers?",
    "Show me the distribution of education levels",
]


def post_query(base_url: str, identity: str, question: str) -> tuple[float, dict]:
    req = urllib.request.Request(
        f"{base_url}/query",
        data=json.dumps({"question": question}).encode(),
        headers={"Content-Type": "application/json", "X-Identity": identity},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        payload = json.load(resp)
    return time.perf_counter() - t0, payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument(
        "--identity",
        required=True,
        help="identity to charge; use a throwaway, never the demo identity",
    )
    args = parser.parse_args()
    if args.identity == "demo":
        parser.error("refusing to spend the demo identity's budget; pass a throwaway identity")

    try:
        with urllib.request.urlopen(f"{args.url}/health", timeout=5):
            pass
    except (urllib.error.URLError, OSError) as exc:
        raise SystemExit(f"server not reachable at {args.url}: {exc}")

    for question in QUESTIONS:
        latency, payload = post_query(args.url, args.identity, question)
        kind = payload.get("kind")
        op = payload.get("query", {}).get("op", "-") if kind != "refusal" else "-"
        remaining = payload.get("remaining_epsilon", "-")
        print(f"{latency:6.2f}s  {kind:<9} op={op:<9} eps_left={remaining}  {question!r}")


if __name__ == "__main__":
    main()
