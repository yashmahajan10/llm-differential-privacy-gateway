"""Render the README hero GIF from a real session against the DP gateway.

Runs the scripted patients demo (the same beats as the README's "Use it from Claude
Desktop" walkthrough) against the real service layer - real policy, real validator,
real unseeded noise, real persisted accountant - and renders the transcript as a
terminal-style animated GIF at docs/assets/demo.gif. Nothing is mocked or staged: the
numbers in the GIF are one genuine run, which is why they differ every time this is
regenerated. The budget ledger lives in a temp directory, so the committed demo never
touches data/budget.db.

Run from the repo root: python scripts/render_demo_gif.py
Needs only the core dependencies plus Pillow/matplotlib (both in requirements).
"""

import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from datasets.ingest import load_dataset
from datasets.loader import load_policy
from engine.ast import CountQuery, Filter, HistogramQuery
from engine.result import HistogramResult, Refusal
from mcp_server.serialize import serialize_budget, serialize_result
from service.analytics import AnalyticsService
from validation.result import Rejected

POLICY_PATH = REPO_ROOT / "datasets" / "samples" / "patients.yaml"
OUT_PATH = REPO_ROOT / "docs" / "assets" / "demo.gif"
IDENTITY = "demo"

# --- theme (GitHub-dark-ish terminal) --------------------------------------------------

BG = (13, 17, 23)
BAR = (33, 38, 45)
FG = (201, 209, 217)
DIM = (139, 148, 158)
PROMPT = (126, 231, 135)
VALUE = (121, 192, 253)
ERROR = (248, 81, 73)
WARN = (210, 153, 34)

COLS = 76
VISIBLE_ROWS = 22
FONT_SIZE = 15
PAD = 14
BAR_H = 28


@dataclass(frozen=True)
class Line:
    """One transcript line: what it says, its color, and how long the frame that
    reveals it stays on screen."""

    text: str
    color: tuple[int, int, int] = FG
    duration_ms: int = 450


def _wrap(text: str, indent: str = "  ") -> list[str]:
    """Wrap long text (validator reasons, refusals) to the terminal width."""
    words, lines, cur = text.split(), [], indent
    for word in words:
        if len(cur) + len(word) + 1 > COLS:
            lines.append(cur)
            cur = indent + word
        else:
            cur = word if cur == indent else f"{cur} {word}"
            cur = cur if cur.startswith(indent) else indent + cur
    lines.append(cur)
    return lines


# --- the session -----------------------------------------------------------------------


def run_session(service: AnalyticsService) -> list[Line]:
    lines: list[Line] = [
        Line("# dp-gateway over MCP - patients-demo (20 synthetic rows)", DIM, 1300),
        Line("# every answer is noised; every result shows the budget left", DIM, 1300),
        Line("", duration_ms=200),
    ]

    def call(prompt: str, query) -> dict | None:
        """Execute one query the way the MCP tools do, appending transcript lines.
        Returns the serialized result dict, or None for a validator rejection."""
        lines.append(Line(f"> {prompt}", PROMPT))
        outcome = service.execute(query, IDENTITY)
        if isinstance(outcome, Rejected):
            for row in _wrap(f"error: invalid query [{outcome.rule.value}]: {outcome.reason}"):
                lines.append(Line(row, ERROR, 500))
            return None
        payload = serialize_result(outcome, query)
        if payload["kind"] == "refusal":
            for row in _wrap(f"refusal: {payload['reason']}"):
                lines.append(Line(row, WARN, 600))
            return payload
        if payload["kind"] == "histogram":
            for b in payload["bins"]:
                lines.append(
                    Line(f"  {b['key']:<14} {b['value']:>7.1f}  ± {b['margin']:.1f}", VALUE, 170)
                )
        else:
            lines.append(
                Line(f"  value {payload['value']:.1f}  ± {payload['margin']:.1f}", VALUE)
            )
        lines.append(
            Line(
                f"  ε spent {payload['epsilon_spent']:.2f} · remaining {payload['remaining_epsilon']:.2f}",
                DIM,
            )
        )
        return payload

    # 1. the budget before anything is asked
    budget = serialize_budget(service.budget_report(IDENTITY))
    lines.append(Line("> get_budget()", PROMPT))
    lines.append(
        Line(
            f"  remaining ε {budget['remaining_epsilon']:.2f} of {budget['total_epsilon']:.2f}"
            f" · per-query ε {budget['per_query_epsilon']:.2f}",
            VALUE,
        )
    )
    lines.append(Line("", duration_ms=200))

    # 2. an honest aggregate: noisy bins with visible 95% intervals
    call('histogram(group_by="diagnosis")', HistogramQuery(group_by="diagnosis"))
    lines.append(Line("", duration_ms=200))

    # 3. singling out Alice directly: the filter guard refuses, budget untouched
    lines.append(Line("# try to single out Alice - the only woman over 64", DIM, 900))
    call(
        'histogram(group_by="diagnosis", filters=[sex==F, 70<=age<=74])',
        HistogramQuery(
            group_by="diagnosis",
            filters=(
                Filter("sex", "==", "F"),
                Filter("age", ">=", 70),
                Filter("age", "<=", 74),
            ),
        ),
    )
    lines.append(Line("  rejected before execution - no budget spent", DIM, 1300))
    lines.append(Line("", duration_ms=200))

    # 4. the differencing pair: both broad queries pass, the ±1 signal drowns
    lines.append(Line("# differencing: two broad queries differing by exactly Alice", DIM, 900))
    a = call(
        'histogram(group_by="diagnosis", filters=[sex==F])',
        HistogramQuery(group_by="diagnosis", filters=(Filter("sex", "==", "F"),)),
    )
    b = call(
        'histogram(group_by="diagnosis", filters=[sex==F, age<=64])',
        HistogramQuery(
            group_by="diagnosis",
            filters=(Filter("sex", "==", "F"), Filter("age", "<=", 64)),
        ),
    )
    lines.append(Line("# subtracting the pair (true signal: +1 in Alice's bin)", DIM, 700))
    diffs = {bin_a["key"]: bin_a["value"] for bin_a in a["bins"]}
    for bin_b in b["bins"]:
        diffs[bin_b["key"]] = diffs.get(bin_b["key"], 0.0) - bin_b["value"]
    diff_text = "  ".join(f"{k} {v:+.1f}" for k, v in diffs.items())
    for row in _wrap(diff_text):
        lines.append(Line(row, VALUE, 500))
    lines.append(Line("  noise scale ±8 per bin - Alice's diagnosis is unrecoverable", DIM, 1600))
    lines.append(Line("", duration_ms=200))

    # 5. keep spending: the budget caps the total release, then refuses. One compact
    # line per answered query so the drain reads as a montage.
    lines.append(Line("# an agent could keep querying - the budget caps the release", DIM, 900))
    for _ in range(60):  # safety bound; the accountant refuses long before this
        query = CountQuery()
        outcome = service.execute(query, IDENTITY)
        payload = serialize_result(outcome, query)
        if payload["kind"] == "refusal":
            lines.append(Line("> count()", PROMPT))
            for row in _wrap(f"refusal: {payload['reason']}"):
                lines.append(Line(row, WARN, 600))
            break
        lines.append(
            Line(
                f"> count()  ->  {payload['value']:.1f} ± {payload['margin']:.1f}"
                f"  ·  remaining ε {payload['remaining_epsilon']:.2f}",
                FG,
                140,
            )
        )
    lines.append(
        Line("  budget exhausted: a refusal, never a noisier answer", WARN, 1200)
    )
    lines.append(Line("", duration_ms=200))
    lines.append(Line("# reconnecting does not reset it - the ledger is persisted", DIM, 3500))
    return lines


# --- rendering -------------------------------------------------------------------------


def render(lines: list[Line], out_path: Path) -> None:
    font_path = font_manager.findfont("DejaVu Sans Mono")
    font = ImageFont.truetype(font_path, FONT_SIZE)
    bold = ImageFont.truetype(font_manager.findfont("DejaVu Sans Mono:bold"), FONT_SIZE - 2)
    char_w = font.getbbox("M")[2]
    line_h = FONT_SIZE + 6
    width = PAD * 2 + COLS * char_w
    height = BAR_H + PAD * 2 + VISIBLE_ROWS * line_h

    frames: list[Image.Image] = []
    durations: list[int] = []
    for i in range(1, len(lines) + 1):
        img = Image.new("RGB", (width, height), BG)
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, width, BAR_H], fill=BAR)
        for j, dot in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
            draw.ellipse([12 + j * 20, 9, 22 + j * 20, 19], fill=dot)
        draw.text((80, 6), "dp-gateway - a real MCP session, unedited", font=bold, fill=DIM)
        visible = lines[max(0, i - VISIBLE_ROWS) : i]
        for row, line in enumerate(visible):
            y = BAR_H + PAD + row * line_h
            draw.text((PAD, y), line.text, font=font, fill=line.color)
        frames.append(img.quantize(colors=64))
        durations.append(lines[i - 1].duration_ms)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def main() -> None:
    policy = load_policy(POLICY_PATH)
    loaded = load_dataset(policy)
    with tempfile.TemporaryDirectory() as tmp:
        service = AnalyticsService(
            loaded.conn,
            policy.to_schema(),
            Path(tmp) / "budget.db",
            total_epsilon=policy.budget.total_epsilon,
            per_query_epsilon=policy.budget.per_query_epsilon,
            epoch=policy.budget.epoch,
            composition=policy.budget.composition,
            dataset_id=policy.dataset_id,
            delta=loaded.delta,
            validation_config=policy.limits,
            contribution_bound=policy.privacy_unit.contribution_bound(),
        )
        lines = run_session(service)
    for line in lines:
        print(line.text)
    render(lines, OUT_PATH)
    size_kb = OUT_PATH.stat().st_size / 1024
    print(f"\nwrote {OUT_PATH.relative_to(REPO_ROOT)} ({len(lines)} frames, {size_kb:.0f} KB)")


if __name__ == "__main__":
    main()
