"""Aggregate results/raw/*.jsonl into tables and write them into results/RESULTS.md.

The tables go between the `<!-- results:start -->` and `<!-- results:end -->`
markers, so the written analysis around them is kept. Also writes
results/metrics.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finsight.config import ROOT, get_settings  # noqa: E402
from finsight.evaluation import load_eval_events, load_results, summarize  # noqa: E402

RESULTS = ROOT / "results"
START, END = "<!-- results:start -->", "<!-- results:end -->"


def pct(a: float) -> str:
    return f"{100 * a:.0f}%"


COLUMNS = {"baseline": "Single-agent baseline", "multi": "Multi-agent desk",
           "baseline_k16": "Ablation: baseline with 16 passages"}


def summary_table(s: dict) -> str:
    cols = [c for c in COLUMNS if c in s]
    rows = [
        ("Briefs", lambda x: f"{x['briefs']}"),
        ("Claims per brief", lambda x: f"{x['claims_per_brief']:.1f}"),
        ("Claims supported by the cited source", lambda x: f"{pct(x['supported_share'])} ({x['claims_supported']}/{x['claims_total']})"),
        ("Numerical errors per brief", lambda x: f"{x['number_errors_per_brief']:.2f} ({x['briefs_with_number_errors']} briefs affected)"),
        ("Expected drivers found", lambda x: f"{pct(x['drivers_share'])} ({x['drivers_found']}/{x['drivers_expected']})"),
        ("Events fully explained", lambda x: f"{x['events_fully_explained']}/{x['events_with_drivers']}"),
        ("Correct escalations", lambda x: f"{x['correct_escalations']}/{x['expected_urgent']}"),
        ("Missed escalations", lambda x: f"{x['missed_escalations']}/{x['expected_urgent']}"),
        ("False alarms", lambda x: f"{x['false_alarms']}/{x['expected_quiet']}"),
        ("Urgency right on moves of 8% or less", lambda x: f"{x['judgment_correct']}/{x['judgment_events']}"),
        ("Time per brief", lambda x: f"{x['seconds_per_brief']:.2f}s"),
        ("Model calls per brief", lambda x: f"{x['model_calls_per_brief']:.1f}"),
        ("Cost per brief", lambda x: f"${x['cost_per_brief']:.4f}"),
    ]
    out = ["| Metric | " + " | ".join(COLUMNS[c] for c in cols) + " |", "| --- |" + " --- |" * len(cols)]
    for label, f in rows:
        out.append(f"| {label} | " + " | ".join(f(s[c]) for c in cols) + " |")
    return "\n".join(out)


def per_event_table(rows: list[dict]) -> str:
    by = {(r["event_id"], r["system"]): r for r in rows}
    out = ["| Event | Move | Class | Expected urgent | Drivers found (base / multi) | Urgent (base / multi) | Supported claims (base / multi) |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    mark = {True: "yes", False: "no"}
    for ee in load_eval_events():
        b, m = by.get((ee.event.event_id, "baseline")), by.get((ee.event.event_id, "multi"))
        any_r = b or m
        if not any_r:
            continue

        def drv(r):
            return f"{r['metrics']['drivers_found']}/{r['metrics']['drivers_expected']}" if r else "-"

        def urg(r):
            if not r:
                return "-"
            ok = r["metrics"]["urgent"] == ee.expected_urgent
            return mark[r["metrics"]["urgent"]] + ("" if ok else " ✗")

        def sup(r):
            return f"{r['metrics']['claims_supported']}/{r['metrics']['claims_total']}" if r else "-"

        out.append(f"| {ee.event.ticker} {ee.event.date} | {any_r['return_pct']:+.2f}% | {any_r['classification']} | "
                   f"{mark[ee.expected_urgent]} | {drv(b)} / {drv(m)} | {urg(b)} / {urg(m)} | {sup(b)} / {sup(m)} |")
    return "\n".join(out)


def main() -> int:
    files = sorted((RESULTS / "raw").glob("*.jsonl"))
    if not files:
        print("no results in results/raw; run scripts/run_eval.py first")
        return 1
    threshold = get_settings().urgent_move_pct
    blocks, metrics = [], {}
    for f in files:
        rows = load_results(f)
        s = summarize(rows, threshold)
        metrics[f.stem] = s
        model = ", ".join(sorted({x for v in s.values() for x in v["model"]}))
        blocks.append(f"### Model: `{model}` ({f.stem})\n\n{summary_table(s)}\n\n"
                      f"<details><summary>Per-event results</summary>\n\n{per_event_table(rows)}\n\n"
                      "✗ marks an urgency decision that disagrees with the label.\n\n</details>")
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    body = "\n\n".join(blocks)
    doc = RESULTS / "RESULTS.md"
    if doc.exists() and START in doc.read_text():
        text = doc.read_text()
        head, rest = text.split(START, 1)
        tail = rest.split(END, 1)[1]
        doc.write_text(f"{head}{START}\n{body}\n{END}{tail}")
        print(f"updated {doc.relative_to(ROOT)}")
    else:
        print(body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
