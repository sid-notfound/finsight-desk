"""Evaluation: single-agent baseline vs multi-agent desk on 25 labelled historical events.

Both systems are scored by the same deterministic functions:

* supported claims: `check_brief` (citation exists, numbers appear in the cited
  text, wording overlaps it). The multi-agent critic uses the same checker, so
  this metric favours the multi-agent system by construction; the report says so.
* number errors: numbers in claims that do not appear in the cited sources.
* expected drivers found: a brief driver cites an expected source and mentions
  one of the expected phrases (see data/eval/events.yaml).
* escalations: the brief's urgent flag against the hand label.
* time, model calls and cost per brief.

Runs are appended to a JSONL file one brief at a time, so an interrupted
evaluation (e.g. the free tier's 50 requests a day) resumes where it stopped.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import yaml

from .config import EVAL_DIR
from .deps import Deps
from .schemas import Brief, Event, Evidence, Review
from .tools.checkers import check_brief

EVAL_EVENTS = EVAL_DIR / "events.yaml"
SYSTEMS = ("baseline", "multi")
# Ablation: the baseline given as many passages as the multi-agent desk typically sees,
# to separate "more evidence" from "better orchestration".
ABLATIONS = ("baseline_k16",)
ALL_SYSTEMS = (*SYSTEMS, *ABLATIONS)
BASELINE_K = {"baseline": 6, "baseline_k16": 16}


@dataclass
class EvalEvent:
    event: Event
    drivers: list[dict]
    expected_urgent: bool
    why: str
    context: str


def load_eval_events(path: Path = EVAL_EVENTS) -> list[EvalEvent]:
    out = []
    for e in yaml.safe_load(path.read_text())["events"]:
        day = e["date"] if isinstance(e["date"], date) else date.fromisoformat(str(e["date"]))
        ev = Event(event_id=Event.make_id(e["ticker"], day, "price_move"), ticker=e["ticker"], date=day, kind="price_move")
        out.append(EvalEvent(ev, e.get("drivers") or [], bool(e["expected_urgent"]), e.get("why", ""), e.get("context", "")))
    return sorted(out, key=lambda x: x.event.date)


# ---- scoring ---------------------------------------------------------------------------

def _source_matches(source_id: str, sources: list[str]) -> bool:
    parts = source_id.split(":")
    if parts[0] == "FIL" and len(parts) > 1:
        return parts[1] in sources
    return parts[0] in sources and parts[0] in ("IDX", "SEC")


def driver_found(expected: dict, brief: dict) -> bool:
    phrases = [p.lower() for p in expected["any"]]
    for d in brief.get("drivers", []):
        claim = d["claim"]
        text = claim["text"].lower()
        if any(p in text for p in phrases) and any(_source_matches(s, expected["sources"]) for s in claim["source_ids"]):
            return True
    return False


def score_brief(brief: dict, evidence: dict, ee: EvalEvent, urgent: bool) -> dict:
    report = check_brief(Brief.model_validate(brief), {k: Evidence.model_validate(v) for k, v in evidence.items()})
    found = [driver_found(d, brief) for d in ee.drivers]
    return {
        "claims_total": report.claims_total,
        "claims_supported": report.claims_supported,
        "number_errors": report.number_errors,
        "drivers_expected": len(ee.drivers),
        "drivers_found": sum(found),
        "urgent": urgent,
        "expected_urgent": ee.expected_urgent,
        "escalation": ("correct" if urgent and ee.expected_urgent else "missed" if ee.expected_urgent
                       else "false_alarm" if urgent else "correct_quiet"),
    }


# ---- running ---------------------------------------------------------------------------

def done_keys(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    return {(r["event_id"], r["system"]) for r in map(json.loads, path.read_text().splitlines()) if r}


def run_event(deps: Deps, ee: EvalEvent, system: str, graph=None) -> dict:
    """Run one system on one event. Raises RateLimitExhausted when the model capacity is gone."""
    from .agents.baseline import run_baseline
    from .llm import RateLimitExhausted
    from .runner import resume_run, start_run

    t0 = time.perf_counter()
    if system in BASELINE_K:
        res = run_baseline(deps, ee.event, k=BASELINE_K[system])
        seconds = time.perf_counter() - t0
        run = deps.store.get_run(res.run_id)
    else:
        out = start_run(deps, ee.event, graph=graph)
        seconds = time.perf_counter() - t0
        if out.get("status") == "rate_limited":
            raise RateLimitExhausted(out.get("error", "rate limited"))
        run = deps.store.get_run(out["run_id"])
        # Auto-approve, as an analyst working through the queue would, so later events can recall memory.
        resume_run(deps, out["run_id"], Review(action="approve", reviewer="eval-auto"), graph=graph)
    bundle = run["brief"]
    trace = run["trace"]
    metrics = score_brief(bundle["brief"], bundle["evidence"], ee, bool(run["urgent"]))
    return {
        "event_id": ee.event.event_id, "system": system, "run_id": run["run_id"], "model": run.get("model"),
        "seconds": round(seconds, 3), "model_calls": run["model_calls"], "cost_usd": run["cost_usd"],
        "cache_hits": sum(s.get("cache_hits", 0) for s in trace), "steps": len(trace),
        "agents": sorted({s["agent"] for s in trace}), "urgent_reasons": run["urgent_reasons"],
        "return_pct": bundle["market"]["return_pct"], "classification": bundle["market"]["classification"],
        "metrics": metrics, "brief": bundle["brief"],
    }


def run_eval(deps: Deps, out_path: Path, systems: tuple[str, ...] = SYSTEMS, *, limit: int | None = None,
             graph=None, log=print) -> int:
    """Append results for every (event, system) not yet in `out_path`. Returns how many were added."""
    from .graph import build_graph
    from .llm import RateLimitExhausted

    graph = graph or build_graph(deps)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(out_path)
    added = 0
    for ee in load_eval_events():
        for system in systems:
            if (ee.event.event_id, system) in done:
                continue
            if limit is not None and added >= limit:
                return added
            try:
                row = run_event(deps, ee, system, graph=graph)
            except RateLimitExhausted as err:
                log(f"stopped: model capacity exhausted ({err}). Rerun later to resume.")
                return added
            with out_path.open("a") as f:
                f.write(json.dumps(row, default=str) + "\n")
            added += 1
            m = row["metrics"]
            log(f"{system:8s} {ee.event.event_id:34s} claims {m['claims_supported']}/{m['claims_total']} "
                f"numerr {m['number_errors']} drivers {m['drivers_found']}/{m['drivers_expected']} "
                f"{m['escalation']:13s} {row['seconds']:.2f}s calls {row['model_calls']}")
    return added


# ---- aggregation ---------------------------------------------------------------------------

def load_results(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarize(rows: list[dict], urgent_pct: float = 8.0) -> dict[str, dict]:
    out = {}
    for system in ALL_SYSTEMS:
        rs = [r for r in rows if r["system"] == system]
        if not rs:
            continue
        ms = [r["metrics"] for r in rs]
        claims = sum(m["claims_total"] for m in ms)
        exp_urgent = [m for m in ms if m["expected_urgent"]]
        exp_quiet = [m for m in ms if not m["expected_urgent"]]
        judgment = [r["metrics"] for r in rs if abs(r["return_pct"]) <= urgent_pct]
        out[system] = {
            "briefs": len(rs),
            "claims_total": claims,
            "claims_supported": sum(m["claims_supported"] for m in ms),
            "supported_share": sum(m["claims_supported"] for m in ms) / claims if claims else 0.0,
            "claims_per_brief": claims / len(rs),
            "number_errors_per_brief": sum(m["number_errors"] for m in ms) / len(rs),
            "briefs_with_number_errors": sum(1 for m in ms if m["number_errors"]),
            "drivers_expected": sum(m["drivers_expected"] for m in ms),
            "drivers_found": sum(m["drivers_found"] for m in ms),
            "drivers_share": (sum(m["drivers_found"] for m in ms) / max(1, sum(m["drivers_expected"] for m in ms))),
            "events_fully_explained": sum(1 for m in ms if m["drivers_expected"] and m["drivers_found"] == m["drivers_expected"]),
            "events_with_drivers": sum(1 for m in ms if m["drivers_expected"]),
            "correct_escalations": sum(1 for m in exp_urgent if m["urgent"]),
            "missed_escalations": sum(1 for m in exp_urgent if not m["urgent"]),
            "false_alarms": sum(1 for m in exp_quiet if m["urgent"]),
            "expected_urgent": len(exp_urgent),
            "expected_quiet": len(exp_quiet),
            "judgment_events": len(judgment),
            "judgment_correct": sum(1 for m in judgment if m["urgent"] == m["expected_urgent"]),
            "seconds_per_brief": sum(r["seconds"] for r in rs) / len(rs),
            "model_calls_per_brief": sum(r["model_calls"] for r in rs) / len(rs),
            "cost_per_brief": sum(r["cost_usd"] for r in rs) / len(rs),
            "model": sorted({r["model"] or "n/a" for r in rs}),
        }
    return out
