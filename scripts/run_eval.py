"""Run the evaluation: single-agent baseline vs multi-agent desk on data/eval/events.yaml.

    python scripts/run_eval.py --model offline                       # no key needed
    OPENROUTER_API_KEY=... python scripts/run_eval.py --model z-ai/glm-5.3:free
    python scripts/report_eval.py                                    # tables into results/RESULTS.md

Resumable: results are appended per brief to results/raw/<model>.jsonl and the
run's own database (.finsight/eval/<model>.db) keeps memory and the model cache.
With a free model (50 requests a day) rerun the same command each day until done.
One model ID is pinned per comparison, with no fallback.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finsight.bootstrap import ensure_corpus  # noqa: E402
from finsight.checkpoint import open_checkpointer  # noqa: E402
from finsight.config import ROOT, STATE_DIR, get_settings  # noqa: E402
from finsight.deps import build_deps  # noqa: E402
from finsight.evaluation import ALL_SYSTEMS, SYSTEMS, run_eval  # noqa: E402
from finsight.graph import build_graph  # noqa: E402
from finsight.llm.offline import OfflineLLM  # noqa: E402
from finsight.llm.openrouter import OpenRouterLLM  # noqa: E402
from finsight.store import open_store  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="offline", help="'offline' or one OpenRouter model ID (pinned, no fallback)")
    ap.add_argument("--systems", default=",".join(SYSTEMS), help=f"comma-separated subset of {', '.join(ALL_SYSTEMS)}")
    ap.add_argument("--limit", type=int, help="stop after this many briefs")
    ap.add_argument("--fresh", action="store_true", help="discard earlier results and the eval database for this model")
    args = ap.parse_args()

    slug = re.sub(r"[^a-zA-Z0-9]+", "-", args.model).strip("-")
    out = ROOT / "results" / "raw" / f"{slug}.jsonl"
    db = STATE_DIR / "eval" / f"{slug}.db"
    ckpt = db.with_name(f"{slug}-checkpoints.db")
    if args.fresh:
        for p in (out, db, ckpt, *db.parent.glob(f"{slug}*.db-*")):
            p.unlink(missing_ok=True)
    db.parent.mkdir(parents=True, exist_ok=True)
    settings = get_settings().with_overrides(database_url="", sqlite_path=db, checkpoint_path=ckpt)
    store = open_store(settings)

    if args.model == "offline":
        llm = OfflineLLM()
    else:
        key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not key:
            print("OPENROUTER_API_KEY is required for a model evaluation")
            return 1
        llm = OpenRouterLLM(key, [args.model], fallback=None, store=store)
    deps = build_deps(settings, store=store, llm=llm)
    ensure_corpus(store, deps.embedder)
    graph = build_graph(deps, open_checkpointer(settings))
    systems = tuple(s for s in args.systems.split(",") if s in ALL_SYSTEMS)
    print(f"model={args.model} embedder={deps.embedder.name} systems={systems} -> {out.relative_to(ROOT)}")
    added = run_eval(deps, out, systems, limit=args.limit, graph=graph)
    print(f"added {added} result(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
