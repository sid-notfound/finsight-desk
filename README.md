# FinSight Desk

**A multi-agent research desk that explains why a watched stock moved, cites its evidence, and waits for a human to approve.**

[![CI](https://github.com/sid-notfound/finsight-desk/actions/workflows/ci.yml/badge.svg)](https://github.com/sid-notfound/finsight-desk/actions/workflows/ci.yml)

When a stock on the watchlist moves sharply or files something new, a supervisor agent plans an investigation. Specialist agents then do the work:

- one compares the move with the index and the sector;
- one searches the company's filings;
- one recalls what the desk concluded before;
- a writer drafts a brief;
- a critic checks every claim and number against its source.

The brief says what happened, the likely drivers with citations, the risks and what is still unknown. An analyst approves, edits, rejects or asks a follow-up before anything is saved as final.

It is a research assistant only. It places no trades and gives no buy or sell advice.

## Why

When a stock moves, an analyst has to dig through price data, filings and old notes to explain why. FinSight Desk does that first pass in one place and shows the evidence for every sentence. It leaves the judgment to a person, and it flags the cases that most need one: big moves, contradictions, and moves nothing in the sources explains.

It is built to cost nothing: free OpenRouter models, a local embedding model, Neon's free Postgres, Streamlit Community Cloud and GitHub Actions. With no key at all, it still runs end to end in an offline mode that quotes the evidence instead of calling a model.

## Results

On 25 hand-labelled historical events (2023 to 2025, 10 NSE companies), compared with a single-agent baseline:

| | Single-agent baseline | Multi-agent desk |
| --- | --- | --- |
| Expected drivers found | 43% (10/23) | **70% (16/23)** |
| False alarms on events that should stay quiet | 3/7 | **1/7** |
| Missed escalations | 0/18 | 0/18 |
| Claims supported by the cited source | 100% | 100% |
| Numerical errors per brief | 0 | 0 |
| Model calls per brief | 1 | 2 |

These numbers come from the **offline extractive model**, because no API key was available while building. That makes the citation and number metrics uninformative, since the model only quotes. An ablation shows the driver gain comes from the supervisor's targeted searches, not from reading more passages. The full write-up, including where the desk does no better and the caveats, is in [results/RESULTS.md](results/RESULTS.md).

## Screens

| Review queue (urgent first) | Brief with clickable citations | Run trace |
| --- | --- | --- |
| ![Review queue](docs/images/review-queue.png) | ![Citation popover](docs/images/brief-citation.png) | ![Run trace](docs/images/run-trace.png) |

1. **Watchlist:** companies, recent events and run status. You can start an analysis for any date, or replay a saved historical event.
2. **Review queue:** briefs waiting for review, urgent first, each with its reasons.
3. **Brief:** price metrics computed in Python, then claims with citation chips. Each chip opens the exact passage, its page and a link to the source. Below are the approve, edit, reject and follow-up actions.
4. **Run trace:** which agent did what, the tools it called, the model, time and cost, plus a flow graph of the delegation.

## How it works

```mermaid
flowchart LR
    subgraph Triggers
        DET["Event detector<br/>(GitHub Actions, weekdays)"]
        APP["Analyst<br/>(Streamlit)"]
        REP["Replay mode"]
    end
    DET --> SUP
    APP --> SUP
    REP --> SUP
    SUP{"Supervisor<br/>plans, routes, budgets"}
    SUP <--> MKT["Market analyst<br/>Python only"]
    SUP <--> FIL["Filings analyst<br/>vector search + page reader"]
    SUP <--> MEM["Memory agent<br/>past briefs + corrections"]
    SUP <--> WRI["Writer<br/>typed brief"]
    SUP <--> CRI["Critic<br/>citation + number checks"]
    SUP --> FIN["Finalize<br/>verdicts + urgency"]
    FIN --> HUM[["Human review<br/>LangGraph interrupt"]]
    HUM -- "follow-up" --> SUP
    HUM -- "approve / edit / reject" --> DB[("Neon Postgres + pgvector<br/>runs, briefs, feedback,<br/>filing chunks, checkpoints")]
```

| Agent | Job | Tools |
| --- | --- | --- |
| Supervisor | Plans the investigation, delegates, decides when the evidence is enough | Routing, run budget |
| Market analyst | Explains the price and volume move against the index and sector, with no model call | Price fetch, return, volatility and z-score calculators |
| Filings analyst | Finds relevant passages and reads the best page in full | Hybrid vector search, document reader |
| Memory agent | Retrieves earlier approved briefs and analyst corrections | pgvector queries |
| Writer | Drafts the brief from the collected evidence | Brief schema (Pydantic) |
| Critic | Checks every claim and number against its source, sends weak drafts back (at most twice) | Citation and number checkers |

More detail is in [docs/architecture.md](docs/architecture.md).

### How the rules are enforced

| Rule | Where |
| --- | --- |
| All numbers come from Python | `tools/prices.py` writes every price, index and statistic text; the critic rejects numbers that are not in the cited source |
| Every claim cites a source ID; unsupported claims are removed or marked unverified | `tools/checkers.py`, `agents/critic.py`, `apply_verdicts` |
| Typed objects between agents; invalid output retried once, then escalated | `schemas.py`, `llm/openrouter.py` (validation retry, then `SchemaEscalation`) |
| At most 6 model calls per run; hitting the cap escalates | `llm/base.py` `Budget`, supervisor routing |
| On HTTP 429: wait and retry, try the next model, then save the run to resume | `llm/openrouter.py`, `runner.py` (`rate_limited`, `retry_run`) |
| Model responses are cached | `llm_cache` table, keyed by a hash of models, task, prompts and schema |
| Filing text is untrusted | `<untrusted_document>` wrapping, injection flags, critic check |
| A paused run survives a restart | LangGraph `interrupt` with `PostgresSaver` (Neon) or `SqliteSaver` locally |
| Urgent when the move is above the threshold, the critic still rejects after 2 revisions, sources contradict, or nothing explains the move | `agents/policy.py` |
| Edits and rejection reasons are reused for that company | `feedback` table, memory agent, writer prompt |

## Quick start (no keys needed)

Requires Python 3.12.

```bash
git clone https://github.com/sid-notfound/finsight-desk.git && cd finsight-desk
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The first start indexes the 16 committed filings with a local embedding model (about 65 MB, downloaded once) and loads 10 saved replays. Without a key the desk runs in offline extractive mode. To use free LLMs, paste your OpenRouter key in the sidebar, or set `OPENROUTER_API_KEY` in `.env` (copy `.env.example`).

Other entry points:

```bash
python -m pytest -q                                                   # 57 tests, offline
python scripts/detect_events.py --start 2024-04-18 --end 2024-04-26  # detector on a historical week
python scripts/replay.py                                              # rerun the saved historical events
python scripts/run_eval.py --model offline && python scripts/report_eval.py   # the evaluation
python scripts/ingest_filings.py --search KOTAKBANK.NS "RBI restrictions" --as-of 2024-04-25
```

## Deploy for free

1. **Database (Neon free plan).**
   - Create a project and copy the connection string.
   - Run `CREATE EXTENSION IF NOT EXISTS vector;` (the app also tries this itself).
   - From your laptop, index the filings so the app's disk holds no data: `DATABASE_URL=postgresql://... python scripts/ingest_filings.py`.
2. **App (Streamlit Community Cloud).**
   - Create a new app from this repo, with `streamlit_app.py` as the main file and Python 3.12.
   - Under Settings, Secrets, paste the contents of `.streamlit/secrets.toml.example` with your `DATABASE_URL`.
   - Saved replays and LangGraph checkpoints then live in Neon, so paused runs survive the app sleeping.
3. **Scheduled detector (GitHub Actions).**
   - In the repo settings, add the secrets `DATABASE_URL` and `OPENROUTER_API_KEY`.
   - Optionally add a variable `FINSIGHT_MODELS`.
   - `detect.yml` runs on weekdays after the NSE close and investigates at most 8 new events per run (8 runs × 6 calls stays under the free tier's 50 requests a day). The briefs appear in the review queue.

**Keys:**

- Your OpenRouter key is used only by the scheduled detector.
- The public app never uses it for visitors, so strangers cannot spend your quota.
- Visitors can browse replays with no key. To run a live analysis, they paste their own key, which stays in their browser session and is never stored or logged.

**Not done yet:**

- A live link and demo video need the owner's Streamlit and Neon accounts, so the deployment above has not been done.
- The live-model evaluation has not been run.

## Repository layout

```
finsight/
  agents/       supervisor, market, filings, memory, writer, critic, finalize, human review, baseline, urgency policy
  llm/          OpenRouter client (retry, fallback, cache, budget), offline extractive model
  tools/        price calculators, filing ingestion and search, citation and number checkers
  graph.py      LangGraph wiring          runner.py     start / resume / retry runs
  store.py      Postgres+pgvector and SQLite stores    checkpoint.py   LangGraph checkpointer
  detector.py   event detector            replay.py     replay mode     evaluation.py  metrics
app/ui.py, streamlit_app.py   the four screens
scripts/        fetch, ingest, snapshot prices, detect, replay, run and report the evaluation
data/           filings (text + manifest), price snapshots, replay events and runs, evaluation set
results/        RESULTS.md, metrics.json, raw per-brief results
tests/          57 tests: data layer, LLM client, checkers, graph, review, detector, evaluation, app
```

## Data

- **Prices:** daily bars from `yfinance`, an unofficial API that is fine for a prototype. They are snapshotted to `data/prices/` for 2022-10 to 2025-06, so replays and tests need no network.
- **Filings:** 16 public documents.
  - Results releases for Infosys, HDFC Bank and Dr. Reddy's, plus an unrelated Wipro AGM notice kept as a distractor, come from the SEC EDGAR 6-K exhibits these companies file in the US. NSE and BSE block automated downloads.
  - RBI press releases cover Bajaj Finance, Paytm Payments Bank, IIFL Finance and Kotak Mahindra Bank.
  - The SEC newsroom release covers the Adani charges.
  - A short excerpt of the Hindenburg Research report covers Adani.
- **Format:** each document's source URL and publication date are in `data/filings/manifest.yaml`. Text is extracted to `.txt` files, and raw downloads are not committed.
- **Privacy:** only public data is used, because free model providers may log prompts.

## Limits

- The corpus is small (16 documents), so many real causes (results not filed with the SEC, news, analyst notes) are simply absent. The desk says so rather than guessing.
- The evaluation labels were written by the builder with hindsight. The offline writer's word lists were tuned on the same corpus. See [results/RESULTS.md](results/RESULTS.md).
- The Postgres path is implemented, with pgvector search, `PostgresSaver` and SQL shared with SQLite. It was not exercised against a live Neon database during the build. The tests run on SQLite.
- Free models are rate limited (50 requests a day without credits), which is about 8 full briefs a day.
- Out of scope: trading, price prediction, user accounts, paid services.

## Build phases

The history has one commit per phase of [PROJECT_SPEC.md](PROJECT_SPEC.md):

1. Data layer, OpenRouter client and filing search
2. Single-agent baseline and first Streamlit app
3. Multi-agent LangGraph with supervisor, specialists and critic
4. Checkpointing, human review and feedback reuse
5. Event detector, scheduled GitHub Actions and replay mode
6. Evaluation, results and documentation

---

*Research summaries only. Not investment advice.*
