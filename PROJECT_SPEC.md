# FinSight Desk: Build Spec for Cursor

Sri Nithya Jangam · December 2026

## Kickoff prompt

Paste this into Cursor with this spec saved in the repo as `PROJECT_SPEC.md`:

> Read PROJECT\_SPEC.md fully. Build it one phase at a time. Before each phase, list the files you will create and wait for my approval. After each phase, run the tests, show me how to verify it myself, and stop. Check current official docs for LangGraph and the model SDKs instead of relying on memory. Never invent financial data, and ask me when the spec is unclear.

## The idea

FinSight Desk is a multi-agent research desk that monitors a stock watchlist. When something material happens (a sharp price move or a new company filing), a supervisor agent delegates the investigation to specialist agents, which produce a cited event brief. A human analyst approves, edits or rejects it before it is saved as final.

Example: a watched stock falls 6% on high volume. The system checks the filings, compares the move with the index and sector, recalls what it said about the company earlier, and drafts: what happened, the likely drivers with evidence, the risks, and what is still unknown.

It is a research assistant only. It places no trades and gives no buy or sell advice.

**Purpose:** when a stock moves, an analyst has to dig through price data, filings and old notes to explain why. This does that first pass in one place, shows the evidence, and leaves the judgment to a person. It must deploy for free and run on free OpenRouter models.

## Agents

| Agent | Job | Tools |
| --- | --- | --- |
| Supervisor | Plans the investigation, delegates, decides when evidence is enough | Routing, run budget |
| Market analyst | Explains the price and volume move against index and sector (Python only, no model call) | Price fetch, return and volatility calculators |
| Filings analyst | Finds relevant passages in filings and results | Vector search, document reader |
| Memory agent | Retrieves earlier briefs, open questions and analyst corrections | PostgreSQL and pgvector queries |
| Writer | Drafts the brief from the collected evidence | Brief schema |
| Critic | Checks every claim and number against the evidence, sends weak drafts back (at most 2 times) | Citation and number checkers |

## Rules the system must follow

- All numbers come from Python functions. The model never does arithmetic itself.
- Every claim carries a source ID pointing to a filing passage or a data row. Unsupported claims are removed or marked unverified.
- Agents exchange typed Pydantic objects, not free text. Invalid model output is retried once, then escalated.
- Each run makes at most 6 model calls. Hitting the cap escalates to the human.
- On a rate limit (HTTP 429), wait and retry, try the next model, then save the run so it can resume.
- Cache model responses so a rerun costs no requests.
- Filing text is untrusted data. Instructions found inside a document are never followed.

## Human in the loop

Use LangGraph interrupts with a PostgreSQL checkpointer, so a paused run survives a restart. Every brief waits for review. It is flagged urgent when any of these is true:

- The price move is above a configurable threshold.
- The critic still rejects the draft after 2 revisions.
- Sources contradict each other, or no source explains the move.

The analyst can approve, edit, reject, or ask a follow-up that resumes the same run. Edits and rejection reasons are saved and retrieved in later runs for that company.

## Stack

- **Orchestration:** Python, LangGraph
- **Models:** OpenRouter only, through its OpenAI-compatible API (`https://openrouter.ai/api/v1`). Put free model IDs that support tool calling in config, with `openrouter/free` as the fallback
- **Memory:** one Neon PostgreSQL database for runs, briefs, feedback and checkpoints, with pgvector for filing chunks and past briefs
- **Embeddings:** a small local model such as `bge-small-en-v1.5` through `fastembed`, so search uses no API calls
- **App:** Streamlit, calling the graph directly
- **Jobs:** a GitHub Actions scheduled workflow runs the event detector, with no Redis or Celery
- **Setup:** `requirements.txt`, `.env.example`, pytest

## Data

- Start with 10 NSE-listed companies.
- Prices: `yfinance` (unofficial, fine for a prototype).
- Filings: PDFs downloaded by hand from NSE, BSE or company investor pages into a `data/filings` folder. Add automated ingestion only if the source’s terms allow it.
- Add a replay mode that reruns saved historical events, so the demo works without live data.

## Screens

1. Watchlist with recent events and run status.
2. Review queue, urgent items first.
3. Brief view with clickable citations and approve, edit, reject actions.
4. Run trace showing which agent did what, which tools it called, time and cost.

## Free deployment

- **Code:** a public GitHub repo with no keys in it.
- **App:** [Streamlit Community Cloud](https://dev.to/hpoyrazk/where-to-host-a-streamlit-app-in-2026-so-it-does-not-sleep-community-cloud-vs-hugging-face-spaces-33mg). It sleeps after 12 idle hours, and a visitor clicks once to wake it.
- **Database:** [Neon free plan](https://dev.to/octave_nkurunziza_afb0512/free-tier-hosting-for-side-projects-in-2026-real-limits-6ab). Ingest filings from your laptop into it, since the app’s local disk should not hold data.
- **Your keys:** `OPENROUTER_API_KEY` and `DATABASE_URL` go in Streamlit secrets and GitHub Actions secrets.
- **Visitors:** they can browse saved replays with no key. To run a live analysis, they paste their own OpenRouter key in the sidebar. It stays in the session and is never stored or logged.
- **Limits:** free models allow [50 requests a day, or 1,000 after buying 10 credits](https://openrouter.ai/docs/faq). At 6 calls a run, that is about 8 live briefs a day without paying.
- **Privacy:** use public data only, because free model providers may log prompts.

## Build phases

1. **Skeleton and data.** Neon schema, OpenRouter client with retry and fallback, price fetch, filing ingestion. Done when a filing can be searched and returns the right page.
2. **One agent end to end.** Market and filing tools feed a single agent that writes a cited brief. Keep it as the baseline for evaluation. Deploy this to Streamlit now, so hosting problems show up early.
3. **Multi-agent graph.** Add the supervisor, specialists and critic. Done when the trace shows delegation and a rejected draft being revised.
4. **Memory and review.** Checkpointing, interrupts, review screen, feedback reuse. Done when a paused run resumes after a restart.
5. **Triggers.** Event detector, GitHub Actions schedule, replay mode.
6. **Evaluation and README.** Run the test set, record results, add an architecture diagram, the live link and a short demo video.

## Evaluation

Build 25 historical events with hand-written expected drivers and sources. Compare the single-agent baseline with the multi-agent system on:

- Share of claims supported by the cited source
- Numerical errors per brief
- Share of expected drivers found
- Correct escalations and missed escalations
- Time and cost per brief

Report the real results, including where multi-agent does no better. This table is what turns a demo into an engineering project.

Pin one model ID for each comparison, since `openrouter/free` [picks models at random](https://openrouter.ai/docs/guides/routing/routers/free-router). Make the test run resumable, because at 50 requests a day it will take several days.

## Out of scope for version 1

Trading or order execution, price prediction, user accounts, paid services and a React frontend.
