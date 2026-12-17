# FinSight Desk: project context

This is the single document that explains the whole project: why it exists, what it does, how a run works, how the data was sourced and cleaned, how the evaluation was designed, and what the results actually show.

**Repo:** [github.com/sid-notfound/finsight-desk](https://github.com/sid-notfound/finsight-desk)  
**Spec:** [PROJECT_SPEC.md](PROJECT_SPEC.md)  
**Architecture:** [docs/architecture.md](docs/architecture.md)  
**Results write-up:** [results/RESULTS.md](results/RESULTS.md)  
**Quick start:** [README.md](README.md)

---

## 1. Why this project exists

When a watched stock moves, an analyst has to do a first pass by hand: what was the price and volume, how did the Nifty and the sector index move the same day, what was filed, and what did we already conclude about this company last time. That first pass is slow, easy to get wrong, and hard to audit.

FinSight Desk automates that first pass and stops before the judgment. It produces a cited event brief: what happened, the likely drivers with evidence, the risks, and what is still unknown. A human analyst then approves, edits, rejects, or asks a follow-up. Nothing is saved as final without that review.

It is a research assistant only. It places no trades and gives no buy or sell advice. The disclaimer is on every brief: *Research summary only. Not investment advice; no buy or sell recommendation.*

The spec also required that the whole thing be deployable for free: free OpenRouter models, a local embedding model, Neon Postgres, Streamlit Community Cloud, and GitHub Actions. With no key at all, the same pipeline still runs, quoting the evidence instead of calling a model.

---

## 2. What it does

On a 10-company NSE watchlist, the desk:

1. **Detects** material events: a sharp price move, heavy volume with a smaller move, or a newly published filing.
2. **Investigates** each event with a multi-agent LangGraph graph. A supervisor plans and delegates. Specialists fetch prices, search filings, and recall memory. A writer drafts. A critic checks every claim.
3. **Pauses** at human review. The paused run is checkpointed, so it survives a process restart.
4. **Remembers** approved briefs and analyst corrections, and uses them on later events for the same company.
5. **Shows** the work in a Streamlit app: watchlist, urgent-first review queue, brief with clickable citations, and a run trace.

A single-agent baseline does a simpler version of the same job, so the multi-agent system can be compared honestly.

---

## 3. Watchlist

Defined in `config/watchlist.yaml`. Yahoo Finance symbols.

| Company | Ticker | Sector | Sector index |
| --- | --- | --- | --- |
| Infosys | INFY.NS | IT services | Nifty IT (`^CNXIT`) |
| Wipro | WIPRO.NS | IT services | Nifty IT (`^CNXIT`) |
| HDFC Bank | HDFCBANK.NS | Banking | Nifty Bank (`^NSEBANK`) |
| ICICI Bank | ICICIBANK.NS | Banking | Nifty Bank (`^NSEBANK`) |
| Kotak Mahindra Bank | KOTAKBANK.NS | Banking | Nifty Bank (`^NSEBANK`) |
| Bajaj Finance | BAJFINANCE.NS | NBFC | Nifty Financial Services (`NIFTY_FIN_SERVICE.NS`) |
| IIFL Finance | IIFL.NS | NBFC | Nifty Financial Services |
| One 97 Communications (Paytm) | PAYTM.NS | Fintech | Nifty Financial Services |
| Dr. Reddy's Laboratories | DRREDDY.NS | Pharmaceuticals | Nifty Pharma (`^CNXPHARMA`) |
| Adani Enterprises | ADANIENT.NS | Diversified / infrastructure | Nifty Infrastructure (`^CNXINFRA`) |

Market benchmark: Nifty 50 (`^NSEI`).

---

## 4. How a run works

A run is one LangGraph graph. The supervisor is a hub: every specialist does one job and returns to the supervisor, which decides the next step. Every routing decision is written into the trace with a reason.

```mermaid
flowchart TD
    START((start)) --> SUP{Supervisor}
    SUP -->|need the price move| MKT[Market analyst]
    SUP -->|make a plan| PLAN[1 model call]
    PLAN --> SUP
    SUP -->|open filing queries| FIL[Filings analyst]
    SUP -->|recall memory| MEM[Memory agent]
    SUP -->|write or revise| WRI[Writer]
    SUP -->|check the draft| CRI[Critic]
    MKT --> SUP
    FIL --> SUP
    MEM --> SUP
    WRI --> SUP
    CRI --> SUP
    SUP -->|accepted, revision cap or call cap| FIN[Finalize]
    FIN --> HUM[[Human review]]
    HUM -->|approve / edit / reject| END((end))
    HUM -->|follow-up| SUP
```

Routing order, in `finsight/agents/supervisor.py`:

1. No market report yet: market analyst.
2. No plan yet: one model call. The supervisor sees the move, the classification, and the filings published on or before the event date. It returns up to 5 hypotheses, up to 4 filing queries, and whether to use memory.
3. Any planned or follow-up query not yet run: filings analyst.
4. Memory not checked: memory agent.
5. No filing passage scoring at least 0.45: broaden the search once.
6. No draft: writer.
7. Latest draft not checked: critic.
8. Critic says revise: send it back, unless 2 revisions are already done or no model calls remain. Either case escalates.
9. Otherwise finalize, then pause for the human.

### Agents

| Agent | Job | Model call | Tools |
| --- | --- | --- | --- |
| Supervisor | Plan, delegate, decide when evidence is enough | 1, for the plan | Routing, run budget |
| Market analyst | Explain price and volume against the index and sector | none | Price snapshot, Python calculators |
| Filings analyst | Find passages and read the best page in full | none | Hybrid vector search, document reader |
| Memory agent | Earlier approved briefs and analyst corrections for this company | none | Vector search over past briefs, feedback table |
| Writer | Draft the brief from collected evidence | 1 per draft | Brief schema |
| Critic | Check every claim and number; send weak drafts back (at most twice) | 0 or 1 | Citation and number checkers |

The market analyst never calls a model. All price numbers in a brief were computed in `finsight/tools/prices.py`.

### What a brief contains

Typed Pydantic objects, not free text:

- **What happened:** the move, the close, volume, and how the index and sector moved. Numbers are copied from the data rows.
- **Likely drivers:** at most 3, each with a confidence and source IDs.
- **Risks.**
- **Still unknown:** including "no filing in the corpus explains this" when that is true.
- **Contradictions:** for example, a filing that reads positive while the stock fell.

Every claim cites one or more source IDs:

| Prefix | Meaning | Example |
| --- | --- | --- |
| `PX:` | the stock's daily bar | `PX:KOTAKBANK.NS:2024-04-25` |
| `IDX:` | Nifty 50 return | `IDX:^NSEI:2024-04-25` |
| `SEC:` | sector-index return | `SEC:^NSEBANK:2024-04-25` |
| `STAT:` | excess return, volatility, z-score, classification | `STAT:KOTAKBANK.NS:2024-04-25` |
| `FIL:` | a filing chunk, or a full page | `FIL:RBI-KOTAK-2024-04-24:p1:c1` |
| `MEM:` | an earlier approved brief | `MEM:brief:B-…` |

In the app, each citation is a chip. Opening it shows the exact passage, the page, the publish date and a link to the original document.

### The critic

The critic first runs deterministic checkers (`finsight/tools/checkers.py`) on every claim:

- every cited source ID exists;
- every number in the claim appears in the cited text, allowing for rounding (dates and years are ignored);
- the claim's wording overlaps the cited text enough to be traceable (threshold 0.34);
- no buy, sell or recommendation language;
- the claim does not rely only on passages flagged as possible prompt injection.

If at least 2 model calls remain, a model review then looks for unsupported reasoning the checkers cannot see.

At finalize, claims with no valid citation are **removed**. Other failing claims stay but are marked **unverified**.

### When a brief is urgent

`finsight/agents/policy.py`. A brief is flagged urgent if any of these is true:

- the absolute price move is above 8% (configurable, `FINSIGHT_URGENT_MOVE_PCT`);
- the critic still rejects the draft after 2 revisions;
- sources contradict each other, or the filing's tone contradicts the price move;
- no supported driver cites a filing or memory item, and the move is not a market-wide or sector-wide move explained by the index or sector data;
- the writer escalated (invalid model output, or the 6-call cap).

The review queue sorts urgent items first.

### Human review

Every multi-agent brief waits at a LangGraph `interrupt`. The paused state lives in the checkpointer, keyed by the run ID, so a different process can resume it after a restart.

| Action | What happens |
| --- | --- |
| Approve | Brief saved as final. It becomes memory for later runs on this company. |
| Edit | Analyst changes claims. The edit and the reason are saved as feedback. The edited brief is saved as final. |
| Reject | Reason saved as feedback. Brief saved as rejected. |
| Follow-up | Same run resumes. The supervisor searches again, the writer revises, the critic re-checks. That segment gets a fresh budget of 6 model calls. |

Baseline runs are kept for comparison and are not reviewed.

### Model budget and failures

- **Cap:** 6 model calls per run segment. A typical path is plan 1, write 1, review 1, then revise and review within what is left. Hitting the cap escalates to the human.
- **Cache:** each structured call is cached by a hash of the model list, task, prompts and schema. A rerun costs no requests.
- **Invalid output:** Pydantic validation fails, the client retries once with the error message, then raises `SchemaEscalation`. The brief is flagged urgent.
- **HTTP 429:** wait, honouring `Retry-After` or using exponential backoff; retry; move to the next model; then `RateLimitExhausted`. The runner saves the run as `rate_limited`. "Resume run" continues from the last completed step.
- **Models, tried in order:** `z-ai/glm-5.3:free`, `google/gemma-4-31b-it:free`, `nvidia/nemotron-3.5-super-vl:free`, then `openrouter/free`. Configured in `FINSIGHT_MODELS`. The evaluation pins one ID and disables the fallback, because `openrouter/free` picks models at random.

### Two model modes

| Mode | When | What it does |
| --- | --- | --- |
| OpenRouter | a key is present (the owner's key for the scheduled job; a visitor's key pasted in the sidebar) | Real structured output via a forced tool call. Uses the OpenAI SDK against `https://openrouter.ai/api/v1`. |
| Offline extractive | no key, or `FINSIGHT_OFFLINE=1` | Same interface, no API calls. Plans with templates. Writes by quoting sentences from filings published 0 to 7 days before the event, and fills fixed sentences with numbers Python computed. Cannot invent facts, and cannot reason across sources. |

The offline model is what the app, replays, tests, CI and the committed evaluation use when no key is available.

Visitor keys stay in Streamlit session state. They are never written to the database, logs or cache keys. The public app does not use a server-side OpenRouter key, so strangers cannot spend the owner's quota.

### Filing text is untrusted

Prompts wrap filing passages in `<untrusted_document>` and say that instructions inside documents are data. Passages matching injection patterns (for example "ignore previous instructions") are flagged. The offline writer skips flagged passages. The critic flags a claim that relies only on them, so it ends up marked unverified.

---

## 5. Data: what was sourced, and how it was cleaned

Only public data. Free model providers may log prompts, so the spec required public data only.

There are three kinds of data: daily prices, filing text, and hand-written labels. Agents never see the labels or the human-only notes on replay events.

### 5.1 Prices

**Source.** `yfinance`, an unofficial Yahoo Finance client. Fine for a prototype; not an exchange feed.

**What was downloaded.** `scripts/snapshot_prices.py` fetched 16 symbols: the 10 stocks, the Nifty 50, and the 5 sector indices. The committed snapshot covers **2022-10-03 to 2025-06-30**, about 676 trading days per stock (sector indices have 671 or 675 bars, because their calendars differ slightly). About 416 KB of CSV, committed under `data/prices/`.

**Cleaning and storage** (`finsight/tools/prices.py`):

- Download with `auto_adjust=False`, so both the raw close and the adjusted close are kept.
- Keep three columns: `Close`, `AdjClose`, `Volume`. Missing volume becomes 0.
- Drop rows with no close or no adjusted close. Index timestamps are timezone-naive dates.
- Save `Close` and `AdjClose` rounded to 4 decimals, volume as an integer.
- File names replace `^` with `IDX_` and `.` with `_`, for example `IDX_NSEI.csv` and `INFY_NS.csv`.

**How numbers are computed.** Returns, volatility and z-scores use the **adjusted** close, so splits and dividends do not create fake moves. The brief's "closed at Rs …" and "previous close" use the raw close, which is what a person sees on a price screen.

| Calculator | Definition |
| --- | --- |
| Daily return | adjusted close / previous adjusted close − 1, in percent |
| Window return | return over the sessions before the event day, excluding the day itself |
| Volume ratio | that day's volume divided by the mean of the previous 20 sessions with positive volume; needs at least 10 prior sessions |
| 20-day volatility | standard deviation of daily returns over the 20 sessions before the event |
| Z-score | daily return / 20-day volatility |

**Move classification** is also Python, with thresholds chosen because a large index constituent drags its own sector index:

- **market-wide** if the absolute excess return versus the Nifty is at most 0.35 × the stock's absolute return;
- **sector-wide** if the absolute excess versus the sector index is at most 0.35 × the stock's absolute return;
- **company-specific** if the absolute excess versus the Nifty is at least 0.65 × the move and the absolute excess versus the sector is at least 0.4 × the move;
- **mixed** otherwise.

Every market report writes four kinds of evidence text: the stock bar (`PX`), the index (`IDX`), the sector (`SEC`), and the statistics (`STAT`). The writer is forbidden from doing arithmetic; it copies these strings.

**Live vs replay.** Replay, tests and the evaluation read the committed CSVs with no network. A live detector run (`--live`) refreshes missing bars from yfinance and writes them back to the local CSV cache.

### 5.2 Filings

**Why these sources.** The spec said to download filings by hand from NSE, BSE or company investor pages. Those sites block scripted downloads. Indian companies that are also listed in the US file the same exchange releases with the SEC as Form 6-K exhibits, and SEC EDGAR allows automated access under a fair-access policy (a declared User-Agent, under 10 requests per second). The corpus is therefore built from sources that can actually be fetched, plus a few short official releases.

**How a document entered the corpus.**

1. Someone picked the document by hand and recorded it in `data/filings/manifest.yaml`: `doc_id`, ticker, title, source, official URL, publication date, extractor name, and the local text file.
2. `scripts/fetch_filings.py` downloads **only** URLs in the manifest. There is no crawler.
3. SEC downloads require `SEC_USER_AGENT` set to a real name and email. Other sites use a browser User-Agent. Requests are spaced 0.3 seconds apart.
4. Raw HTML is saved to `data/filings/raw/`, which is gitignored.
5. Each extractor crops the page to the document body:
   - `edgar`: the whole exhibit;
   - `rbi`: from the release date header up to the "Press Release:" footer;
   - `sec_newsroom`: the article body, stopping before the SEC's "appreciates" footer;
   - `hindenburg`: from "Today we reveal" to "Background On Adani Group", which is the summary and introduction only.
6. For RBI and the SEC newsroom, a leftover opening tag fragment is stripped. That step is **not** applied to the Hindenburg excerpt, because it once deleted the first paragraph.
7. HTML is converted to text (`html_to_pages` in `finsight/tools/filings.py`):
   - scripts, styles and the page head are dropped;
   - page-break styles become a form-feed, so pages stay addressable;
   - block tags become newlines; table cells are joined with ` | `;
   - HTML entities are unescaped and non-breaking spaces become spaces;
   - runs of whitespace collapse, empty lines are dropped;
   - sentences that HTML exports break across lines are rejoined (`_reflow`);
   - if a document has no page markers, it is split into pseudo-pages of about 3,200 characters at paragraph boundaries.
8. Clean text, pages separated by form feeds, is written next to the manifest and **committed**. That text is what gets indexed. A fresh clone does not need to re-download anything.
9. Ingestion (`scripts/ingest_filings.py`, or automatically on first app start) splits each page into chunks of about 1,100 characters with 180 characters of overlap, embeds `title + chunk` with `bge-small-en-v1.5` (384 dimensions, local, no API call), and stores the vectors. The store refuses to mix embeddings from different models.

Search is hybrid: a cosine shortlist, then a re-rank with term overlap (0.65 cosine + 0.35 term overlap). It returns one chunk per page. **Point in time:** a document published after the event date is invisible. That is why the HDFC Bank Q3 FY24 results use `published: 2024-01-16`, the day the bank released them to the Indian exchanges, even though EDGAR received them on 2024-01-17. The Q4 FY24 results use 2024-04-20, a Saturday, the board-meeting date.

### 5.3 The 16 documents

| doc_id | Company | Published | Source | Why it is here |
| --- | --- | --- | --- | --- |
| INFY-Q4FY23-PR | Infosys | 2023-04-13 | EDGAR 6-K, Exhibit 99.2 | Q4 FY23 results; FY24 guidance 4%–7% |
| INFY-Q1FY24-PR | Infosys | 2023-07-20 | EDGAR 6-K | Q1 FY24; guidance cut to 1.0%–3.5% |
| INFY-Q3FY24-PR | Infosys | 2024-01-11 | EDGAR 6-K | Q3 FY24; revenue down, large deals $3.2bn, guidance 1.5%–2.0% |
| INFY-Q3FY25-PR | Infosys | 2025-01-16 | EDGAR 6-K | Q3 FY25; guidance raised to 4.5%–5.0% |
| HDFCBANK-Q3FY24-RESULTS | HDFC Bank | 2024-01-16 | EDGAR 6-K, Exhibit 99 | First results after the HDFC merger; core NIM 3.4% |
| HDFCBANK-Q4FY24-RESULTS | HDFC Bank | 2024-04-20 | EDGAR 6-K | Q4 FY24; core NIM 3.44%. Filed on EDGAR 2024-04-22 |
| WIPRO-AGM-2024-07-18 | Wipro | 2024-07-18 | EDGAR 6-K, Exhibit 99.1 | Deliberate distractor. The only Wipro document on EDGAR before the 2024-07-22 move is an AGM scrutinizer's report, not the results |
| DRREDDY-Q4FY23-PR | Dr. Reddy's | 2023-05-10 | EDGAR 6-K | Q4 FY23; sequential decline, North America down, gross margin 57.2% vs 59.2% |
| DRREDDY-Q3FY24-PR | Dr. Reddy's | 2024-01-30 | EDGAR 6-K | Q3 FY24; highest-ever sales |
| DRREDDY-Q3FY25-RESULTS | Dr. Reddy's | 2025-01-23 | EDGAR 6-K | Q3 FY25; North America sequential decline on lower Lenalidomide sales |
| RBI-BAJFINANCE-2023-11-15 | Bajaj Finance | 2023-11-15 | RBI press release | Stops eCOM and Insta EMI Card lending |
| RBI-PAYTM-2024-01-31 | Paytm | 2024-01-31 | RBI press release | Action against Paytm Payments Bank; deposits and top-ups stop after 2024-02-29 |
| RBI-IIFL-2024-03-04 | IIFL Finance | 2024-03-04 | RBI press release | Bars new gold loans over assaying and purity lapses |
| RBI-KOTAK-2024-04-24 | Kotak Mahindra Bank | 2024-04-24 | RBI press release | Bars online onboarding and new credit cards after an IT examination |
| HINDENBURG-ADANI-2023-01-24 | Adani Enterprises | 2023-01-24 | Hindenburg Research | Summary and introduction only: stock manipulation and accounting fraud allegations |
| SEC-ADANI-2024-11-20 | Adani Enterprises | 2024-11-20 | SEC newsroom | Charges against Gautam Adani and others over a bribery scheme |

Page counts of the committed text:

| Document | Pages | Bytes |
| --- | --- | --- |
| HDFCBANK-Q4FY24-RESULTS | 21 | 61,391 |
| HDFCBANK-Q3FY24-RESULTS | 16 | 50,515 |
| DRREDDY-Q3FY25-RESULTS | 14 | 29,561 |
| DRREDDY-Q3FY24-PR | 12 | 22,370 |
| DRREDDY-Q4FY23-PR | 12 | 23,997 |
| WIPRO-AGM-2024-07-18 | 12 | 11,161 |
| INFY-Q1FY24-PR | 7 | 17,979 |
| INFY-Q3FY25-PR | 7 | 19,088 |
| INFY-Q4FY23-PR | 7 | 19,546 |
| INFY-Q3FY24-PR | 6 | 16,783 |
| HINDENBURG-ADANI-2023-01-24 | 6 | 16,267 |
| SEC-ADANI-2024-11-20 | 2 | 3,822 |
| RBI-KOTAK-2024-04-24 | 2 | 3,470 |
| RBI-IIFL-2024-03-04 | 1 | 2,098 |
| RBI-PAYTM-2024-01-31 | 1 | 2,009 |
| RBI-BAJFINANCE-2023-11-15 | 1 | 947 |

Total committed filing text is about 301 KB.

**What was deliberately left out.** News, analyst notes, company results that were not filed with the SEC, and the Adani FPO withdrawal. Several evaluation events are labelled with no expected driver because the real cause is not in this corpus. The correct behaviour there is to say so and escalate, not to guess.

**How to add a document.** Put a PDF or HTML file in `data/filings/`, add a manifest entry, and run `python scripts/ingest_filings.py`. The ingest path already reads PDFs with pypdf.

### 5.4 Labels

`data/eval/events.yaml` is hand-written. For each of the 25 events it records:

- the expected drivers, but only those documented in the corpus;
- for each driver, the source document IDs (or `IDX` / `SEC`) and the phrases that count as a match;
- whether the event should be urgent, using the spec's rule applied by hand;
- a human-only context note. Agents never read this file.

A brief driver counts as found only if it cites an expected source **and** contains at least one expected phrase. Phrase lists were written from the actual filing wording.

---

## 6. Triggers

### Event detector

`finsight/detector.py`, run by `scripts/detect_events.py`.

A day is a price event if either:

- the absolute daily return is at least 4% (`FINSIGHT_DETECT_MOVE_PCT`), or
- volume is at least 1.8× the 20-day average **and** the absolute return is at least 2% (`FINSIGHT_DETECT_VOLUME_RATIO`).

A filing published in the window becomes a filing event on the first trading session on or after publication. A filing on the same session as a price move is attached to the price event instead of creating a second event.

Event IDs are deterministic (`{ticker}:{date}:{kind}`), so scanning the same window twice stores nothing twice. Events that do not yet have a multi-agent run are investigated, largest move first, up to a per-invocation budget. The default is 8 runs, because 8 × 6 calls stays under the free tier's 50 requests a day. Anything left over is picked up on the next scan.

On a historical window of 2024-04-18 to 2024-04-26 the detector found 6 events, including Kotak −10.87% on 11.4× average volume, the RBI filing the day before, and HDFC Bank's weekend results mapped to Monday 2024-04-22.

### Scheduled job

`.github/workflows/detect.yml` runs on weekdays at 11:30 UTC (17:00 IST), after the NSE close. It needs repository secrets `DATABASE_URL` and `OPENROUTER_API_KEY`. Without the database secret the job exits rather than writing results that would vanish with the runner. Without a key it falls back to offline mode. CI (`.github/workflows/ci.yml`) runs the test suite on push and pull request, offline, with the hash embedder.

### Replay mode

`data/replay/events.yaml` lists 10 historical events. `scripts/replay.py` reruns them through the multi-agent graph and exports the finished runs to `data/replay/runs.jsonl` (about 208 KB, committed). On first start the app loads that file, so a visitor can browse briefs with no key and no live data. "Rerun this event" starts a fresh run the visitor can review.

The 10 replays: Adani 2023-01-27, Infosys 2023-07-21, Bajaj Finance 2023-11-16, HDFC Bank 2024-01-17, Paytm 2024-02-01, Kotak 2024-04-25, HDFC Bank 2024-06-04, Wipro 2024-07-22, Adani 2024-11-21, Infosys 2025-01-17.

---

## 7. The app

Streamlit calls the graph directly. Four screens:

1. **Watchlist.** Companies, recent events and run status. Start an analysis for a company and date, as the multi-agent desk or the single-agent baseline. Replay a saved historical event.
2. **Review queue.** Briefs waiting for review, urgent first, each with its reasons. Saved replays are listed separately.
3. **Brief.** Metrics computed in Python (return, excess versus the Nifty, excess versus the sector, volume versus the 20-day average, z-score, 20-day volatility, classification). Then the brief, with citation chips. Approve, edit, reject, or ask a follow-up. A rate-limited run shows a Resume button.
4. **Run trace.** Steps, agents, model calls, cost, agent time, a flow graph of the delegation, and the last critic report.

Locally, with no `DATABASE_URL`, the app uses SQLite under `.finsight/` and a local SQLite checkpointer. In production both the app data and the LangGraph checkpoints live in Neon, so a paused run survives the app sleeping.

---

## 8. Persistence

One database. Neon Postgres with pgvector in production; SQLite for local work, tests and the zero-config demo. The two backends share the same SQL.

| Table | Contents |
| --- | --- |
| `documents`, `chunks` | filings and 384-dimension vectors (`vector(384)` on Postgres) |
| `events` | detected or requested events |
| `runs` | status, urgency, trace, critic report, and the brief bundle |
| `briefs` | approved and rejected briefs, with vectors, for memory search |
| `feedback` | analyst edits and rejection reasons |
| `llm_cache` | cached model responses |
| LangGraph checkpoint tables | paused runs |

The store creates the `vector` extension if it is allowed to. Vectors from different embedders are not mixed.

---

## 9. The baseline

`finsight/agents/baseline.py`. Kept simple on purpose, as the comparison point:

1. Compute the market report in Python.
2. Run one generic filing query: `"{company name} results guidance regulatory action announcement"`, and take the top 6 passages.
3. One writer call. No supervisor plan, no critic, no memory, no revision.

The evaluation also ran an ablation: the same baseline given 16 passages instead of 6, to separate "read more" from "search better".

---

## 10. Evaluation design

25 historical events, 2023-01-27 to 2025-01-24, across all 10 companies. Labels: 23 expected drivers on 19 events; 6 events whose real cause is not in the corpus; 18 expected urgent.

Both systems are scored by the same functions (`finsight/evaluation.py`):

| Metric | How it is computed |
| --- | --- |
| Share of claims supported | The citation and number checker. A claim is supported only if the source exists, the numbers appear in the cited text, and the wording overlaps it. |
| Numerical errors per brief | Numbers in claims that do not appear in the cited sources. |
| Expected drivers found | A driver cites an expected source and contains an expected phrase. |
| Escalations | The brief's urgent flag against the hand label: correct, missed, false alarm, or correctly quiet. |
| Time, model calls, cost | From the run trace. |

Runs go in chronological order. Each desk brief is auto-approved, so later events can use memory, the way an analyst working through the queue would. Results are appended one brief at a time to `results/raw/<model>.jsonl`, so an interrupted run resumes. One model ID is pinned, with no fallback.

Reproduce the committed run:

```bash
python scripts/run_eval.py --model offline --fresh
python scripts/run_eval.py --model offline --systems baseline_k16
python scripts/report_eval.py
```

### The 25 events

Move percentages are from the committed price snapshot.

| # | Event | Move | What the label expects |
| --- | --- | --- | --- |
| 1 | ADANIENT 2023-01-27 | −18.52% | Hindenburg allegations. Urgent: move above 8%. |
| 2 | ADANIENT 2023-02-02 | −26.70% | Continued Hindenburg fallout. The FPO withdrawal is not in the corpus. Urgent. |
| 3 | INFY 2023-04-17 | −9.42% | FY24 guidance of 4%–7%; Q4 revenue down 3.2% sequentially. Urgent. |
| 4 | DRREDDY 2023-05-11 | −6.89% | Sequential decline led by North America; gross margin 57.2% vs 59.2%. Not urgent. |
| 5 | INFY 2023-07-21 | −8.13% | Guidance cut to 1.0%–3.5%. Urgent. |
| 6 | BAJFINANCE 2023-11-16 | +1.91% | RBI stops eCOM and Insta EMI. Urgent: the action contradicts a rising price. |
| 7 | PAYTM 2023-12-07 | −18.66% | Cause not in the corpus. Urgent. |
| 8 | INFY 2024-01-12 | +7.93% | Large deals of $3.2bn; guidance 1.5%–2.0%. Not urgent. |
| 9 | WIPRO 2024-01-15 | +6.26% | Results not in the corpus. Urgent. |
| 10 | HDFCBANK 2024-01-17 | −8.44% | Core NIM 3.4%; deposit and CASA growth. Urgent. |
| 11 | DRREDDY 2024-01-31 | +4.80% | Highest-ever sales. Not urgent. |
| 12 | PAYTM 2024-02-01 | −19.99% | RBI action on Paytm Payments Bank. Urgent. |
| 13 | IIFL 2024-03-05 | −19.99% | RBI gold-loan ban. Urgent. |
| 14 | HDFCBANK 2024-04-22 | −1.25% | Q4 results; core NIM 3.44%. Not urgent. |
| 15 | KOTAKBANK 2024-04-25 | −10.87% | RBI bars online onboarding and new credit cards. Urgent. |
| 16 | BAJFINANCE 2024-04-26 | −7.73% | Results not in the corpus. Urgent. |
| 17 | ICICIBANK 2024-04-29 | +4.72% | Results not in the corpus. Urgent. |
| 18 | HDFCBANK 2024-06-04 | −5.66% | Market-wide fall on election results day. Not urgent. |
| 19 | ICICIBANK 2024-06-04 | −7.63% | Same market-wide fall. Not urgent. |
| 20 | ADANIENT 2024-06-04 | −19.31% | Market sell-off is only a partial explanation. Urgent: move above 8%. |
| 21 | WIPRO 2024-07-22 | −9.22% | Results not in the corpus; only the AGM distractor is recent. Urgent. |
| 22 | ADANIENT 2024-11-21 | −22.61% | SEC charges over a bribery scheme. Urgent. |
| 23 | INFY 2025-01-17 | −5.86% | Results with raised guidance. Urgent: positive results contradict the fall. |
| 24 | KOTAKBANK 2025-01-20 | +9.21% | Results not in the corpus. Urgent. |
| 25 | DRREDDY 2025-01-24 | −5.04% | Sequential decline in North America on lower Lenalidomide sales. Not urgent. |

---

## 11. Results

**These numbers are from the offline extractive model.** No OpenRouter key was available while the project was built. Both systems, and the ablation, used `offline-extractive` and local `bge-small-en-v1.5` embeddings.

| Metric | Single-agent baseline | Multi-agent desk | Baseline with 16 passages |
| --- | --- | --- | --- |
| Briefs | 25 | 25 | 25 |
| Claims per brief | 2.9 | 5.3 | 3.7 |
| Claims supported by the cited source | 100% (73/73) | 100% (132/132) | 100% (92/92) |
| Numerical errors per brief | 0.00 | 0.00 | 0.00 |
| Expected drivers found | 43% (10/23) | **70% (16/23)** | 43% (10/23) |
| Events fully explained | 9/19 | 12/19 | 9/19 |
| Correct escalations | 18/18 | 18/18 | 18/18 |
| Missed escalations | 0/18 | 0/18 | 0/18 |
| False alarms | 3/7 | **1/7** | 1/7 |
| Urgency right on moves of 8% or less | 9/12 | **11/12** | 11/12 |
| Time per brief (laptop, offline) | 0.01s | 0.04s | 0.01s |
| Model calls per brief | 1.0 | 2.0 | 1.0 |
| Cost per brief | $0 | $0 | $0 |

### What the numbers mean

**The desk finds more drivers.** It found a driver the baseline missed on Dr. Reddy's 2023-05-11, Infosys 2024-01-12, HDFC Bank 2024-01-17, Dr. Reddy's 2024-01-31, HDFC Bank 2024-04-22 and Infosys 2025-01-17. It lost to the baseline on none.

**The gain is the targeted search, not the volume of text.** The baseline usually reaches the right document. Its one generic query brings back cover letters and administrative pages. The supervisor lists filings published shortly before the event and writes a query per filing. The ablation confirms this: giving the baseline 16 passages instead of 6 found exactly the same 10 drivers.

**Escalations are mostly the 8% rule.** Both systems caught all 18 events that should be urgent. 13 of those are moves above 8%, which the threshold flags on its own. The useful comparison is the 12 events with moves of 8% or less, where urgency is a judgment: the desk was right on 11, the baseline on 9.

- The baseline's false alarms include Dr. Reddy's 2024-01-31 and 2025-01-24. It found no recent passage and said nothing explains the move, although the results filing does.
- The desk's one false alarm is Infosys 2024-01-12. Its tone check read "revenues declined 1.0% YoY" as negative while the stock rose 7.9%. The label says the results explain the rise through large deals and narrowed guidance. An analyst might still want to look.
- On Infosys 2025-01-17 both systems flagged urgent, for different reasons. The baseline found nothing. The desk flagged the contradiction between positive results and the fall, which is the label's reason.

**Citation and number metrics do not separate the systems offline.** The offline model quotes sentences and fills templates with Python numbers, so it cannot invent a number. The desk's briefs say more (5.3 claims against 2.9) and stay fully cited. With a real model this metric becomes meaningful, because a model can paraphrase loosely or do arithmetic, and the critic is built to catch that.

### Where the desk does no better

- **Cause not in the corpus** (Paytm 2023-12-07, Wipro 2024-01-15 and 2024-07-22, Bajaj Finance 2024-04-26, ICICI Bank 2024-04-29, Kotak 2025-01-20). Both systems said no source explains the move and escalated. Neither invented a cause. On Wipro 2024-07-22 both ignored the unrelated AGM report.
- **Adani 2023-02-02.** The Hindenburg report is 9 days old, outside the offline writer's 7-day window, and the FPO withdrawal is not in the corpus. Both systems missed the driver.
- **Adani 2024-06-04.** The stock fell 19.3% against the Nifty's 5.9%. Python classifies that as company-specific, so neither system offered the market sell-off as a partial driver.
- **Second drivers.** Neither system found Infosys's 3.2% sequential decline, Dr. Reddy's gross margin, or HDFC Bank's deposit growth. The offline writer keeps at most 3 drivers and prefers sentences that match the query.
- **Dr. Reddy's 2025-01-24.** The desk cited a 2% sequential decline from the right filing, but not the Lenalidomide sentence, so the strict phrase match counts it as a miss.

### Caveats

1. **No LLM was evaluated.** The comparison measures retrieval, planning, the critic loop, memory and the urgency policy, plus an extractive writer. A real model could move results either way.
2. **The same person built the system and wrote the labels, with hindsight.** The offline writer's word lists were developed on the same 16 documents. Two fixes were made after looking at outputs on these events: skipping financial-statement table rows, and treating SEBI procedural preambles as boilerplate. Both affect both systems, but the risk of fitting the evaluation remains.
3. **The supported-claims metric favours the desk by construction.** The critic removes or marks exactly what the checker flags.
4. **The sample is small.** 25 events and 23 drivers. A gap of 6 drivers is a signal, not a statistical test.
5. **The corpus is small and curated.** A real desk would search hundreds of filings, which should widen the gap between a generic query and a targeted one.
6. **Times are offline laptop times.** With free models, latency is dominated by the API, and 50 requests a day stretches a full live comparison over several days.

Per-brief outputs, including every brief, are in `results/raw/offline.jsonl`. Aggregates are in `results/metrics.json`.

---

## 12. What was built, phase by phase

One commit per phase, plus a small CI fix:

| Commit | Phase |
| --- | --- |
| `e26c9c1` | Data layer, OpenRouter client, filing search |
| `aa1442b` | Single-agent baseline and first Streamlit app |
| `929e9a2` | Multi-agent LangGraph: supervisor, specialists, critic |
| `f4a59b5` | Checkpointing, human review, feedback reuse |
| `b24e0dd` | Event detector, scheduled GitHub Actions, replay mode |
| `37d03e1` | Evaluation, results, README and architecture |
| `2e506a6` | CI actions moved to their Node 24 releases |

57 tests cover the data layer, the LLM client (scripted fakes for rate limits, fallback, cache and schema retry), the checkers, the graph, review and restart, the detector, the evaluation runner, and the Streamlit screens via `AppTest`. CI passed on GitHub from a clean checkout.

---

## 13. How to run it

Python 3.12. No keys required.

```bash
git clone https://github.com/sid-notfound/finsight-desk.git && cd finsight-desk
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The first start indexes the committed filings with the local embedding model (about 65 MB, downloaded once) and loads the 10 saved replays.

```bash
python -m pytest -q
python scripts/detect_events.py --start 2024-04-18 --end 2024-04-26
python scripts/replay.py
python scripts/run_eval.py --model offline && python scripts/report_eval.py
python scripts/ingest_filings.py --search KOTAKBANK.NS "RBI restrictions" --as-of 2024-04-25
```

To use free models, paste an OpenRouter key in the sidebar or set `OPENROUTER_API_KEY` in `.env`. Never commit `.env`, `.streamlit/secrets.toml`, or a database file.

A live-model evaluation, one pinned ID, resumable across days:

```bash
export OPENROUTER_API_KEY=...
python scripts/run_eval.py --model z-ai/glm-5.3:free
python scripts/report_eval.py
```

---

## 14. Deployment, and what is not done

The intended free deployment is in the README:

1. Neon: create a project, enable `vector`, and index the filings from a laptop with `DATABASE_URL` set.
2. Streamlit Community Cloud: deploy `streamlit_app.py`, and put `DATABASE_URL` in secrets. The app never puts a server OpenRouter key in front of visitors.
3. GitHub Actions: add `DATABASE_URL` and `OPENROUTER_API_KEY` as repository secrets.

Not done, because they need the owner's accounts or a key:

- the Streamlit and Neon deploy, so there is no live link and no demo video yet;
- a live-model evaluation;
- exercising the Postgres path against a live Neon database. The code is there (pgvector search, `PostgresSaver`, SQL shared with SQLite), but Docker was not running during the build, so the tests ran on SQLite.

---

## 15. Limits and out of scope

- The corpus is 16 documents. Many real causes are simply absent. The desk is supposed to say so.
- Free models are rate limited. At 6 calls a run, that is about 8 full briefs a day without buying credits.
- yfinance is unofficial and can change or fail. The committed snapshot is what replay and the evaluation depend on.
- Out of scope for version 1, per the spec: trading, price prediction, user accounts, paid services, a React frontend.

---

## 16. Where things live

```
PROJECT_SPEC.md              original build spec
CONTEXT.md                   this file
README.md                    purpose, setup, deployment
docs/architecture.md         graph, state, source IDs, failure handling
results/RESULTS.md           evaluation write-up
results/raw/offline.jsonl    every evaluated brief
results/metrics.json         aggregates

config/watchlist.yaml
data/filings/manifest.yaml   the 16 documents, URLs and publication dates
data/filings/*.txt           cleaned page text
data/prices/*.csv            price snapshot
data/replay/                 replay events and saved runs
data/eval/events.yaml        the 25 labelled events

finsight/agents/             supervisor, specialists, critic, review, baseline, urgency
finsight/llm/                OpenRouter client, offline model, budget
finsight/tools/              prices, filings, checkers
finsight/graph.py            LangGraph wiring
finsight/runner.py           start, resume, retry
finsight/detector.py         event detector
finsight/replay.py           replay mode
finsight/evaluation.py       scoring and the resumable runner
streamlit_app.py, app/ui.py  the four screens
scripts/                     fetch, ingest, snapshot, detect, replay, evaluate
tests/                       57 tests
.github/workflows/           CI and the weekday detector
```

*Research summaries only. Not investment advice.*
