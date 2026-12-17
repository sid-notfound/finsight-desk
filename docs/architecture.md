# Architecture

FinSight Desk is one LangGraph `StateGraph` in a hub-and-spoke shape. A supervisor node decides every step, and the specialists do one job each and hand control back. The Streamlit app, the scheduled detector, replay mode and the evaluation all call the same graph.

## The graph

```mermaid
flowchart TD
    START((start)) --> SUP{Supervisor}
    SUP -->|1. no market report| MKT[Market analyst<br/>Python only]
    SUP -->|2. no plan: 1 model call| SUP
    SUP -->|3. open filing queries| FIL[Filings analyst<br/>hybrid search + page reader]
    SUP -->|4. memory not checked| MEM[Memory agent<br/>past briefs + corrections]
    SUP -->|5. no strong passage| FIL
    SUP -->|6. no draft / revise| WRI[Writer<br/>1 model call]
    SUP -->|7. draft not checked| CRI[Critic<br/>checkers + optional model review]
    MKT --> SUP
    FIL --> SUP
    MEM --> SUP
    WRI --> SUP
    CRI --> SUP
    SUP -->|accepted, revision cap or call cap| FIN[Finalize<br/>apply verdicts, urgency]
    FIN --> HUM[[Human review<br/>interrupt]]
    HUM -->|approve / edit / reject| END((end))
    HUM -->|follow-up question| SUP
```

The supervisor's routing order (`finsight/agents/supervisor.py`):

1. If there is no market report, delegate to the market analyst.
2. If there is no investigation plan, make one model call. The supervisor sees the price move, the classification and the list of filings published before the event. It returns hypotheses, up to 4 filing queries and whether to use memory.
3. If any planned or follow-up query has not been run, delegate to the filings analyst.
4. If memory has not been checked, delegate to the memory agent.
5. If no filing passage scores at least 0.45, broaden the search once.
6. If there is no draft, delegate to the writer.
7. If the latest draft has not been checked, delegate to the critic.
8. If the critic says "revise", send the draft back to the writer, unless 2 revisions are already done or no model calls are left. Either case escalates.
9. Otherwise, finalize.

Every routing decision is a trace step with its reason, so the run trace screen shows delegation explicitly.

## State

`DeskState` (`finsight/agents/common.py`) is a TypedDict with reducers:

- `evidence` is merged by source ID, so each specialist adds to it.
- `trace` is appended.

Everything else is overwritten by the node that owns it: market, plan, queries done, draft and version, critic report and version, budget used, escalations, follow-ups and status. Agents exchange Pydantic models (`finsight/schemas.py`) serialised into this state, not free text.

## Source IDs

Every claim must cite one or more of these:

| Prefix | Example | Produced by |
| --- | --- | --- |
| `PX:` | `PX:KOTAKBANK.NS:2024-04-25` | daily bar, price calculators |
| `IDX:` / `SEC:` | `IDX:^NSEI:2024-04-25` | index and sector-index return |
| `STAT:` | `STAT:KOTAKBANK.NS:2024-04-25` | excess returns, volatility, z-score, classification |
| `FIL:` | `FIL:RBI-KOTAK-2024-04-24:p1:c1`, `FIL:...:p1:page` | filing chunk, or a full page from the document reader |
| `MEM:` | `MEM:brief:B-1a2b3c` | an approved earlier brief |

All `PX`, `IDX`, `SEC` and `STAT` texts are generated in `finsight/tools/prices.py`, so any number a brief reports about prices was computed by Python.

## The critic

The critic first runs the deterministic checkers (`finsight/tools/checkers.py`) on every claim:

- every cited source ID exists in the evidence;
- every number in the claim appears in the cited text, allowing for rounding (dates and years are ignored);
- the claim's wording overlaps the cited text enough to be traceable;
- the claim contains no buy, sell or recommendation language;
- the claim does not rely only on passages flagged as possible prompt injection.

If at least 2 model calls remain, a model review then looks for unsupported reasoning the checkers can't see. Issues go back to the writer, with at most 2 revisions. At finalize, claims with no valid citation are removed and other failing claims are kept but marked **unverified**.

## Model budget and failure handling

| Situation | What happens |
| --- | --- |
| Budget | 6 model calls per run segment: plan 1, write 1, review 1, then revise and review within what is left. A follow-up question starts a new segment with its own budget. |
| Cache | Every structured call is cached by a hash of model list, task, prompts and schema, so a rerun costs no requests. |
| Invalid output | Pydantic validation fails: retry once with the error message, then escalate to the human (the brief is flagged urgent). |
| HTTP 429 | Wait (honouring `Retry-After`, otherwise exponential backoff), retry, move to the next model, then raise `RateLimitExhausted`. The runner saves the run as `rate_limited`; "Resume run" continues from the last completed step in the checkpointer. |
| Call cap | Escalate to the human instead of revising. |

## Persistence

One database holds everything. That is Neon Postgres with pgvector in production, or SQLite locally.

| Table | Contents |
| --- | --- |
| `documents`, `chunks` | filings and their 384-dimension `bge-small-en-v1.5` vectors (`vector(384)` on Postgres) |
| `events` | detected or requested events, with deterministic IDs |
| `runs` | status, urgency, trace, critic report and the brief bundle (brief, market, evidence) |
| `briefs` | approved and rejected briefs with vectors, for memory search |
| `feedback` | analyst edits and rejection reasons, retrieved for later runs on the same company |
| `llm_cache` | cached model responses |
| LangGraph checkpoint tables | paused runs: `PostgresSaver`, or `SqliteSaver` locally |

Search is hybrid: cosine shortlist, then a re-rank with term overlap. It is point in time, so documents published after the event date are invisible to the agents.

## Security and privacy

- Filing text is wrapped as `<untrusted_document>` in prompts, and every system prompt says instructions inside documents are data.
- Passages matching injection patterns are flagged. The writer ignores them, and the critic flags any claim that relies only on them, so it ends up marked unverified.
- Visitors' OpenRouter keys live in Streamlit session state only. They are passed to the client constructor and never written to the database, logs or cache keys.
- The app never uses the owner's server key for visitors.
- The repository contains no secrets. `.env`, `.streamlit/secrets.toml`, local databases and raw downloads are gitignored.

## Offline extractive model

`finsight/llm/offline.py` implements the same interface as the OpenRouter client, with no API calls:

- it plans with templates;
- it writes by quoting sentences from fresh filing passages (published 0 to 7 days before the event);
- it fills fixed sentences with Python-formatted numbers;
- it flags tone contradictions between the filings and the price move.

It keeps the app, replays, tests, CI and the evaluation runnable without a key. It cannot reason across sources the way a model can.
