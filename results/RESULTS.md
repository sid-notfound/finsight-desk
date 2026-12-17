# FinSight Desk: evaluation results

25 hand-labelled historical events on the NSE watchlist, single-agent baseline vs the multi-agent desk.

## Summary

- **Drivers:** the multi-agent desk found **70% of the expected drivers (16 of 23)**. The single-agent baseline found **43% (10 of 23)**.
- **Escalations:** neither system missed an escalation (18 of 18 each). On the 7 events that should stay quiet, the desk raised **1 false alarm** and the baseline raised **3**.
- **What drives the gain:** an ablation gave the baseline 16 passages instead of 6. It matched the desk on false alarms but **still found only 43% of drivers**. The driver gain comes from the supervisor planning targeted searches, not from simply reading more.
- **Claims and numbers:** every claim from all three systems was supported by its cited source, with no numerical errors. This run used the **offline extractive model**, which quotes sources word for word, so these two metrics cannot separate the systems here. A run with a real LLM is the next step; the command is at the end.
- **Cost:** the desk makes twice the model calls of the baseline (2 against 1 per brief offline; up to 6 with an LLM that reviews its own drafts).

## What was run

| | |
| --- | --- |
| Events | 25, from 2023-01-27 to 2025-01-24, 10 companies (`data/eval/events.yaml`) |
| Labels | 23 expected drivers on 19 events; 6 events whose cause is not in the corpus; 18 expected urgent |
| Corpus | 16 public documents: results press releases (via SEC EDGAR 6-K), RBI press releases, SEC newsroom, Hindenburg excerpt |
| Prices | committed yfinance snapshot, `data/prices/` |
| Model | `offline-extractive` for both systems (no OpenRouter key was available while building) |
| Embeddings | `bge-small-en-v1.5` via fastembed, local |
| Order | chronological; each desk brief is auto-approved so later events can use memory |
| Budget | at most 6 model calls per run, 2 critic revisions |

**The offline model** stands in for an LLM so the whole pipeline runs without a key. It plans with templates, quotes sentences from the evidence it is given, and fills fixed sentences with numbers computed in Python. It cannot invent facts, but it cannot reason either. Both systems use it in the same way, so the comparison measures what differs between them: retrieval, planning, the critic loop, memory and the urgency policy. It does not measure how well an LLM writes or reasons.

## Results

<!-- results:start -->
### Model: `offline-extractive` (offline)

| Metric | Single-agent baseline | Multi-agent desk | Ablation: baseline with 16 passages |
| --- | --- | --- | --- |
| Briefs | 25 | 25 | 25 |
| Claims per brief | 2.9 | 5.3 | 3.7 |
| Claims supported by the cited source | 100% (73/73) | 100% (132/132) | 100% (92/92) |
| Numerical errors per brief | 0.00 (0 briefs affected) | 0.00 (0 briefs affected) | 0.00 (0 briefs affected) |
| Expected drivers found | 43% (10/23) | 70% (16/23) | 43% (10/23) |
| Events fully explained | 9/19 | 12/19 | 9/19 |
| Correct escalations | 18/18 | 18/18 | 18/18 |
| Missed escalations | 0/18 | 0/18 | 0/18 |
| False alarms | 3/7 | 1/7 | 1/7 |
| Urgency right on moves of 8% or less | 9/12 | 11/12 | 11/12 |
| Time per brief | 0.01s | 0.04s | 0.01s |
| Model calls per brief | 1.0 | 2.0 | 1.0 |
| Cost per brief | $0.0000 | $0.0000 | $0.0000 |

<details><summary>Per-event results</summary>

| Event | Move | Class | Expected urgent | Drivers found (base / multi) | Urgent (base / multi) | Supported claims (base / multi) |
| --- | --- | --- | --- | --- | --- | --- |
| ADANIENT.NS 2023-01-27 | -18.52% | company-specific | yes | 1/1 / 1/1 | yes / yes | 6/6 / 7/7 |
| ADANIENT.NS 2023-02-02 | -26.70% | company-specific | yes | 0/1 / 0/1 | yes / yes | 2/2 / 3/3 |
| INFY.NS 2023-04-17 | -9.42% | company-specific | yes | 1/2 / 1/2 | yes / yes | 3/3 / 5/5 |
| DRREDDY.NS 2023-05-11 | -6.89% | company-specific | no | 0/2 / 1/2 | no / no | 3/3 / 7/7 |
| INFY.NS 2023-07-21 | -8.13% | company-specific | yes | 1/1 / 1/1 | yes / yes | 3/3 / 7/7 |
| BAJFINANCE.NS 2023-11-16 | +1.91% | company-specific | yes | 1/1 / 1/1 | yes / yes | 4/4 / 5/5 |
| PAYTM.NS 2023-12-07 | -18.66% | company-specific | yes | 0/0 / 0/0 | yes / yes | 2/2 / 2/2 |
| INFY.NS 2024-01-12 | +7.93% | mixed | no | 0/2 / 1/2 | yes ✗ / yes ✗ | 2/2 / 7/7 |
| WIPRO.NS 2024-01-15 | +6.26% | company-specific | yes | 0/0 / 0/0 | yes / yes | 2/2 / 2/2 |
| HDFCBANK.NS 2024-01-17 | -8.44% | company-specific | yes | 0/2 / 1/2 | yes / yes | 4/4 / 7/7 |
| DRREDDY.NS 2024-01-31 | +4.80% | company-specific | no | 0/1 / 1/1 | yes ✗ / no | 2/2 / 5/5 |
| PAYTM.NS 2024-02-01 | -19.99% | company-specific | yes | 1/1 / 1/1 | yes / yes | 5/5 / 7/7 |
| IIFL.NS 2024-03-05 | -19.99% | company-specific | yes | 1/1 / 1/1 | yes / yes | 3/3 / 7/7 |
| HDFCBANK.NS 2024-04-22 | -1.25% | company-specific | no | 0/1 / 1/1 | no / no | 4/4 / 8/8 |
| KOTAKBANK.NS 2024-04-25 | -10.87% | company-specific | yes | 1/1 / 1/1 | yes / yes | 5/5 / 7/7 |
| BAJFINANCE.NS 2024-04-26 | -7.73% | company-specific | yes | 0/0 / 0/0 | yes / yes | 2/2 / 3/3 |
| ICICIBANK.NS 2024-04-29 | +4.72% | company-specific | yes | 0/0 / 0/0 | yes / yes | 2/2 / 2/2 |
| HDFCBANK.NS 2024-06-04 | -5.66% | market-wide | no | 1/1 / 1/1 | no / no | 3/3 / 5/5 |
| ICICIBANK.NS 2024-06-04 | -7.63% | market-wide | no | 1/1 / 1/1 | no / no | 3/3 / 4/4 |
| ADANIENT.NS 2024-06-04 | -19.31% | company-specific | yes | 0/1 / 0/1 | yes / yes | 2/2 / 4/4 |
| WIPRO.NS 2024-07-22 | -9.22% | company-specific | yes | 0/0 / 0/0 | yes / yes | 2/2 / 3/3 |
| ADANIENT.NS 2024-11-21 | -22.61% | company-specific | yes | 1/1 / 1/1 | yes / yes | 3/3 / 9/9 |
| INFY.NS 2025-01-17 | -5.86% | company-specific | yes | 0/1 / 1/1 | yes / yes | 2/2 / 6/6 |
| KOTAKBANK.NS 2025-01-20 | +9.21% | company-specific | yes | 0/0 / 0/0 | yes / yes | 2/2 / 3/3 |
| DRREDDY.NS 2025-01-24 | -5.04% | company-specific | no | 0/1 / 0/1 | yes ✗ / no | 2/2 / 7/7 |

✗ marks an urgency decision that disagrees with the label.

</details>
<!-- results:end -->

## What the numbers say

### 1. Finding the drivers: the desk wins on 6 events and loses on none

The desk found an expected driver the baseline missed on Dr. Reddy's 2023-05-11, Infosys 2024-01-12, HDFC Bank 2024-01-17, Dr. Reddy's 2024-01-31, HDFC Bank 2024-04-22 and Infosys 2025-01-17.

The baseline usually reaches the right document: on HDFC Bank 2024-04-22, 4 of its 6 passages came from the Q4 FY24 results filing. But its one generic query ("results guidance regulatory action announcement") brings back cover letters and administrative pages. The desk's supervisor lists the filings published shortly before the event and writes one query per filing from its title and the kind of document. That pulls the pages with the numbers: margin, guidance, regional sales.

The ablation rules out "more evidence" as the explanation. The baseline with 16 passages found exactly the same 10 drivers as the baseline with 6.

### 2. Escalations: the threshold rule does most of the work

Both systems caught all 18 events that should be urgent. 13 of those are moves above 8%, which the threshold rule flags on its own. The useful comparison is the **12 events with moves of 8% or less**, where urgency depends on judgment: the desk was right on **11 of 12** and the baseline on **9 of 12**.

- **Baseline false alarms:** one is Infosys 2024-01-12, shared with the desk (next point). On the other two, Dr. Reddy's 2024-01-31 and 2025-01-24, the baseline found no recent filing passage that explained the move. It reported "no source explains the move" although the results filing explains it.
- **The desk's false alarm:** on Infosys 2024-01-12, its tone check read "revenues declined 1.0% YoY" as negative while the stock rose 7.9%, so it flagged a contradiction. The label says the results explain the rise through large deals and narrowed guidance. An analyst might still want to look at this one.
- **Right answer, wrong reason:** on Infosys 2025-01-17 both systems flagged urgent. The baseline did so because it found nothing, while the desk did so because the positive results contradict the fall, which is the label's reason.

### 3. Supported claims and number errors: not informative offline

All claims from all three systems were supported, with zero numerical errors. The offline model quotes sentences word for word and fills its templates with numbers Python computed, so it cannot produce an unsupported number. The desk's briefs say more (5.3 claims per brief against 2.9) while staying fully cited.

With a real LLM this metric becomes meaningful. The LLM can paraphrase loosely or do arithmetic, and the desk's critic is designed to catch exactly that. Note that the evaluation uses the same checker as the critic, so the desk is favoured on this metric by construction (see the caveats below).

### 4. Where the multi-agent desk does no better

- **Cause not in the corpus (6 events):** Paytm 2023-12-07, Wipro 2024-01-15 and 2024-07-22, Bajaj Finance 2024-04-26, ICICI Bank 2024-04-29 and Kotak 2025-01-20. Both systems did the same thing: they said no source explains the move and escalated. Neither invented a cause. On Wipro 2024-07-22 the only recent document is an unrelated AGM voting report, and both ignored it.
- **Adani 2023-02-02:** the Hindenburg report is 9 days old, outside the 7-day window the offline writer uses for drivers, and the immediate trigger (the FPO withdrawal) is not in the corpus. Both systems missed it.
- **Adani 2024-06-04 (election day):** the stock fell 19.3% against the Nifty's 5.9%. Python classifies that as company-specific, so neither system offered the market sell-off as a partial driver.
- **Second drivers:** neither system found Infosys's 3.2% sequential decline (2023-04-17), Dr. Reddy's gross margin (2023-05-11) or HDFC Bank's deposit growth (2024-01-17). The offline writer keeps at most 3 drivers and prefers sentences that match the query.
- **Dr. Reddy's 2025-01-24:** the desk cited "a QoQ decline of 2%" from the right filing, but not the Lenalidomide sentence. The label's phrases did not match, so it counts as a miss. Phrase matching is strict in both directions.

## Caveats

1. **No LLM was evaluated.** These numbers measure retrieval, orchestration, the urgency policy and an extractive writer. With a real model, results could move either way. Invented or miscalculated numbers become possible, which is where the critic should earn its place, and the baseline's model might reason its way past poor retrieval.
2. **The same person built the system and wrote the labels, with hindsight.** The offline writer's word lists and boilerplate filters were developed on the same 16 documents the evaluation uses. Two fixes were made after looking at outputs on these events: skipping financial-statement table rows, and treating SEBI procedural preambles as boilerplate. Both affect both systems equally, but this is still a risk of fitting the evaluation.
3. **The supported-claims metric favours the desk by construction.** The critic removes or marks exactly what the checker would flag. It is reported because the spec asks for it, but read it with that in mind.
4. **The sample is small:** 25 events and 23 expected drivers. A gap of 6 drivers is a signal, not a statistically tested result.
5. **The corpus is small and curated:** 16 documents. A real desk would search hundreds of filings, which makes retrieval harder and should widen the gap between generic and targeted queries.
6. **Times are from a laptop running offline**, so they reflect orchestration overhead only. With free OpenRouter models, latency is dominated by the API (seconds per call), and the 50-requests-a-day limit stretches a full comparison over several days.

## Reproduce

```bash
python scripts/run_eval.py --model offline --fresh                    # baseline and desk, about 20 s
python scripts/run_eval.py --model offline --systems baseline_k16     # the ablation
python scripts/report_eval.py                                         # refresh the tables above
```

Raw per-brief results, including every brief, are in `results/raw/offline.jsonl`; aggregates are in `results/metrics.json`.

## Running it with a real model

```bash
export OPENROUTER_API_KEY=...            # your key; never commit it
python scripts/run_eval.py --model z-ai/glm-5.3:free
python scripts/report_eval.py            # adds a second table for that model
```

One model ID is pinned, with no fallback, because `openrouter/free` picks models at random. A full comparison needs about 25 baseline calls plus up to 150 desk calls, so on the free tier (50 requests a day) rerun the same command daily. Results are appended one brief at a time, model responses are cached, and the run resumes where it stopped.
