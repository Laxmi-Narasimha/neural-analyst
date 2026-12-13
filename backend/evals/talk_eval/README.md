# Talk to Your Data: real-model eval

Measures how often a question typed the way users type it gets the **right number**, end to end:
upload → profile → `/api/v1/chat` → rule planner or LLM planner → validated plan → operators.

- `datasets.py`: four seeded datasets: retail orders, SaaS accounts, an HR export with abbreviated headers, and a daily P&L.
  The data ends in November 2026, so the run fixes the current date to 2026-11-24.
- `cases.py`: 53 questions with answers computed **independently in pandas**: filters, synonyms,
  relative dates, typos, Hinglish, rankings, comparisons, rates, counts, margins, shares, ratios,
  period-over-period (explicit, relative, year over year, in progress), drivers of change,
  follow-ups, privacy, prompt injection, and questions that must be declined.
- `scoring.py`: checks the number (or top group, or every group) against the expected value. A
  case passes only when the right value is in the answer. A case marked "decline" passes only
  when nothing is computed.

## Run

From `backend`, with `OPENAI_API_KEY` in `.env`:

```bash
.venv/Scripts/python.exe -m evals.talk_eval.run --models gpt-5.4-mini gpt-4.1-mini
```

Subset: `--only r_total_west s_enterprise_churn_rate`. Stability: `--repeat 3`.
Results are written to `evals/talk_eval/results/<timestamp>/` (git-ignored) as `report.json`
(every answer) and `summary.md`.

Run it after every change to the planner prompt, catalog, validator or chat flow, and before
changing `LLM_PLANNER_MODEL`. The offline tests in `tests/test_planner_value_binding.py` pin
each failure the eval has found so far, so they cannot come back without a test failing.
