# Neural Analyst

[![CI](https://github.com/Laxmi-Narasimha/neural-analyst/actions/workflows/ci.yml/badge.svg)](https://github.com/Laxmi-Narasimha/neural-analyst/actions/workflows/ci.yml)

Ask questions about a CSV, Excel or Parquet file in plain English and get answers you can check.

A language model turns the question into a plan. The plan is validated against the columns and
values in your file, then ordinary Python and SQL compute the result. The model never writes a
number into an answer, and every answer links to the table it came from.

![A question about a drop in sales, answered with the region that explains it](docs/images/drivers.png)

## Quick start

You need Python 3.11 or 3.12 and Node 20.9 or newer.

```bash
git clone https://github.com/Laxmi-Narasimha/neural-analyst.git
cd neural-analyst
make setup
make demo
```

On Windows:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
cd backend
.\.venv\Scripts\python.exe -m demo serve
```

This loads three sample datasets, trains a churn model and serves the app at
http://localhost:3002/app/datasets. [docs/demo.md](docs/demo.md) lists questions to try.

Common questions work without an API key. For free-form ones, put `OPENAI_API_KEY` (or another
provider's key) in `backend/.env`; see [docs/configuration.md](docs/configuration.md).

## What you can ask

| Question | What happens |
| --- | --- |
| `total sales by region` | Totals, counts, averages and medians, with filters and groupings |
| `return rate by category` | Finds the matching column and value (`Returned = Yes`) and shows the counts behind each rate |
| `margin % by category` | A ratio of totals, not an average of per-row ratios |
| `why did sales drop in Q3 2025 compared with Q2 2025?` | Compares the two periods across every suitable column and leads with where the change is concentrated |
| `predict churned` | Trains and compares models, then reports held-out results against a naive baseline |
| `score this file with my churn model` | Scores every row and checks the inputs for drift since training |

Follow-ups keep their context: after `monthly sales for West`, ask `what about East?`.
Fiscal years, 4-4-5 retail calendars and multi-sheet workbooks are covered in
[docs/asking-questions.md](docs/asking-questions.md).

## How it works

```mermaid
flowchart LR
    Q[Question] --> R{Rule planner}
    R -- recognised --> X[Operators]
    R -- not recognised --> L[Language model] --> V[Validator] --> X
    X --> A[Saved tables, charts, models]
    A --> T[Answer]
```

- The rule planner handles common phrasings without calling a model.
- For everything else the model returns a JSON plan. It sees column names, types and example
  values, but no results, and no example values from columns that look personal.
- The validator rejects plans that name unknown columns, use the wrong types or filter on values
  that don't exist. A rejected plan is repaired once; after that the app asks what you meant.
- Operators use pandas, DuckDB and scikit-learn. Large files are aggregated on disk.
- Answers are filled-in templates that state the filters applied and the rows matched.

[docs/architecture.md](docs/architecture.md) follows a question through the code.

## Is it accurate?

Two checks compare the app's answers with values computed separately in pandas:

- `python -m demo check` asks the ten demo questions and verifies each number. The questions that
  need no language model also run in CI.
- [`backend/evals/talk_eval`](backend/evals/talk_eval) asks 53 questions with typos, relative
  dates, vague wording and things it should refuse. The last run, on 14 December 2026 with
  `gpt-5.4-mini`, passed all 53.

The evaluation datasets are synthetic, and the prompts were tuned against these questions, so
expect lower accuracy on data it has never seen.

## Project layout

```
backend/
  app/planning/    question -> validated plan
  app/compute/     the operators that compute every result
  app/ml/          training, evaluation, drift, scoring
  app/services/    uploads, large files, SQL safety, storage, auth
  app/api/         HTTP routes
  demo/            sample data and the scripted check
  evals/           accuracy evaluation
  tests/
frontend/          Next.js app
docs/
```

## Development

```bash
make dev     # API on :8000, web app on :3000
make test    # backend tests
```

On Windows use `scripts\dev.ps1` and `.\.venv\Scripts\python.exe -m pytest` from `backend`.
CI runs the linters, the test suite, the demo check, the frontend build and a Docker smoke test.

To run everything in containers with PostgreSQL:

```bash
docker compose up --build
```

See [docs/deployment.md](docs/deployment.md) before putting it on a public server. `.agents/skills`
contains a small command-line client that lets coding agents query a running instance.

## Limitations

- Batch scoring stops at 500,000 rows.
- Drivers of change show where a difference is concentrated. They don't prove what caused it.
- Forecasts and sentiment use simple models unless the packages in
  `backend/requirements.optional.txt` are installed.

## License

[MIT](LICENSE)
