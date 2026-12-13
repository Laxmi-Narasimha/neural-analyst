# Architecture

The web app is a Next.js client for a FastAPI service. Everything that produces a number runs in
the service.

```mermaid
flowchart TB
    UI[Next.js app] --> API[FastAPI routes]
    API --> PLAN[Planning]
    PLAN --> LLM[(Language model)]
    API --> EXEC[Compute executor]
    EXEC --> OPS[Operators]
    OPS --> DATA[(Uploaded files)]
    EXEC --> ART[(Artifacts)]
    API --> DB[(SQLite or PostgreSQL)]
```

## Uploading a file

`app/services/data_ingestion.py` detects the format and `dataset_processing.py` profiles the file
as a background job: column types, missing values, distinct values, ranges, and whether a column
looks like an identifier or personal data. That profile is what planning works from. It also
provides the starter questions shown in the chat.

Uploads can be CSV, TSV, JSON, Parquet, XLSX or XLS. Each transformation of a dataset is stored as
a new version, and results record which version they came from.

## Answering a question

1. **Scope.** `app/services/chat_scope.py` reads filters and dates out of the message ("West
   only", "last month", "Q1 FY2026") and binds them to real columns and values. An ambiguous
   filter becomes a question to the user.
2. **Plan.** `app/api/routes/chat.py` tries its rules first. If none match,
   `app/planning/llm_planner.py` asks the model to choose operators and parameters from
   `catalog.py`. The prompt holds the schema with a few example values per column; columns flagged
   as personal data are listed without examples.
3. **Validate.** `app/planning/validator.py` resolves column names, checks types and allowed
   values, and matches filter values against the data. Errors go back to the model once. If the
   second plan is invalid too, the user is asked to rephrase.
4. **Compute.** `app/compute/executor.py` runs each operator. Operators are functions in
   `app/compute/operators/` that take a table and parameters and return artifacts and a summary.
   For files too large to load, `app/services/chat_disk.py` does the same aggregations in batches
   with DuckDB.
5. **Answer.** Templates in `chat.py` turn the summary into text. The artifacts stay available
   through the answer's "Inspect supporting tables" links.

Results are cached by operator, parameters and dataset version, so a repeated question is not
recomputed.

## Training and scoring

`app/ml/training_run.py` is the single entry point used by chat, the API and background jobs.

- Columns that give away the target are excluded before training and listed in the answer.
- With a usable date column the split is by time: train on older rows, test on newer ones.
- Preprocessing is part of the scikit-learn pipeline, so it is refitted inside every
  cross-validation fold.
- The metric, the decision cut-off and the calibration are chosen on training folds. The held-out
  rows are scored once.
- Every run includes a naive baseline. If the best model doesn't clearly beat it, the answer says
  so.

The saved model contains its preprocessing, the expected schema and a profile of the training
inputs. Scoring a new file compares that profile with the new data and warns when a column has
drifted.

## Isolation between users

- Each user has a separate model registry and can only load their own datasets and artifacts.
  Requests for someone else's return 404.
- SQL written by users is limited to a single `SELECT` and runs in a DuckDB connection that cannot
  open files (`app/services/dataset_sql.py`).
- Saved database connections can't reach the app's own database. On a shared server they can't
  reach private network addresses either (`app/services/connection_policy.py`).

`tests/test_tenant_isolation.py` covers these rules.

## Document readiness

`app/agents/data_adequacy/` and the `/api/v1/quality` endpoints score whether a set of documents is
good enough to build an assistant on. It is separate from the rest of the app, has no screen in
the web app, and needs OpenAI and Pinecone keys.
