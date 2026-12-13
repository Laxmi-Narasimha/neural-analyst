# Configuration

The backend reads environment variables and `backend/.env`; variables win. Start from
`backend/.env.example`. All settings are defined in `backend/app/core/config.py`.

## Language model

| Setting | Default | |
| --- | --- | --- |
| `LLM_MODEL` | `gpt-4o-mini` | Any [LiteLLM](https://docs.litellm.ai/docs/providers) model name, for example `ollama/llama3` |
| `LLM_PLANNER_MODEL` | same as `LLM_MODEL` | Model that plans questions. The accuracy evaluation was run with `gpt-5.4-mini` |
| `LLM_PLANNER` | `auto` | `off` answers with the rule planner only |
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `MISTRAL_API_KEY` | none | Key for the provider you chose |
| `NARRATOR_MODE` | `deterministic` | `llm` lets a model rewrite the Data Speaks summary |

## Database and files

| Setting | Default | |
| --- | --- | --- |
| `DATABASE_URL` | SQLite file `./neural_analyst.db` | Use PostgreSQL for more than one user |
| `DB_AUTO_CREATE_TABLES` | `false` | Tables are always created in development. Elsewhere run `alembic upgrade head` |
| `UPLOAD_DIRECTORY`, `ARTIFACT_DIRECTORY`, `MODEL_REGISTRY_PATH` | `./uploads`, `./artifacts`, `./model_registry` | |
| `MAX_UPLOAD_SIZE_MB` | `1024` | |
| `STORAGE_BACKEND` | `local` | `s3` stores uploads and results in a bucket |
| `S3_BUCKET`, `S3_REGION`, `S3_ENDPOINT_URL`, `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY` | none | For `STORAGE_BACKEND=s3`. The endpoint is only needed for S3-compatible services such as MinIO |

## Access

| Setting | Default | |
| --- | --- | --- |
| `ENVIRONMENT` | `development` | `production` refuses to start without `AUTH_MODE=jwt` and a strong secret |
| `AUTH_MODE` | `local` | `local` has no sign-in and gives every request full access. `jwt` adds accounts |
| `SECURITY_SECRET_KEY` | development value | Signs tokens. At least 32 random characters |
| `SECURITY_ACCESS_TOKEN_EXPIRE_MINUTES` | `30` | |
| `SECURITY_CORS_ORIGINS` | localhost 3000 and 3002 | JSON list, for example `["https://app.example.com"]` |
| `SECURITY_RATE_LIMIT_REQUESTS` | `100` | Requests per `SECURITY_RATE_LIMIT_PERIOD` (60 seconds) |
| `REGISTRATION_INVITE_CODE` | none | When set, sign-up asks for it |

## Saved database connections

| Setting | Default | |
| --- | --- | --- |
| `CONNECTIONS_ENCRYPTION_KEY` | `SECURITY_SECRET_KEY` | Passphrase that encrypts stored passwords. Changing it makes saved passwords unreadable |
| `CONNECTIONS_ALLOW_PRIVATE_HOSTS` | `false` | With `AUTH_MODE=jwt`, allow databases on a private network |
| `CONNECTIONS_SQLITE_ROOT` | none | With `AUTH_MODE=jwt`, the only folder SQLite files may be opened from |

## Background jobs

| Setting | Default | |
| --- | --- | --- |
| `JOB_EXECUTOR` | `local` | `celery` runs jobs in separate workers |
| `CELERY_BROKER_URL`, `CELERY_RESULT_BACKEND` | Redis on localhost | |
| `ML_MAX_SCORING_ROWS` | `500000` | Larger files are refused for scoring |

## Logging

`LOG_LEVEL` is `INFO` by default. `LOG_FORMAT=json` writes one JSON object per line.

## Web app

`NEXT_PUBLIC_API_URL` is the address of the API including `/api/v1`. It is read at build time.
