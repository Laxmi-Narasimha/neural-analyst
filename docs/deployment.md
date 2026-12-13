# Deployment

## Docker Compose

```bash
docker compose up --build
```

This starts PostgreSQL, Redis, the API and the web app, and applies database migrations. The app is
at http://localhost:3000 and the API reference at http://localhost:8000/docs. Both ports accept
connections from your own machine only, because this setup has no sign-in.

Add provider keys to `backend/.env`; Compose passes them to the containers.

| Add | For |
| --- | --- |
| `-f docker-compose.yml -f docker-compose.celery.yml` | A Celery worker for background jobs |
| `-f docker-compose.yml -f docker-compose.minio.yml` | S3-compatible storage with MinIO |

`scripts/self_host.sh --celery --minio --detach` does the same, as does `scripts\self_host.ps1`
with `-Celery -Minio -Detach`.

## A public server

Set at least these on the API:

```
ENVIRONMENT=production
AUTH_MODE=jwt
SECURITY_SECRET_KEY=<at least 32 random characters>
SECURITY_CORS_ORIGINS=["https://app.example.com"]
DATABASE_URL=postgresql://user:password@host:5432/dbname
CONNECTIONS_ENCRYPTION_KEY=<another random value>
```

Build the web app with `NEXT_PUBLIC_API_URL=https://api.example.com/api/v1` and put both behind
HTTPS. `GET /health` is the health check.

Uploads, results and trained models are written to disk. Mount a volume for them, or set
`STORAGE_BACKEND=s3` for uploads and results. With more than one API instance, use S3 storage and
`JOB_EXECUTOR=celery`.

`render.yaml` is a [Render](https://render.com/docs/blueprint-spec) blueprint for the API and its
database. The web app can be deployed anywhere that runs Next.js; its root directory is `frontend`.

## Migrations

The container runs them on start when `DB_MIGRATE_ON_STARTUP=true`. By hand, from `backend`:

```bash
alembic upgrade head
alembic revision --autogenerate -m "describe the change"
```

## Subscription plans

`DEPLOYMENT_MODE=saas` turns on usage limits per plan. Stripe billing needs `STRIPE_SECRET_KEY`,
`STRIPE_WEBHOOK_SECRET`, `STRIPE_PRICE_PRO`, `STRIPE_PRICE_ENTERPRISE` and `FRONTEND_URL`, with the
webhook sent to `/api/v1/billing/webhook`.
