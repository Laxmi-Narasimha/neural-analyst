"""Shared fixtures and a test environment that never touches real services or local data."""

import os
import tempfile

# Set before any app module reads its settings: environment variables win over .env, so a
# developer's real key is never used. Planner tests script a fake model; accuracy with a real
# model is measured by evals/talk_eval.
os.environ.setdefault("LLM_PLANNER", "off")
os.environ["OPENAI_API_KEY"] = ""
os.environ["LLM_MODEL"] = "ollama/offline-test-model"
os.environ.pop("LLM_PLANNER_MODEL", None)
os.environ["MODEL_REGISTRY_PATH"] = tempfile.mkdtemp(prefix="na-test-registry-")

import httpx  # noqa: E402
import pytest  # noqa: E402
import pytest_asyncio  # noqa: E402


@pytest_asyncio.fixture
async def db_session(tmp_path):
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

    from app.models.database import Base

    engine = create_async_engine(f"sqlite+aiosqlite:///{(tmp_path / 'test.db').as_posix()}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        yield session
    await engine.dispose()


@pytest_asyncio.fixture(scope="module")
async def talk_client(tmp_path_factory):
    """A signed-in client on an empty workspace, shared by the tests of one module."""
    from app.core.config import AuthMode, settings
    from app.main import create_application
    from app.services.database import db_manager

    base = tmp_path_factory.mktemp("talk_to_data_flow")
    db_file = base / "test.db"
    uploads_dir = base / "uploads"
    artifacts_dir = base / "artifacts"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    old_db_url = settings.database.url
    old_upload_dir = settings.upload_directory
    old_artifact_dir = settings.artifact_directory
    old_auth_mode = settings.auth_mode

    try:
        settings.database.url = f"sqlite+aiosqlite:///{db_file.as_posix()}"
        settings.upload_directory = uploads_dir
        settings.artifact_directory = artifacts_dir
        settings.auth_mode = AuthMode.JWT

        await db_manager.close()

        app = create_application()
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=True)

        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                email = "talk-flow@example.com"
                password = "Str0ngPassw0rd!"

                r = await client.post(
                    "/api/v1/auth/register",
                    json={
                        "email": email,
                        "password": password,
                        "role": "analyst",
                        "full_name": "Talk Flow Tester",
                    },
                )
                assert r.status_code in {200, 201, 400}

                login = await client.post(
                    "/api/v1/auth/login", json={"email": email, "password": password}
                )
                assert login.status_code == 200, login.text
                token = login.json()["access_token"]
                headers = {"Authorization": f"Bearer {token}"}

                yield client, headers
    finally:
        await db_manager.close()
        settings.database.url = old_db_url
        settings.upload_directory = old_upload_dir
        settings.artifact_directory = old_artifact_dir
        settings.auth_mode = old_auth_mode


@pytest_asyncio.fixture()
async def two_users(tmp_path, monkeypatch):
    """A client and the auth headers of two separate accounts."""
    from app.core.config import AuthMode, settings
    from app.main import create_application
    from app.services.database import db_manager

    (tmp_path / "uploads").mkdir()
    (tmp_path / "artifacts").mkdir()
    monkeypatch.setattr(
        settings.database, "url", f"sqlite+aiosqlite:///{(tmp_path / 'test.db').as_posix()}"
    )
    monkeypatch.setattr(settings, "upload_directory", tmp_path / "uploads")
    monkeypatch.setattr(settings, "artifact_directory", tmp_path / "artifacts")
    monkeypatch.setattr(settings, "auth_mode", AuthMode.JWT)
    monkeypatch.setattr(settings.security, "rate_limit_requests", 10_000)
    await db_manager.close()
    app = create_application()
    try:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                users = []
                for name in ("ana", "ben"):
                    creds = {"email": f"{name}@example.com", "password": "Str0ngPassw0rd!"}
                    await client.post(
                        "/api/v1/auth/register",
                        json={**creds, "role": "analyst", "full_name": name},
                    )
                    login = await client.post("/api/v1/auth/login", json=creds)
                    users.append({"Authorization": f"Bearer {login.json()['access_token']}"})
                yield client, users
    finally:
        await db_manager.close()


@pytest.fixture(autouse=True)
def _reset_rate_limits():
    """Rate-limit counters are process-wide; without this, tests fail depending on their order."""
    from app.core.config import settings
    from app.main import RateLimitMiddleware

    settings.security.rate_limit_requests = max(int(settings.security.rate_limit_requests), 10_000)
    RateLimitMiddleware._requests.clear()
    yield
    RateLimitMiddleware._requests.clear()
