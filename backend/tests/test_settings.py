import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import SecretStr

from app.core.config import (
    AuthMode,
    DatabaseConfig,
    Environment,
    SecurityConfig,
    Settings,
    settings,
)
from app.core.logging import get_logger
from app.main import validate_startup_security


def test_settings_coerce_release_debug_flag_to_false():
    settings = Settings(debug="release")
    assert settings.debug is False


def test_settings_coerce_debug_alias_to_true():
    settings = Settings(debug="debug")
    assert settings.debug is True


def test_production_jwt_rejects_development_secret():
    old_environment = settings.environment
    old_auth_mode = settings.auth_mode
    old_secret = settings.security.secret_key
    try:
        settings.environment = Environment.PRODUCTION
        settings.auth_mode = AuthMode.JWT
        settings.security.secret_key = SecretStr("dev-secret-change-in-production")
        with pytest.raises(RuntimeError, match="SECURITY_SECRET_KEY"):
            validate_startup_security()
        settings.security.secret_key = SecretStr("s" * 32)
        validate_startup_security()
    finally:
        settings.environment = old_environment
        settings.auth_mode = old_auth_mode
        settings.security.secret_key = old_secret


def test_every_settings_group_reads_the_env_file(tmp_path, monkeypatch):
    for name in ("SECURITY_RATE_LIMIT_REQUESTS", "REDIS_HOST", "S3_BUCKET", "CELERY_TIMEZONE"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".env").write_text(
        "SECURITY_RATE_LIMIT_REQUESTS=777\nREDIS_HOST=cache.internal\n"
        "S3_BUCKET=reports\nCELERY_TIMEZONE=Asia/Kolkata\n"
    )
    monkeypatch.chdir(tmp_path)
    settings = Settings()
    assert settings.security.rate_limit_requests == 777
    assert settings.redis.host == "cache.internal"
    assert settings.object_store.s3_bucket == "reports"
    assert settings.celery.timezone == "Asia/Kolkata"


def test_database_defaults_to_a_local_file(tmp_path, monkeypatch):
    for name in ("DATABASE_URL", "DB_URL", "DB_HOST"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    assert DatabaseConfig().async_url == "sqlite+aiosqlite:///./neural_analyst.db"
    monkeypatch.setenv("DB_HOST", "db.internal")
    assert "@db.internal:5432/neural_analyst" in DatabaseConfig().async_url
    monkeypatch.setenv("DATABASE_URL", "postgres://u:p@cloud:5432/app")
    assert DatabaseConfig().async_url == "postgresql+asyncpg://u:p@cloud:5432/app"


def test_provider_keys_in_the_env_file_reach_the_process(tmp_path):
    """LiteLLM looks for ANTHROPIC_API_KEY and friends in os.environ, not in our settings."""
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=from-file\nLLM_PLANNER=off\n")
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "LLM_PLANNER")}
    env["PYTHONPATH"] = str(Path(__file__).parents[1])
    code = "import app.core.config, os; print(os.environ['ANTHROPIC_API_KEY'], os.environ['LLM_PLANNER'])"
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert out.stdout.split() == ["from-file", "off"], out.stderr


def test_environment_overrides_the_env_file(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("SECURITY_RATE_LIMIT_REQUESTS=777\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SECURITY_RATE_LIMIT_REQUESTS", "55")
    assert SecurityConfig().rate_limit_requests == 55


@pytest.mark.parametrize("level, shown", [(logging.INFO, True), (logging.WARNING, False)])
def test_log_level_is_respected_and_the_caller_is_named(capsys, level, shown):
    logger = get_logger("tests.settings", level=level)
    logger.info("file loaded", rows=3)
    out = capsys.readouterr().out
    assert ("file loaded rows=3" in out) is shown
    if shown:
        assert "tests.settings:0" not in out
