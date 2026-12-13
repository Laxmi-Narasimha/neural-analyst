"""The migrations build the schema the models describe."""

import os
import subprocess
import sys
from pathlib import Path

BACKEND = Path(__file__).parents[1]


def _alembic(url: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "alembic", *args],
        cwd=BACKEND,
        env={**os.environ, "DATABASE_URL": url},
        capture_output=True,
        text=True,
    )


def test_migrations_match_the_models(tmp_path):
    url = f"sqlite+aiosqlite:///{(tmp_path / 'app.db').as_posix()}"
    for args in (["upgrade", "head"], ["check"], ["downgrade", "base"], ["upgrade", "head"]):
        result = _alembic(url, *args)
        assert result.returncode == 0, f"alembic {' '.join(args)}\n{result.stderr[-2000:]}"
