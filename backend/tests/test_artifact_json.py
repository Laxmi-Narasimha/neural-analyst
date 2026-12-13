"""Artifacts are read by the browser, so they must be strict JSON."""

import json
from datetime import datetime
from pathlib import Path

import numpy as np

from app.compute.artifacts import ArtifactStore


def _reject(constant):
    raise AssertionError(f"{constant} is not valid JSON")


def test_a_chart_with_missing_values_is_stored_as_valid_json(tmp_path):
    ref = ArtifactStore(base_dir=tmp_path).write_chart(
        name="Umsätze",
        spec={
            "data": [{"x": [datetime(2026, 1, 31)], "y": np.array([1.5, np.nan, np.inf])}],
            "total": np.float64("nan"),
            "rows": np.int64(3),
        },
    )

    text = Path(ref.storage_path).read_text(encoding="utf-8")
    stored = json.loads(text, parse_constant=_reject)
    assert stored["name"] == "Umsätze"
    assert stored["spec"] == {
        "data": [{"x": ["2026-01-31T00:00:00"], "y": [1.5, None, None]}],
        "total": None,
        "rows": 3,
    }
