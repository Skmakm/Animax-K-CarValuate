"""Unit tests for model_runtime failure modes: missing, corrupt, incomplete.

Each test restores the real artifact afterwards so the shared session-scoped
`client` fixture keeps a loaded model for the rest of the suite.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pytest

from app.core.config import get_settings
from app.services import model_runtime


@pytest.fixture(autouse=True)
def _restore_real_model():
    yield
    model_runtime.load_model(get_settings().ml_model_path)


def test_missing_artifact_reports_diagnostic(tmp_path: Path) -> None:
    model_runtime.load_model(str(tmp_path / "does-not-exist.joblib"))
    status = model_runtime.model_status()
    assert "not found" in status
    with pytest.raises(RuntimeError):
        model_runtime.get_artifact()


def test_corrupt_artifact_reports_diagnostic(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.joblib"
    corrupt.write_bytes(b"this is not a joblib file")
    model_runtime.load_model(str(corrupt))
    status = model_runtime.model_status()
    assert "failed to load" in status
    with pytest.raises(RuntimeError):
        model_runtime.get_artifact()


def test_incomplete_artifact_names_missing_keys(tmp_path: Path) -> None:
    incomplete = tmp_path / "incomplete.joblib"
    joblib.dump({"pipeline": "not really a pipeline"}, incomplete)
    model_runtime.load_model(str(incomplete))
    status = model_runtime.model_status()
    assert "missing keys" in status
    for key in ("pipeline_q10", "pipeline_q90", "feature_columns", "metadata"):
        assert key in status


def test_reload_of_real_artifact_is_ok() -> None:
    artifact_path = Path(get_settings().ml_model_path)
    if not artifact_path.exists():
        pytest.skip(f"real artifact not present at {artifact_path}")
    model_runtime.load_model(str(artifact_path))
    assert model_runtime.model_status() == "ok"
    assert model_runtime.get_artifact()["feature_columns"]
