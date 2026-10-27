"""Model runtime: loads the valuation artifact once and exposes engine state."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import joblib

from app.core.logging import get_logger

logger = get_logger(__name__)

_lock = threading.Lock()
_artifact: dict[str, Any] | None = None
_load_error: str | None = None


def load_model(model_path: str) -> None:
    """Load the joblib artifact; safe to call multiple times (last call wins)."""
    global _artifact, _load_error
    with _lock:
        path = Path(model_path)
        if not path.exists():
            _artifact = None
            _load_error = f"Model artifact not found at {path}"
            logger.error("model_load_failed", reason=_load_error)
            return
        try:
            artifact = joblib.load(path)  # noqa: S301
        except Exception as exc:
            _artifact = None
            _load_error = f"Model artifact failed to load: {exc}"
            logger.exception("model_load_failed", path=str(path))
            return
        required = {"pipeline", "pipeline_q10", "pipeline_q90", "feature_columns", "metadata"}
        missing = required - set(artifact)
        if missing:
            _artifact = None
            _load_error = f"Model artifact missing keys: {sorted(missing)}"
            logger.error("model_load_failed", reason=_load_error)
            return
        _artifact = artifact
        _load_error = None
        logger.info(
            "model_loaded",
            path=str(path),
            version=artifact["metadata"].get("version"),
        )


def get_artifact() -> dict[str, Any]:
    """Return the loaded artifact or raise RuntimeError."""
    if _artifact is None:
        raise RuntimeError(_load_error or "Model not loaded")
    return _artifact


def model_status() -> str:
    """Return 'ok' or the failure reason (for /ready)."""
    if _artifact is None:
        return _load_error or "model not loaded"
    return "ok"
