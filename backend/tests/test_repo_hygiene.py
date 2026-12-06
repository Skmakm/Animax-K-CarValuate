"""Repository hygiene tests: ignore rules, legacy isolation, documented toolchain.

These fail CI when the repository layout drifts back to the state that failed
the 2026-12-06 release-readiness review: a ``.gitignore`` with unresolved merge
conflict markers, the superseded Streamlit prototype at the repo root, and a
README whose prerequisites disagree with the pipeline.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
GITIGNORE = REPO_ROOT / ".gitignore"
CONFLICT_MARKER = re.compile(r"^(<<<<<<<|=======|>>>>>>>)")

IGNORED_PATHS = [
    "ml/models/latest.joblib",
    "backend/.env",
    "frontend/node_modules/x",
    "backend/.venv/bin/python",
    "backend/carvaluate.local.db",
    "users.json",
    "backend/.coverage",
]
NOT_IGNORED_PATHS = [
    "backend/.env.example",
    "ml/models/.gitkeep",
    "frontend/.env.example",
]

LEGACY_FILES = [
    "app.py",
    "auth.py",
    "LinearRegressionModel.pkl",
    "Cars.csv",
    "Quikr_car.csv",
    "requirements.txt",
    "Car Price Predictor.ipynb",
    "assets/logo.png",
]
BUILD_FILES = [
    "backend/Dockerfile",
    "docker-compose.yml",
    "Makefile",
    ".github/workflows/ci.yml",
    ".github/workflows/deploy.yml",
]


def _check_ignore(*paths: str) -> set[str]:
    """Return the subset of ``paths`` that git reports as ignored."""
    result = subprocess.run(  # noqa: S603
        ["git", "check-ignore", "--no-index", *paths],  # noqa: S607
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return set(result.stdout.split())


def test_gitignore_has_no_conflict_markers() -> None:
    lines = GITIGNORE.read_text(encoding="utf-8").splitlines()
    offending = [line for line in lines if CONFLICT_MARKER.match(line)]
    assert offending == [], f"merge-conflict markers in .gitignore: {offending}"


def test_gitignore_still_ignores_generated_and_secret_paths() -> None:
    assert _check_ignore(*IGNORED_PATHS) == set(IGNORED_PATHS)


def test_gitignore_keeps_example_files_tracked() -> None:
    assert _check_ignore(*NOT_IGNORED_PATHS) == set()


def test_legacy_files_live_under_legacy_dir() -> None:
    at_root = [name for name in LEGACY_FILES if (REPO_ROOT / name).exists()]
    assert at_root == [], f"legacy files still at repo root: {at_root}"
    missing = [name for name in LEGACY_FILES if not (REPO_ROOT / "legacy" / name).exists()]
    assert missing == [], f"legacy files missing from legacy/: {missing}"


def test_legacy_readme_warns_about_password_storage() -> None:
    readme = (REPO_ROOT / "legacy" / "README.md").read_text(encoding="utf-8")
    assert "unmaintained" in readme.lower()
    assert "sha-256" in readme.lower()


def test_build_tooling_does_not_reference_legacy_dir() -> None:
    referencing = [
        name for name in BUILD_FILES if "legacy/" in (REPO_ROOT / name).read_text(encoding="utf-8")
    ]
    assert referencing == [], f"build files reference legacy/: {referencing}"


def test_readme_python_version_matches_ci() -> None:
    ci = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    ci_versions = set(re.findall(r'python-version:\s*"(\d+\.\d+)"', ci))
    assert len(ci_versions) == 1, f"CI pins several Python versions: {ci_versions}"
    (ci_version,) = ci_versions
    readme_versions = set(re.findall(r"Python (\d+\.\d+)", readme))
    assert ci_version in readme_versions, (
        f"README documents Python {readme_versions or 'none'}; CI uses {ci_version}"
    )
