## ADDED Requirements

### Requirement: Source of truth on committed main branch
The repository SHALL track all working source (backend, frontend, ml, workflows, docs, tooling) on the `main` branch with git history, and SHALL NOT track secrets, virtual environments, node modules, or generated model artifacts (`ml/models/*` except `.gitkeep`).

#### Scenario: Initial commit excludes ignored paths
- **WHEN** the initial commit is created from the working tree and `git status --short` is inspected beforehand
- **THEN** `backend/.env`, `backend/.venv/`, `frontend/node_modules/`, and `ml/models/latest.joblib` do not appear in the commit, while `backend/.env.example`, `ml/models/.gitkeep`, and `ml/data/cars.csv` do.

#### Scenario: Working tree is clean after commit
- **WHEN** `git status` is run after the initial commit and push
- **THEN** the working tree is clean (no untracked project files) and `git log --oneline` shows at least one commit on `main`.

### Requirement: Remote and CI wiring
The `main` branch SHALL be pushed to a GitHub remote, and the existing CI workflow SHALL execute and pass on that push.

#### Scenario: CI runs on first push
- **WHEN** `main` is pushed to the GitHub remote for the first time
- **THEN** the `CI` workflow (`.github/workflows/ci.yml`) runs and all jobs (backend, frontend, ml, docker) complete successfully.
