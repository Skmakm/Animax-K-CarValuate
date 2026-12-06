## ADDED Requirements

### Requirement: Ignore rules are conflict-free and complete
The repository `.gitignore` SHALL contain no merge-conflict markers and a test SHALL verify it. The rewritten ruleset SHALL keep ignoring every path class the current file ignores (Python caches and virtualenvs, databases, Node modules and build output, `.env` files except `.env.example`, ML artifacts except `.gitkeep`, editor and OS files).

#### Scenario: No conflict markers
- **WHEN** `.gitignore` is read
- **THEN** it contains no line starting with `<<<<<<<`, `=======`, or `>>>>>>>`.

#### Scenario: Existing ignore behaviour is preserved
- **WHEN** a representative ignored path (for example `ml/models/latest.joblib`, `backend/.env`, `frontend/node_modules/x`, `backend/.venv/bin/python`, `backend/carvaluate.local.db`) is checked with `git check-ignore`
- **THEN** each path is reported as ignored, while `backend/.env.example` and `ml/models/.gitkeep` are not.

### Requirement: Legacy prototype is isolated and labelled
The superseded Streamlit application and its assets (`app.py`, `auth.py`, `LinearRegressionModel.pkl`, `Cars.csv`, `Quikr_car.csv`, `requirements.txt`, `Car Price Predictor.ipynb`, `assets/logo.png`) SHALL live under `legacy/` and SHALL NOT sit at the repository root. A `legacy/README.md` SHALL state that the code is unmaintained, is not part of the CarValuate platform, and stores passwords with unsalted SHA-256.

#### Scenario: Root contains only the current platform
- **WHEN** the repository root is listed
- **THEN** none of the legacy filenames appear, and each exists under `legacy/`.

#### Scenario: Legacy code is not wired into the platform
- **WHEN** the backend Dockerfile, CI workflows, `Makefile`, and docker-compose are inspected
- **THEN** none of them reference a file under `legacy/`.

### Requirement: Documented toolchain versions match the pipeline
The root README SHALL state the Python and Node versions actually used by CI and the backend image.

#### Scenario: README matches CI configuration
- **WHEN** the README prerequisites are compared with `.github/workflows/ci.yml` and `backend/Dockerfile`
- **THEN** the documented Python major.minor version equals the version used in CI and the image.
