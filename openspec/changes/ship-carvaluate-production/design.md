## Context

The full audit (2026-10-27) verified: the platform code is complete (`build-production-carvaluate`, 74/74 tasks), but the repo has zero commits, no remote, and two workflow flaws — (1) `backend/Dockerfile:41` copies `ml/models` from the build context while `.gitignore:28` excludes `ml/models/*`, so fresh-checkout builds produce images whose `/api/v1/ready` returns 503 "Model artifact not found"; (2) the CI docker job's smoke test hits `/api/v1/health` (liveness, never checks dependencies per `backend/app/api/v1/health.py:19`) and the `ml` job's trained artifact never reaches the `docker` job (no `actions/upload-artifact`). Additionally, `deploy.yml` runs `backend-image` and `migrate` in parallel with no ordering, and has no post-deploy verification. Constraints: application code, model, and dataset are frozen; Python tooling goes through `uv`; the artifact stays untracked in git.

## Goals / Non-Goals

**Goals:**
- Full source committed on `main` with a GitHub remote; CI green on first push.
- Every CI/production image provably contains the trained model artifact.
- CI fails on a model-less or unready image (readiness-based gate, not liveness).
- Ordered production deploys (migrate before rollout) with a post-deploy smoke check.

**Non-Goals:**
- Any change to app code, model, dataset, schemas, or frontend behavior.
- Committing the model artifact to git (stays gitignored; reaches images via CI artifact passing).
- Redis-backed rate limiting, security headers, monitoring, or real-market data (deferred hardening).
- Multi-environment staging infrastructure.

## Decisions

- **D1: Pass the trained artifact between CI jobs via `actions/upload-artifact`@v4 / `download-artifact`@v4.**
  Alternatives: (a) train inside the Docker build — hermetic but ~minutes added to every image build and duplicates training in deploy.yml too; (b) commit the artifact via Git LFS — repo bloat and merge friction on every retrain; (c) download-from-release — needs a release flow that doesn't exist. Artifact passing is the smallest change, trains exactly once per CI run, and works identically in ci.yml and deploy.yml (workflow-level artifact sharing is not possible across workflows, so deploy.yml retrains via the existing `ml` steps before building).
- **D2: Smoke gate = `/api/v1/ready` expecting 200 + `model: ok`, plus one authenticated `POST /api/v1/valuations` call (register a throwaway user, expect 200 with numeric price).**
  Liveness alone is proven insufficient (B2). A real valuation exercises model → preprocess → pipeline end-to-end inside the built image.
- **D3: Deploy ordering — make `migrate` a `needs:` dependency of `backend-image` push.**
  Migration is additive-only (repo convention), so migrate-first is always safe for old + new images. Alternative (deploy-then-migrate) risks a new image hitting missing columns.
- **D4: Post-deploy smoke job in deploy.yml (readiness + valuation against the deployed URL, gated on a `API_BASE_URL` secret/env) — non-blocking on first rollout, fails loudly.**
  Keeps the first ship simple while making regressions visible.
- **D5: Initial commit contains working tree as-is, relying on the existing `.gitignore` (verified: excludes `.env`, `.venv`, `node_modules`, `ml/models/*` except `.gitkeep`).**
  Verify with `git status --short` before committing; `backend/.env` must not appear. Git identity: repo-local `user.name`/`user.email` if global is unset.

## Risks / Trade-offs

- [Artifact upload adds ~MB-scale transfer per CI run] → acceptable; joblib artifact is small (single XGB pipeline bundle).
- [deploy.yml retraining adds CI minutes on every main push] → reuse the existing quality-gated train step; skip only if a changed-paths filter shows `ml/` and `backend/app/ml_transformers.py` untouched, falling back to the tracked `.gitkeep`-only directory otherwise.
- [Cross-job artifact name drift] → single workflow-level env var `MODEL_ARTIFACT_NAME` used by upload/download steps.
- [User-managed prerequisites (GitHub repo, secrets, Postgres, Vercel) may not exist when implementation starts] → Phase 2 tasks are split so workflow edits land before external provisioning; deploy smoke degrades gracefully when secrets are absent (mirrors the existing `HAS_DB` gating pattern in deploy.yml).

## Migration Plan

1. Phase 0: verify `make check` locally → initial commit → push → CI green (validates the workflows as they exist today).
2. Phase 1: land ci.yml/deploy.yml edits on a branch → PR → CI must pass its own new readiness gate (self-verifying).
3. Phase 2: provision secrets/remote infra → merge to main → first production deploy + smoke → rollback drill per README runbook if needed.
Rollback: workflow changes revert cleanly via git revert; no data or schema changes are involved.

## Open Questions

- Exact GitHub remote URL / owner (needed at Phase 0 push time).
- Whether a free CI-minute budget matters (affects D4's changed-paths filter priority) — assumed not critical.
- Production hosts: preferred container platform (Render/Railway/Fly) for `API_BASE_URL` — README leaves this open.
