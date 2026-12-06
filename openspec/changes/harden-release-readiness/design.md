## Context

All local gates pass, but GitHub's last `CI` and `Deploy` runs on `main` (2026-11-13) failed for three independent reasons: `pip-audit` flags `certifi` 2026.7.22 (PYSEC-2026-4320, fixed in 2026.10.18); the frontend job's vitest workers fail to start on the runner ("Cannot read properties of undefined (reading 'bind')") while the same suite passes locally on Node 26; and `vercel pull` is invoked with an empty `VERCEL_TOKEN`. Because the frontend and backend jobs fail, `npm audit`, the build, and the docker smoke job never run, so the pipeline's advertised guarantees are currently unenforced.

Alongside the pipeline, the review found: a `.gitignore` with unresolved merge-conflict markers; the old Streamlit prototype at the root (its `auth.py` stores unsalted SHA-256 password hashes in `users.json`); logout implemented only client-side; rate limits hardcoded in decorators with the `auth_rate_limit` / `valuation_rate_limit` settings unused and the client key taken from the direct peer (all clients share one bucket behind a proxy); refresh-token rotation without a row lock; and a test suite that always runs on SQLite because `conftest.py` overwrites `DATABASE_URL`.

Constraints: the model artifact must not be invalidated (no changes to `backend/app/ml_transformers.py`), API changes must be additive, and the default behaviour of existing endpoints must stay the same.

## Goals / Non-Goals

**Goals:**

- `CI` and `Deploy` complete successfully on `main` once secrets are configured.
- No vulnerable pinned dependency in `backend/uv.lock`.
- Repository root presents only the current platform; ignore rules are clean.
- Logout invalidates refresh tokens server-side.
- Rate limits configurable and keyed correctly behind a reverse proxy.
- Refresh-token rotation safe under concurrency.
- Backend tests run on PostgreSQL in CI.

**Non-Goals:**

- Real-market training data, currency changes, or any model retraining.
- Shared (Redis) rate-limit storage, security headers, monitoring.
- Changing frontend token-storage strategy (refresh token in `localStorage`).
- Archiving the earlier OpenSpec changes.

## Decisions

### 1. Diagnose the vitest failure on CI before changing the Node version
The cause is not confirmed. The log shows the runner forcing Node 20-targeted actions onto Node 24 and vitest's `forks` pool failing to spawn; the local suite passes on Node 26. The task is to reproduce under the CI Node version locally (for example `npx -y node@20`), then apply the fix the reproduction points to: most likely pinning `node-version` to the current LTS in both workflows so CI matches a supported runtime for vitest 5 / Vite 8. Alternatives considered: switching the vitest pool to `threads` (hides the cause and changes test isolation) or adding `--poolOptions` workaround flags (speculative). Neither is chosen unless reproduction shows the Node bump is insufficient.

### 2. Upgrade only the vulnerable package
Use `uv lock --upgrade-package certifi` in `backend/` rather than a full `uv lock` upgrade, to avoid pulling unrelated dependency changes into a hardening change. Rationale: smallest diff that makes the audit gate pass; the remaining lockfile stays as tested.

### 3. Deploy jobs skip cleanly when an optional secret is missing
The `frontend` job gets the same `HAS_*` secret-presence pattern already used by `migrate` and `smoke`. Alternative considered: fail loudly on a missing token. Rejected because the repository's established convention is that deploy secrets are provisioned by the owner and the workflow must stay green on `main` before provisioning is complete; the skip prints an explicit notice so the omission is visible in the run log.

### 4. Move legacy files with `git mv` into `legacy/`
History is preserved, nothing is deleted, and the root README describes only the current stack. `legacy/README.md` labels the code as an unmaintained prototype and calls out the insecure password storage so no reader mistakes it for platform code. Alternative considered: deleting the files. Rejected because the owner may still want the original project for reference, and deletion is not reversible from the working tree.

### 5. Logout revokes all of the user's refresh-token families
A per-token logout would need the client to send its refresh token, which the client already discards. Revoking every family for the user is simple, safe, and lets the short-lived access token expire on its own (15 minutes by default). The endpoint is `POST /api/v1/auth/logout`, returns 204, and is rate limited like the other auth endpoints.

### 6. Lock the refresh-token row during rotation
`rotate_refresh_token` selects the row with `WITH FOR UPDATE` (`select(...).with_for_update()`). The second concurrent request blocks until the first commits, then observes `revoked_at` and is rejected as a replay. SQLAlchemy omits the clause on SQLite, so the behaviour is verified by a PostgreSQL-only test that holds the lock in one session and asserts a concurrent rotation blocks and then fails. Alternative considered: an atomic `UPDATE ... WHERE revoked_at IS NULL` conditional update. Rejected because it would bypass the ORM-level replay-detection branch and complicate family revocation.

### 7. Rate limits resolved at request time from settings
slowapi accepts a callable as the limit value, so the decorators pass a function returning `get_settings().auth_rate_limit` / `.valuation_rate_limit`. This avoids reading settings at import time (which would make the module fail to import without `SECRET_KEY`). The batch endpoint keeps its lower fixed multiple of the valuation limit, derived from the same setting. Values are unchanged by default.

### 8. Trusted-proxy list as a setting applied in the application
Add `trusted_proxy_hosts: list[str]` (comma-separated env `TRUSTED_PROXY_HOSTS`, default empty) and resolve the client address in `_client_key` using that list: the rightmost `X-Forwarded-For` entry (the address the proxy itself saw) is used only when the direct peer is trusted. Alternative considered: relying on uvicorn's `FORWARDED_ALLOW_IPS`. Rejected because uvicorn's proxy middleware would then rewrite `request.client` for the whole app with no way to test it from the test suite; an application-level setting is unit-testable with `TestClient(client=...)` and behaves identically under `uvicorn` in the container.

### 9. `TEST_DATABASE_URL` instead of reusing `DATABASE_URL` in tests
`conftest.py` currently forces SQLite to guarantee tests never touch the configured application database. Keeping that guarantee while enabling Postgres means a separate, explicit variable. The CI backend job already has a Postgres service; it sets `TEST_DATABASE_URL` to it. SQLite-only assumptions (for example naive datetimes from SQLite) are fixed as they surface.

## Risks / Trade-offs

- [vitest fix is based on an unconfirmed diagnosis] → Reproduce under the CI Node version first; if the Node bump does not fix it, fall back to the documented pool options and record the finding in the task.
- [Postgres test run may expose SQLite-only behaviour in code or tests] → That is the point of the change; fixes are limited to datetime/locking assumptions and must not change API behaviour.
- [Row lock adds a brief wait under contention] → Bounded by the first transaction's commit; no retry loop or timeout configuration is added.
- [Rewriting `.gitignore` could accidentally stop ignoring a path] → A test checks representative paths with `git check-ignore` before and after.
- [Moving legacy files breaks local bookmarks or external links] → `git mv` keeps history; `legacy/README.md` explains the move; nothing in CI, Docker, or the Makefile references these files (verified).
- [Deploy skip could hide a misconfigured secret] → The skip prints an explicit notice; the owner-facing task tracks adding `VERCEL_TOKEN`.
