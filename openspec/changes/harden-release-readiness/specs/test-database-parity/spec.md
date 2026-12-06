## ADDED Requirements

### Requirement: Test database is selectable
The backend test suite SHALL connect to the database given by `TEST_DATABASE_URL` when that variable is set and SHALL fall back to a throwaway SQLite database otherwise. The suite SHALL continue to ignore the application `DATABASE_URL` so tests can never touch a developer's or production database.

#### Scenario: Default remains SQLite
- **WHEN** `TEST_DATABASE_URL` is not set and the backend tests run
- **THEN** they run against a temporary SQLite file and pass.

#### Scenario: PostgreSQL selected
- **WHEN** `TEST_DATABASE_URL` is a PostgreSQL DSN and the backend tests run
- **THEN** every test that is not explicitly database-specific runs against PostgreSQL and passes.

### Requirement: CI exercises the suite on PostgreSQL
The backend CI job SHALL set `TEST_DATABASE_URL` to its PostgreSQL service so the suite runs on the production database engine on every push and pull request.

#### Scenario: Backend CI job uses the Postgres service
- **WHEN** the backend CI job runs its pytest step
- **THEN** the tests connect to the job's PostgreSQL service and the step fails on any PostgreSQL-only failure.

### Requirement: Database-specific tests are skipped with a reason elsewhere
Tests that can only be meaningful on a database engine (for example row-lock concurrency) SHALL be skipped with an explicit reason when the active test database does not support them, rather than failing or silently passing.

#### Scenario: Locking test on SQLite
- **WHEN** the row-lock concurrency test runs with the default SQLite test database
- **THEN** it is skipped with a reason naming PostgreSQL, and the suite stays green.
