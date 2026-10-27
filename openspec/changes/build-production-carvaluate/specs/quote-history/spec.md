## ADDED Requirements

### Requirement: Quote persistence
When an authenticated user requests a valuation via `POST /api/v1/valuations` with persistence enabled, the system SHALL store the request attributes, prediction, confidence range, model version, and timestamp, linked to the user.

#### Scenario: Quote saved
- **WHEN** an authenticated user submits a valuation
- **THEN** a quote row is created with the user id, inputs, outputs, model version, and created_at

### Requirement: Quote history retrieval
The API SHALL expose `GET /api/v1/valuations/history` returning the authenticated user's quotes, newest first, paginated (limit/offset) with total count.

#### Scenario: History listing
- **WHEN** a user requests history with limit=10
- **THEN** the API returns up to 10 of their quotes, newest first, plus the total count

#### Scenario: Isolation between users
- **WHEN** user A requests history
- **THEN** no quotes belonging to user B appear in the response

### Requirement: Quote detail by id
The API SHALL expose `GET /api/v1/valuations/{quote_id}` returning a single quote if it belongs to the requesting user, and 404 otherwise (without leaking existence to other users).

#### Scenario: Own quote
- **WHEN** the owner requests their quote
- **THEN** the full quote detail is returned

#### Scenario: Foreign quote
- **WHEN** a user requests another user's quote id
- **THEN** the API returns 404

### Requirement: Frontend history dashboard
The web app SHALL render a dashboard page listing past quotes (date, car summary, predicted price) with pagination and a detail view reusing the result components.

#### Scenario: Dashboard requires auth
- **WHEN** an unauthenticated visitor opens `/dashboard`
- **THEN** they are redirected to login and returned to the dashboard after auth
