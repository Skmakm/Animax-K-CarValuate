## ADDED Requirements

### Requirement: Health endpoint
The service SHALL expose `GET /health` returning 200 with service name and version, requiring no dependencies (liveness probe target).

#### Scenario: Liveness check
- **WHEN** `GET /health` is called while the service process is up
- **THEN** it returns 200 quickly, even if the database is down

### Requirement: Readiness endpoint
The service SHALL expose `GET /ready` verifying database connectivity and model availability, returning 503 with the failing component named when unready.

#### Scenario: All dependencies up
- **WHEN** DB is reachable and the model is loaded
- **THEN** `GET /ready` returns 200 with `{"database": "ok", "model": "ok"}`

#### Scenario: Model missing
- **WHEN** the model artifact failed to load
- **THEN** `GET /ready` returns 503 naming the model component

### Requirement: Structured logging
The service SHALL emit structured JSON logs in production containing timestamp, level, request id, route, status, and duration, with request ids propagated from/sent to clients via `X-Request-ID`.

#### Scenario: Request correlation
- **WHEN** a client sends `X-Request-ID: abc123`
- **THEN** the response carries `X-Request-ID: abc123` and all log lines for that request reference it

### Requirement: Consistent error taxonomy
All error responses SHALL follow one JSON problem-details shape (`type`, `title`, `status`, `detail`, optional `errors[]`), including unhandled exceptions (500 without stack traces in the body).

#### Scenario: Unhandled exception
- **WHEN** an unexpected error occurs during a request
- **THEN** the client receives a 500 problem-details body and the stack trace appears only in logs
