## ADDED Requirements

### Requirement: Single valuation endpoint
The API SHALL expose `POST /api/v1/valuations` accepting car attributes (make, model, year, mileage, fuel type, transmission, engine capacity, owner count, etc.) and returning predicted price, confidence range (low/high), currency, and top feature attributions.

#### Scenario: Successful valuation
- **WHEN** a valid car payload is posted
- **THEN** the API returns 200 with `price`, `price_low`, `price_high`, `currency`, and a non-empty `attributions` list

#### Scenario: Invalid payload rejected
- **WHEN** a payload with year=1899 or mileage=-10 is posted
- **THEN** the API returns 422 with field-level validation errors

### Requirement: Batch valuation endpoint
The API SHALL expose `POST /api/v1/valuations/batch` accepting up to 50 cars and returning one result per car, rejecting larger batches with 413/422.

#### Scenario: Batch within limit
- **WHEN** a batch of 10 valid cars is posted
- **THEN** the API returns 200 with 10 ordered results

#### Scenario: Batch over limit
- **WHEN** a batch of 51 cars is posted
- **THEN** the API returns 422 with an error stating the 50-item limit

### Requirement: Model inference integrity
The inference service SHALL load the versioned model pipeline at startup, reuse it across requests, and serve predictions consistent with the training pipeline (same preprocessing).

#### Scenario: Model warm serving
- **WHEN** the app starts with a valid `ML_MODEL_PATH`
- **THEN** the model loads once and valuations return in < 500ms p95 on modest hardware

### Requirement: Input validation via Pydantic
All request/response bodies SHALL be defined as Pydantic v2 models with explicit constraints, and invalid input SHALL produce machine-readable 422 errors.

#### Scenario: Type coercion rejected
- **WHEN** `year` is sent as a non-numeric string
- **THEN** the API returns 422 identifying the offending field

### Requirement: API documentation
The API SHALL auto-generate OpenAPI docs at `/docs` (Swagger) and `/redoc`, covering all public v1 endpoints with examples.

#### Scenario: Docs available
- **WHEN** `GET /docs` is requested
- **THEN** Swagger UI renders and the underlying openapi.json validates against OpenAPI 3.1

### Requirement: Rate limiting
Valuation and auth endpoints SHALL be rate limited per IP (and per user when authenticated) with 429 responses including a `Retry-After` header.

#### Scenario: Rate limit enforced
- **WHEN** a client exceeds the configured request budget on `POST /api/v1/valuations`
- **THEN** subsequent requests receive 429 with `Retry-After` until the window resets
