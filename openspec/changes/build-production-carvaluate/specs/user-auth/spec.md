## ADDED Requirements

### Requirement: User registration
The API SHALL expose `POST /api/v1/auth/register` accepting name, email, and password (min 8 chars), storing users with bcrypt-hashed passwords, and rejecting duplicate emails with 409.

#### Scenario: Successful registration
- **WHEN** a new user registers with valid data
- **THEN** the API returns 201 with the created user profile (no password material) and the user can log in

#### Scenario: Duplicate email
- **WHEN** an already-registered email is used
- **THEN** the API returns 409 without revealing whether the password was valid

### Requirement: Login with JWT issuance
The API SHALL expose `POST /api/v1/auth/login` that verifies credentials and returns a short-lived access token (15 min) and a rotating refresh token (7 days), with refresh tokens stored hashed in the database.

#### Scenario: Valid credentials
- **WHEN** correct email/password are submitted
- **THEN** the API returns 200 with `access_token`, `refresh_token`, and expiry metadata

#### Scenario: Invalid credentials
- **WHEN** wrong credentials are submitted
- **THEN** the API returns 401 with a generic error and the attempt is rate limited

### Requirement: Token refresh and rotation
The API SHALL expose `POST /api/v1/auth/refresh` that exchanges a valid refresh token for new access/refresh tokens and invalidates the presented refresh token (rotation); reused/revoked tokens SHALL be rejected.

#### Scenario: Refresh rotates tokens
- **WHEN** a valid refresh token is presented
- **THEN** new tokens are issued and the old refresh token becomes invalid

#### Scenario: Replayed refresh token rejected
- **WHEN** an already-used refresh token is presented again
- **THEN** the API returns 401 and revokes the token family

### Requirement: Protected endpoints
Endpoints requiring auth SHALL validate the JWT (signature, expiry, issuer) and return 401 with a `WWW-Authenticate` header on failure.

#### Scenario: Missing token
- **WHEN** a protected endpoint is called without an Authorization header
- **THEN** the API returns 401 and does not process the request

### Requirement: Password hashing standard
Passwords SHALL be hashed with bcrypt (cost ≥ 12) and never appear in logs, responses, or error messages.

#### Scenario: Hashed at rest
- **WHEN** a user row is inspected after registration
- **THEN** the stored credential is a bcrypt hash, not plaintext
