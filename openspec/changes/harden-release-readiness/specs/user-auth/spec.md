## ADDED Requirements

### Requirement: Logout revokes sessions server-side
The API SHALL expose `POST /api/v1/auth/logout` requiring a valid access token. It SHALL revoke every active refresh-token family belonging to the authenticated user and return 204 with no body. Logout SHALL be idempotent: a user with no active refresh tokens also receives 204.

#### Scenario: Refresh token unusable after logout
- **WHEN** a logged-in user calls `POST /api/v1/auth/logout` and then presents a refresh token issued before the logout
- **THEN** logout returns 204 and the refresh call returns 401.

#### Scenario: Logout with no active sessions
- **WHEN** an authenticated user who has no refresh tokens calls logout
- **THEN** the API returns 204.

#### Scenario: Logout requires authentication
- **WHEN** `POST /api/v1/auth/logout` is called without a valid access token
- **THEN** the API returns 401 and no refresh tokens are revoked.

### Requirement: Frontend logs out on the server before clearing the session
The frontend logout SHALL call the logout endpoint (best effort) before discarding the local access and refresh tokens, so a failed or unreachable call still leaves the client signed out.

#### Scenario: Server is told about the logout
- **WHEN** the user clicks log out while signed in
- **THEN** the client sends `POST /api/v1/auth/logout` with the current access token and then clears its stored session and cached queries.

#### Scenario: Logout works offline
- **WHEN** the logout request fails because of a network error
- **THEN** the client still clears its session and shows the user as signed out.

### Requirement: Refresh-token rotation is concurrency-safe
Token rotation SHALL lock the presented token's database row for the duration of the transaction on databases that support row locking. Two simultaneous presentations of the same refresh token SHALL result in exactly one success; the other SHALL be rejected with 401 and SHALL NOT issue tokens. Replay detection for a previously used token SHALL be unchanged.

#### Scenario: Simultaneous refresh with the same token
- **WHEN** two requests present the same valid refresh token at the same time
- **THEN** exactly one request receives a new token pair and the other receives 401.

#### Scenario: Locking does not change sequential behaviour
- **WHEN** a used refresh token is presented after the first rotation has committed
- **THEN** the API returns 401 and revokes the token family, as before.
