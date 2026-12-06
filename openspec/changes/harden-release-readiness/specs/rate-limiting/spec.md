## ADDED Requirements

### Requirement: Rate limits are configuration-driven
Auth endpoint limits SHALL be read from `auth_rate_limit` and valuation endpoint limits from `valuation_rate_limit` at request time. Changing either setting SHALL change the enforced limit without code changes. Defaults SHALL preserve today's values (auth `10/minute`, valuation `30/minute`).

#### Scenario: Configured limit is enforced
- **WHEN** `valuation_rate_limit` is set to `2/minute` and three valuations are requested within a minute from one client
- **THEN** the third request receives 429 with a `Retry-After` header.

#### Scenario: Defaults are unchanged
- **WHEN** neither setting is provided
- **THEN** auth endpoints enforce 10 requests per minute and single valuations 30 requests per minute.

### Requirement: Limits are keyed by the real client address behind a trusted proxy
The service SHALL resolve the client address from `X-Forwarded-For` only when the direct peer address is in the configured trusted-proxy list (`trusted_proxy_hosts`, default empty). When the list is empty the direct peer address SHALL be used and forwarded headers SHALL be ignored.

#### Scenario: Trusted proxy forwards the client address
- **WHEN** a request arrives from a trusted proxy address with `X-Forwarded-For: 203.0.113.7`
- **THEN** the rate-limit bucket for the request is keyed by `203.0.113.7`.

#### Scenario: Untrusted sender cannot choose its own key
- **WHEN** a request arrives from an address outside the trusted-proxy list with `X-Forwarded-For: 203.0.113.7`
- **THEN** the rate-limit bucket is keyed by the direct peer address, not the header value.
