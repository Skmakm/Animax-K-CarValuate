## ADDED Requirements

### Requirement: Valuation form
The app SHALL provide a form capturing make, model, year, mileage, fuel type, transmission, engine capacity, and owner count, with client-side validation mirroring backend rules and clear inline errors.

#### Scenario: Form validation
- **WHEN** the user enters year=1899 and submits
- **THEN** an inline error names the invalid field and no API call is made

### Requirement: Result presentation
On a successful valuation the app SHALL display an animated estimated price, a low–high confidence band, and a ranked feature-attribution chart, plus actions to save the quote (if authed) or start a new valuation.

#### Scenario: Result rendering
- **WHEN** the API returns a successful prediction
- **THEN** price, band, and attributions render within one second on desktop

### Requirement: Authentication UI
The app SHALL provide login and registration pages with client-side validation, credential error feedback, and post-auth redirect back to the originally requested page.

#### Scenario: Login success
- **WHEN** valid credentials are submitted
- **THEN** the user is redirected to the previously requested route or dashboard

### Requirement: Session handling
The app SHALL keep access tokens in memory, attempt silent refresh on 401 responses, and log the user out cleanly when refresh fails, redirecting to login.

#### Scenario: Expired access token
- **WHEN** an API call returns 401 with a valid refresh token present
- **THEN** the app silently refreshes and retries the original request once

### Requirement: Responsive layout and theming
The app SHALL be responsive (mobile → desktop), support light/dark theme with preference persisted, and maintain WCAG-conscious contrast and keyboard navigation.

#### Scenario: Mobile viewport
- **WHEN** the app is viewed at 375px width
- **THEN** all core flows (valuation form, result, login) remain usable without horizontal scroll

### Requirement: Typed API client
The app SHALL use a typed API client with error normalization so all endpoints return typed results or typed errors, with no untyped `fetch` calls in feature code.

#### Scenario: API error surfaced
- **WHEN** the backend returns 422
- **THEN** the UI renders field-level errors from the typed error object
