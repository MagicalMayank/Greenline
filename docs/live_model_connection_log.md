# Live Model Connection Build Log

Date: 2026-12-23
Branch: `main`
Baseline commit: `b8bf454` (`Add Review & Resolution Desk with scoped precedence memory`)

## Goal

Add a frontend option that lets any user enter their own provider API key and connect a live model so GreenLine's
Ask, Retest and Review & Resolution Desk retest flows work with that model wherever the app is hosted. Mock mode
must remain the default, and API keys must never be persisted in SQLite, events, logs, reports, templates, cookies
or rendered HTML.

## Architecture decisions

- Keep the existing environment-driven provider path (`GREENLINE_PROVIDER`, `GREENLINE_API_KEY` / `OPENAI_API_KEY`,
  `GREENLINE_MODEL`, `GREENLINE_BASE_URL`, `GREENLINE_TIMEOUT`) intact.
- Browser-supplied credentials are held only in a server-side, in-memory connection store.
- The browser receives only an opaque random token in an HttpOnly, SameSite=Lax cookie. The token is not the API key
  and is useless without the server process memory.
- Connections are keyed by provider preset plus model, base URL, timeout and key. Entries have a TTL and a maximum
  count with eviction. Restarting the server forgets all browser connections.
- Multiple workers require sticky sessions or a single worker so the opaque reference resolves in the same process.
- Mock mode stays the default. A browser can also explicitly override a live environment with mock mode.
- Provider adapters share prompts, validation and retry logic:
  - OpenAI-compatible chat completions for OpenAI, Google Gemini's OpenAI-compatible endpoint, OpenRouter, Groq,
    DeepSeek, Mistral, xAI, Together, Perplexity, Fireworks, Ollama, LM Studio and custom endpoints.
  - Native Anthropic Messages API adapter (`x-api-key`, `anthropic-version`, top-level `system`).
  - Azure OpenAI adapter (deployment URL, `api-key` header, `api-version` query parameter, no `model` body field).

## Work completed so far

### `greenline/llm.py`

- Added `PROVIDER_PRESETS` and `list_provider_presets()` with static, credential-free preset metadata.
- Added `env_api_key_for()` with provider-specific environment fallbacks while preserving `GREENLINE_API_KEY`
  and `OPENAI_API_KEY` behavior.
- Added URL/config validation in `normalize_connection_config()`:
  - Rejects unknown providers.
  - Requires keys for hosted hosts and allows optional keys for local/custom endpoints.
  - Validates http/https base URLs, rejects embedded credentials, secret query parameters, fragments and whitespace.
  - Validates timeout range (5 to 300 seconds).
  - Requires a model except where Azure can derive the deployment name from the URL.
- Added `build_provider_from_config()` to instantiate the right adapter from normalized connection data.
- Kept `MockProvider` deterministic and added a `mock: True` marker to its connectivity probe result.
- Added provider branding to `OpenAICompatProvider` while keeping existing construction and env defaults stable.
- Added `test_connection()` to live providers with redaction of API keys from transport/error text.
- Added response-format fallback: if an OpenAI-compatible endpoint rejects `response_format` (or `temperature`),
  the client retries without the rejected parameter.
- Added URL path append helpers that preserve query strings.
- Added `AnthropicProvider` and `AzureOpenAIProvider`.
- Extended `get_provider()` / `_provider_from_env()` to resolve configured presets and provider-specific key
  environment fallbacks.

### `greenline/connections.py` (new)

- Added a thread-safe in-memory `ConnectionStore` mapping opaque random tokens to copied connection records.
- Added TTL expiry, maximum-entry eviction (least recently used), delete and clear operations.
- Added module helpers: `create_connection`, `get_connection`, `delete_connection`, `clear_connections`,
  `connection_count`, `connection_ttl_seconds`.
- Default TTL is 12 hours; configurable with `GREENLINE_CONNECTION_TTL` (minimum 60 seconds).
- Keys live only in this process memory store and are only copied into provider instances per request.

### `app.py`

- Imported `connections` and `llm`.
- Added cookie helpers and constants:
  - `CONNECTION_COOKIE` (`greenline_connection`) for the opaque live-session token.
  - `MOCK_COOKIE` (`greenline_use_mock`) for an explicit browser mock-mode override.
  - Secure-cookie behavior follows HTTPS or `GREENLINE_COOKIE_SECURE`.
- Added request-time provider resolution: browser mock override first, then session connection, then existing
  environment/mock `get_provider()`.
- Added status helpers for mock default, server-environment live mode and browser session mode.
- Added `_safe_active_connection()` so templates only receive connection metadata without `api_key`.
- Added secret redaction helper for flash messages and route error paths.
- Added routes:
  - `GET/POST /connect`: render connection form, validate and store a browser connection, set opaque HttpOnly cookie.
  - `POST /connect/test`: test the active resolution path (mock, server env or browser session) and flash result.
  - `POST /connect/mock`: clear live session token and enable explicit browser mock mode.
  - `POST /connect/disconnect`: clear live and mock browser overrides.
- Preserved existing session key when a user updates model/base URL/timeout for the same provider and leaves the
  key field blank.
- Stored new token before deleting an old token on replacement.
- Wired `/ask`, `/retest/<run_id>` and `/review/resolution/<id>/retest` to `_provider_for_request()`.
- Added secret redaction around route flows and `Cache-Control: no-store` for connection-bearing responses.
- Exposed `model_status` to templates through the context processor.

### `templates/connect.html` (new)

- Added provider connection screen with:
  - Provider preset picker and JS-updated preset hint/docs.
  - Editable model field with datalist suggestions.
  - Editable base URL and timeout.
  - API key password field with required state adapting to preset.
  - Clear notice that keys are held in server memory for this browser session only.
  - Save/use live action, test connection, disconnect, and explicit mock-mode action.
  - Status card for browser live session, browser mock override, server live mode or default mock mode.
  - Provider preset reference cards.
- Never renders an API key back into the page; key placeholder is shown instead.
- Includes deployment caveats: local endpoints run on the server host, multi-worker setup needs sticky sessions,
  and live output still passes GreenLine's exact-span validation and hold rules.

### `templates/base.html`

- Added a Connect link in the secondary navigation.
- Added a header status pill linked to `/connect` showing:
  - Live provider/model when a session or server live model is active.
  - Missing live key warning when environment asks for live without a key.
  - Mock mode by default, or mock override for this browser.
- Kept the existing proof-of-concept label.

## Security properties implemented

- API keys are not saved to SQLite.
- API keys are not placed in cookies; only an opaque random token is.
- API keys are not rendered in HTML templates.
- API keys are redacted from provider errors, connection test flashes and route failure messages.
- Connection cookies are HttpOnly and SameSite=Lax, with Secure enabled on HTTPS or by env flag.
- Connection responses use `Cache-Control: no-store`.
- Browser mock override is not a secret and only makes behavior more restrictive (forces offline mock mode).

## Verification status

- Before these live-model edits, the existing suite passed:
  - `106 passed` via `pytest tests -q --tb=short`.
- New tests added:
  - `tests/test_connections.py`: opaque tokens, defensive copies, missing/deleted tokens, TTL expiry, cap eviction, module helpers and configured TTL.
  - `tests/test_provider_connect.py`: provider preset catalog, connection config validation (including URL secret rejection, Azure placeholder rejection, timeout bounds), Anthropic Messages and Azure OpenAI adapter request shapes, OpenAI-compatible `response_format` and `temperature` fallback, key redaction, environment key fallbacks and preset factory.
  - `tests/test_connect_ui.py`: Connect page default mock state and preset rendering, saving a connection (opaque HttpOnly cookie, `no-store`, hidden key, no key in SQLite), validation errors without storage or leaks, blank-key model update keeps key and rotates token, connection test for mock/live/failure, browser mock override beating a live server environment and disconnect restoring it, missing env key and stale session cookie notices, Secure cookie flag, disconnect clearing both browser overrides, and browser-session provider driving Ask, Retest and Review Desk retest with no key in HTML, SQLite or event payloads.
- After the latest edits, the full suite passes:
  - `142 passed` via `pytest tests -q --tb=short`.
- `scripts/check_data_integrity.py` passes: every manifest entry verified, all synthetic entries stamped.
- `README.md` (ASCII-only, zero em dashes), `docs/design_decisions.md` and this log are updated for the Connect screen, provider adapters, security model, deployment caveats and unmeasured live-model accuracy.
- `docs/contradiction_analysis.md` is added with a data-driven analysis of contradicted claims.

## Security properties verified by tests

- API keys are not saved to SQLite.
- API keys are not placed in cookies; only an opaque random token is.
- API keys are not rendered in HTML templates.
- API keys are redacted from provider errors, connection test flashes and route failure messages.
- Connection cookies are HttpOnly and SameSite=Lax, with Secure enabled on HTTPS or by env flag.
- Connection responses use `Cache-Control: no-store`.
- Browser mock override is not a secret and only makes behavior more restrictive (forces offline mock mode).

## Remaining work before shipping

1. Commit the store, provider adapters, Connect wiring, docs and contradiction analysis as five logical commits on `main`.
2. Push to `main` and confirm GitHub Actions runs the full suite and data integrity check.

## Manual smoke-test outline once verified

1. Start the app in default mock mode and open `/connect`; confirm mock mode is shown and no key is required.
2. Pick a provider preset, enter base URL/model/API key and save; confirm redirect, header live status, and hidden
   key field.
3. Run Test connection, Ask and Retest; confirm requests reach the configured endpoint and claims still go through
   held/released decisions.
4. Disconnect or enable mock mode; confirm the header returns to mock/default behavior.
5. Inspect `data/greenline.db` and responses for any trace of the API key.
