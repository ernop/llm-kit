# llm-kit — Agent Entry Point

Single source of truth for cloud LLM model IDs, labels, pricing, wire-contract flags, and the shared Python HTTP client across Ernest's repos.

## Files

- `llm_kit/models.json` — canonical model catalog, defaults, pricing, and role tags.
- `llm_kit/catalog.py` — catalog loader, role filters, and `Decimal` cost estimation (including >272K long-context multipliers).
- `llm_kit/client.py` — zero-dependency, fail-closed HTTP client for OpenAI (`/v1/responses` and `/v1/chat/completions` with automatic `max_completion_tokens`), Anthropic (`/v1/messages`), Google Gemini (`generateContent`), and xAI (`/v1/responses`).
- `scripts/sync.py` — syncs `llm_kit/models.json` into `voice-wei/llm-kit-catalog.js` and `multi-image-client/MultiImageClient/TextLLMs/llm-kit-models.json`.

## Rules

- Zero external runtime dependencies in `llm_kit` (Python stdlib only).
- Fail closed on unknown models, HTTP errors, HTML proxy pages, and truncated completions. Never add silent fallback models.
- Never log prompt text or API keys (`redact_secrets` strips `sk-` / `AIza` tokens from error text).
- After editing `llm_kit/models.json`, run `pytest` and `python3 scripts/sync.py --apply`.
