# llm-kit — Agent Entry Point

Single source of truth for cloud LLM model IDs, labels, pricing, wire-contract flags, and the shared Python HTTP client across Ernest's repos.

## Files

- `llm_kit/models.json` — canonical model catalog, defaults (`best_text_agent`, `everyday_text_agent`, per-provider defaults), pricing, and role tags.
- `llm_kit/catalog.py` — catalog loader, `get_best_text_agent`, `default_model`, `resolve_model`, role filters, and `Decimal` cost estimation (including >272K long-context multipliers).
- `llm_kit/client.py` — zero-dependency, fail-closed HTTP client for OpenAI (`/v1/responses` and `/v1/chat/completions` with automatic `max_completion_tokens`), Anthropic (`/v1/messages`), Google Gemini (`generateContent`), and xAI (`/v1/responses`).
- `consumers.json` — machine-readable inventory of all Python and synced consumers, mechanisms, test commands, and deploy targets.
- `scripts/sync.py` — reads `consumers.json` to sync `llm_kit/models.json` into non-Python consumers (`--dry-run`, `--apply`, `--check`, `--list`).

## Rules

- Zero external runtime dependencies in `llm_kit` (Python stdlib only).
- Fail closed on unknown models, HTTP errors, HTML proxy pages, and truncated completions. Never add silent fallback models.
- Never log prompt text or API keys (`redact_secrets` strips `sk-` / `AIza` tokens from error text).
- After editing `llm_kit/models.json`, run `pytest` and `python3 scripts/sync.py --apply`.
