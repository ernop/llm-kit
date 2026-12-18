# llm-kit

Shared LLM model catalog, pricing, wire-contract metadata, and zero-dependency Python HTTP client for Ernest's services and sites.

## Updating models once

1. Edit `llm_kit/models.json` (add/update the model ID, pricing, API flags, roles, or defaults like `best_text_agent` / `everyday_text_agent`).
2. Run tests: `pytest`
3. Inspect consumers from `consumers.json`: `python3 scripts/sync.py --list`
4. Sync non-Python consumers (`voice-wei`, `multi-image-client`):
   ```bash
   python3 scripts/sync.py --apply
   ```
5. Check drift anytime:
   ```bash
   python3 scripts/sync.py --check
   ```

Python consumers (`movie-searcher`, `fuseki4_ai`, `matthoom`, `mybrowser/utilities/overseer`) import `llm_kit` directly (`llm_kit.get_best_text_agent()`, `default_model()`, `resolve_model()`, `complete()`).
