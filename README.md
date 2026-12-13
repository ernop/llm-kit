# llm-kit

Shared LLM model catalog, pricing, wire-contract metadata, and zero-dependency Python HTTP client for Ernest's services and sites.

## Updating models once

1. Edit `llm_kit/models.json` (add/update the model ID, pricing, API flags, roles, or defaults).
2. Run tests: `pytest`
3. Sync non-Python consumers (`voice-wei`, `multi-image-client`):
   ```bash
   python3 scripts/sync.py --apply
   ```
4. Check drift anytime:
   ```bash
   python3 scripts/sync.py --check
   ```

Python consumers (`movie-searcher`, `fuseki4_ai`, `matthoom`) import `llm_kit` directly (editable install locally; git dependency in `requirements.txt` / `pyproject.toml`).
