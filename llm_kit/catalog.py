"""Canonical LLM model catalog, role filters, and pricing helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from importlib import resources
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelPricing:
    input_per_m: Decimal
    output_per_m: Decimal
    long_context_threshold: int | None = None
    long_context_input_mult: Decimal = Decimal("1")
    long_context_output_mult: Decimal = Decimal("1")


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    provider: str
    tier: str
    status: str
    openai_endpoint: str
    uses_max_completion_tokens: bool
    supports_reasoning: bool
    default_effort: str
    max_output_tokens: int
    pricing: ModelPricing | None
    retention: str
    detail: str
    miic_key: str
    roles: tuple[str, ...]
    supported_efforts: tuple[str, ...] = ()

    def estimate_cost_usd(self, input_tokens: int, output_tokens: int) -> Decimal | None:
        if self.pricing is None:
            return None
        in_mult = Decimal("1")
        out_mult = Decimal("1")
        if (
            self.pricing.long_context_threshold is not None
            and input_tokens > self.pricing.long_context_threshold
        ):
            in_mult = self.pricing.long_context_input_mult
            out_mult = self.pricing.long_context_output_mult
        return (
            Decimal(input_tokens) * self.pricing.input_per_m * in_mult
            + Decimal(output_tokens) * self.pricing.output_per_m * out_mult
        ) / Decimal(1_000_000)


@dataclass(frozen=True)
class Catalog:
    schema_version: int
    updated_at: str
    defaults: dict[str, str]
    models: tuple[ModelSpec, ...]
    by_id: dict[str, ModelSpec]


_CACHED_CATALOG: Catalog | None = None


def _parse_model(raw: dict[str, Any]) -> ModelSpec:
    api = raw.get("api") or {}
    pricing_raw = raw.get("pricing")
    pricing: ModelPricing | None = None
    if isinstance(pricing_raw, dict):
        pricing = ModelPricing(
            input_per_m=Decimal(str(pricing_raw["input_per_m"])),
            output_per_m=Decimal(str(pricing_raw["output_per_m"])),
            long_context_threshold=pricing_raw.get("long_context_threshold"),
            long_context_input_mult=Decimal(str(pricing_raw.get("long_context_input_mult", "1"))),
            long_context_output_mult=Decimal(str(pricing_raw.get("long_context_output_mult", "1"))),
        )
    return ModelSpec(
        id=str(raw["id"]),
        label=str(raw["label"]),
        provider=str(raw["provider"]),
        tier=str(raw.get("tier", "everyday")),
        status=str(raw.get("status", "current")),
        openai_endpoint=str(api.get("openai_endpoint", "responses")),
        uses_max_completion_tokens=bool(api.get("uses_max_completion_tokens", False)),
        supports_reasoning=bool(api.get("supports_reasoning", False)),
        default_effort=str(api.get("default_effort", "")),
        max_output_tokens=int(api.get("max_output_tokens", 32768)),
        pricing=pricing,
        retention=str(raw.get("retention", "")),
        detail=str(raw.get("detail", "")),
        miic_key=str(raw.get("miic_key", "")),
        roles=tuple(str(r) for r in (raw.get("roles") or ())),
        supported_efforts=tuple(str(e) for e in (api.get("supported_efforts") or ())),
    )


def load_catalog(path: str | Path | None = None) -> Catalog:
    """Load the canonical models.json catalog (cached when loading bundled default)."""
    global _CACHED_CATALOG
    if path is None and _CACHED_CATALOG is not None:
        return _CACHED_CATALOG

    if path is None:
        raw_text = resources.files("llm_kit").joinpath("models.json").read_text(encoding="utf-8")
    else:
        raw_text = Path(path).read_text(encoding="utf-8")
    data = json.loads(raw_text)
    models = tuple(_parse_model(m) for m in data["models"])
    catalog = Catalog(
        schema_version=int(data["schema_version"]),
        updated_at=str(data["updated_at"]),
        defaults={str(k): str(v) for k, v in (data.get("defaults") or {}).items()},
        models=models,
        by_id={m.id: m for m in models},
    )
    if path is None:
        _CACHED_CATALOG = catalog
    return catalog


def find_model(model_id: str, *, catalog: Catalog | None = None) -> ModelSpec | None:
    cat = catalog or load_catalog()
    return cat.by_id.get(model_id)


def find_model_by_miic_key(miic_key: str, *, catalog: Catalog | None = None) -> ModelSpec | None:
    cat = catalog or load_catalog()
    key = (miic_key or "").strip()
    if not key:
        return None
    for m in cat.models:
        if m.miic_key == key:
            return m
    return None


def get_model(model_id: str, *, catalog: Catalog | None = None) -> ModelSpec:
    spec = find_model(model_id, catalog=catalog)
    if spec is None:
        raise KeyError(f"Unknown model_id in llm-kit catalog: {model_id!r}")
    return spec


def resolve_model(identifier: str, *, catalog: Catalog | None = None) -> ModelSpec:
    """Resolve a canonical wire model ID or miic_key; fail closed on unknown identifiers."""
    ident = (identifier or "").strip()
    cat = catalog or load_catalog()
    spec = find_model(ident, catalog=cat) or find_model_by_miic_key(ident, catalog=cat)
    if spec is None:
        raise KeyError(f"Unknown model identifier in llm-kit catalog: {identifier!r}")
    return spec


def default_model(default_key: str, *, catalog: Catalog | None = None) -> ModelSpec:
    cat = catalog or load_catalog()
    if default_key not in cat.defaults:
        raise KeyError(f"Unknown default key in llm-kit catalog: {default_key!r}")
    return get_model(cat.defaults[default_key], catalog=cat)


def get_best_text_agent(
    *,
    provider: str | None = None,
    tier: str = "flagship",
    catalog: Catalog | None = None,
) -> ModelSpec:
    """Return Ernest's canonical default text model (globally or for a specific provider/tier). Fail closed on unknown keys."""
    cat = catalog or load_catalog()
    tier_norm = (tier or "").strip().lower()
    if provider is None:
        key_map = {
            "flagship": "best_text_agent",
            "everyday": "everyday_text_agent",
        }
        if tier_norm not in key_map:
            raise KeyError(f"Unknown tier {tier!r} for get_best_text_agent; expected one of {sorted(key_map)}")
        return default_model(key_map[tier_norm], catalog=cat)
    prov_norm = provider.strip().lower()
    key = f"{prov_norm}_{tier_norm}"
    if key not in cat.defaults:
        raise KeyError(f"No canonical default configured for provider={provider!r}, tier={tier!r} (key={key!r})")
    return default_model(key, catalog=cat)


def list_models(
    *,
    provider: str | None = None,
    role: str | None = None,
    status: str | None = None,
    catalog: Catalog | None = None,
) -> list[ModelSpec]:
    cat = catalog or load_catalog()
    out: list[ModelSpec] = []
    for m in cat.models:
        if provider is not None and m.provider != provider:
            continue
        if role is not None and role not in m.roles:
            continue
        if status is not None and m.status != status:
            continue
        out.append(m)
    return out


def estimate_cost_usd(
    model_id: str,
    input_tokens: int,
    output_tokens: int,
    *,
    catalog: Catalog | None = None,
) -> Decimal | None:
    spec = find_model(model_id, catalog=catalog)
    if spec is None:
        return None
    return spec.estimate_cost_usd(input_tokens, output_tokens)
