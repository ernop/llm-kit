"""Fail-closed, zero-dependency HTTP LLM client for OpenAI, Anthropic, Google, and xAI."""

from __future__ import annotations

import base64
import json
import logging
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from .catalog import Catalog, ModelSpec, find_model, load_catalog

logger = logging.getLogger("llm_kit")

_ALLOWED_IMAGE_MIMES = frozenset({"image/png", "image/jpeg", "image/webp"})

OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
XAI_RESPONSES_URL = "https://api.x.ai/v1/responses"
GEMINI_URL_TEMPLATE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

_SECRET_PATTERN = re.compile(r"\b(sk-[A-Za-z0-9_.*…-]{6,}|AIza[0-9A-Za-z_-]{10,})")


def redact_secrets(text: str) -> str:
    return _SECRET_PATTERN.sub("[REDACTED]", text)


class LlmError(RuntimeError):
    """Base error for LLM client failures."""


class LlmHttpError(LlmError):
    """Non-2xx HTTP response from an LLM provider or upstream proxy."""

    def __init__(
        self,
        message: str,
        *,
        status: int,
        provider: str,
        model: str,
        error_code: str = "",
        body_snippet: str = "",
    ):
        super().__init__(message)
        self.status = status
        self.provider = provider
        self.model = model
        self.error_code = error_code
        self.body_snippet = body_snippet


class LlmResponseError(LlmError):
    """Malformed, empty, or truncated provider response."""

    def __init__(self, message: str, *, provider: str, model: str, stop_reason: str = ""):
        super().__init__(message)
        self.provider = provider
        self.model = model
        self.stop_reason = stop_reason


@dataclass(frozen=True)
class LlmReply:
    text: str
    provider: str
    model_id: str
    response_id: str
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal | None
    stop_reason: str
    latency_ms: int
    raw: dict[str, Any]
    reasoning: str = ""


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    provider: str,
    model: str,
    timeout: float,
) -> tuple[dict[str, Any], int]:
    body_bytes = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body_bytes, headers=headers, method="POST")
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_text = resp.read().decode("utf-8", errors="replace")
            elapsed_ms = int((time.monotonic() - t0) * 1000)
    except urllib.error.HTTPError as exc:
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        raw_err = exc.read().decode("utf-8", errors="replace")
        err_code, err_msg = _parse_error_body(raw_err, exc.code)
        safe_msg = redact_secrets(err_msg)
        safe_snippet = redact_secrets(raw_err[:400])
        logger.warning(
            "llm_kit_http_error provider=%s model=%s status=%d code=%s latency_ms=%d",
            provider,
            model,
            exc.code,
            err_code or "http_error",
            elapsed_ms,
        )
        raise LlmHttpError(
            f"{provider} ({model}) HTTP {exc.code}: {safe_msg}",
            status=exc.code,
            provider=provider,
            model=model,
            error_code=err_code,
            body_snippet=safe_snippet,
        ) from exc
    except urllib.error.URLError as exc:
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        logger.warning(
            "llm_kit_network_error provider=%s model=%s latency_ms=%d reason=%s",
            provider,
            model,
            elapsed_ms,
            redact_secrets(str(exc.reason)),
        )
        raise LlmError(f"{provider} ({model}) network error: {redact_secrets(str(exc.reason))}") from exc

    try:
        parsed = json.loads(raw_text)
    except ValueError as exc:
        snippet = redact_secrets(raw_text[:240])
        raise LlmResponseError(
            f"{provider} ({model}) returned non-JSON body: {snippet}",
            provider=provider,
            model=model,
        ) from exc
    if not isinstance(parsed, dict):
        raise LlmResponseError(
            f"{provider} ({model}) returned non-object JSON response",
            provider=provider,
            model=model,
        )
    return parsed, elapsed_ms


def _parse_error_body(raw_text: str, status: int) -> tuple[str, str]:
    """Safely parse provider JSON errors or HTML proxy pages (nginx 400/413/502)."""
    stripped = raw_text.strip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            err = obj.get("error")
            if isinstance(err, dict):
                code = str(err.get("code") or err.get("type") or "")
                msg = str(err.get("message") or stripped[:200])
                return code, msg
            if isinstance(err, str):
                return "", err
        except ValueError:
            pass
    if "<html" in stripped.lower() or "<!doctype" in stripped.lower():
        return "upstream_html_error", f"Upstream proxy returned HTML error page (HTTP {status})"
    return "", stripped[:240] or f"HTTP {status}"


def _extract_openai_responses_text(data: dict[str, Any]) -> str:
    if isinstance(data.get("output_text"), str) and data["output_text"].strip():
        return data["output_text"]
    parts: list[str] = []
    for item in data.get("output") or []:
        if not isinstance(item, dict):
            continue
        for block in item.get("content") or []:
            if isinstance(block, dict) and block.get("type") in ("output_text", "text"):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
    return "".join(parts)


def _extract_openai_responses_reasoning(data: dict[str, Any]) -> str:
    parts: list[str] = []
    for item in data.get("output") or []:
        if not isinstance(item, dict) or item.get("type") != "reasoning":
            continue
        for summary in item.get("summary") or []:
            if isinstance(summary, dict) and isinstance(summary.get("text"), str):
                text = summary["text"].strip()
                if text:
                    parts.append(text)
    return "\n\n".join(parts)


def _normalize_images(images: list[tuple[bytes, str]] | None) -> list[tuple[str, str]]:
    """Validate and base64-encode optional (raw_bytes, mime_type) image inputs (fail-closed)."""
    if not images:
        return []
    encoded: list[tuple[str, str]] = []
    for idx, entry in enumerate(images):
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise ValueError(f"images[{idx}] must be a (bytes, mime_type) tuple")
        raw_bytes, raw_mime = entry
        if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) == 0:
            raise ValueError(f"images[{idx}] payload must be non-empty bytes")
        mime = str(raw_mime or "").strip().lower()
        if mime == "image/jpg":
            mime = "image/jpeg"
        if mime not in _ALLOWED_IMAGE_MIMES:
            raise ValueError(f"images[{idx}] unsupported MIME type {raw_mime!r}; expected PNG, JPEG, or WebP")
        encoded.append((base64.b64encode(bytes(raw_bytes)).decode("ascii"), mime))
    return encoded


def complete(
    model: str | ModelSpec,
    prompt: str,
    *,
    api_key: str,
    system: str = "",
    images: list[tuple[bytes, str]] | None = None,
    max_tokens: int | None = None,
    json_object: bool = False,
    reasoning_effort: str | None = None,
    include_reasoning: bool = False,
    openai_endpoint: str | None = None,
    reject_truncated: bool = True,
    timeout: float = 120.0,
    user_agent: str | None = None,
    catalog: Catalog | None = None,
) -> LlmReply:
    """Execute one text or multimodal completion against the model's provider using catalog wire rules."""
    if not api_key or not api_key.strip():
        raise ValueError("api_key is required")

    encoded_images = _normalize_images(images)

    cat = catalog or load_catalog()
    spec = model if isinstance(model, ModelSpec) else find_model(model, catalog=cat)
    if spec is None:
        raise KeyError(f"Unknown model {model!r}; add it to llm_kit/models.json first")

    base_headers: dict[str, str] = {"Content-Type": "application/json"}
    if user_agent:
        base_headers["User-Agent"] = user_agent

    reasoning_text = ""

    if spec.provider == "openai":
        endpoint = openai_endpoint or spec.openai_endpoint
        headers = {**base_headers, "Authorization": f"Bearer {api_key.strip()}"}
        if endpoint == "chat":
            messages: list[dict[str, Any]] = []
            if system:
                messages.append({"role": "system", "content": system})
            if encoded_images:
                chat_parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
                for b64, mime in encoded_images:
                    chat_parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
                messages.append({"role": "user", "content": chat_parts})
            else:
                messages.append({"role": "user", "content": prompt})
            payload: dict[str, Any] = {"model": spec.id, "messages": messages}
            if max_tokens is not None:
                if spec.uses_max_completion_tokens:
                    payload["max_completion_tokens"] = max_tokens
                else:
                    payload["max_tokens"] = max_tokens
            if json_object:
                payload["response_format"] = {"type": "json_object"}
            data, elapsed_ms = _post_json(
                OPENAI_CHAT_URL, payload, headers, provider="openai", model=spec.id, timeout=timeout
            )
            choices = data.get("choices") or []
            if not choices:
                raise LlmResponseError("OpenAI chat response had no choices", provider="openai", model=spec.id)
            choice = choices[0]
            stop_reason = str(choice.get("finish_reason") or "")
            if reject_truncated and stop_reason == "length":
                raise LlmResponseError(
                    f"OpenAI ({spec.id}) response cut short (finish_reason=length)",
                    provider="openai",
                    model=spec.id,
                    stop_reason=stop_reason,
                )
            text = str((choice.get("message") or {}).get("content") or "")
            usage = data.get("usage") or {}
            in_tok = int(usage.get("prompt_tokens") or 0)
            out_tok = int(usage.get("completion_tokens") or 0)
            model_id = str(data.get("model") or spec.id)
            response_id = str(data.get("id") or "")
        else:
            if encoded_images:
                resp_parts: list[dict[str, Any]] = [{"type": "input_text", "text": prompt}]
                for b64, mime in encoded_images:
                    resp_parts.append({
                        "type": "input_image",
                        "image_url": f"data:{mime};base64,{b64}",
                        "detail": "original",
                    })
                resp_input: Any = [{"role": "user", "content": resp_parts}]
            else:
                resp_input = prompt
            payload = {"model": spec.id, "input": resp_input}
            if system:
                payload["instructions"] = system
            if max_tokens is not None:
                payload["max_output_tokens"] = max_tokens
            effort = reasoning_effort if reasoning_effort is not None else spec.default_effort
            if spec.supports_reasoning and effort:
                reasoning_cfg: dict[str, Any] = {"effort": effort}
                if include_reasoning:
                    reasoning_cfg["summary"] = "auto"
                payload["reasoning"] = reasoning_cfg
            if json_object:
                payload["text"] = {"format": {"type": "json_object"}}
            data, elapsed_ms = _post_json(
                OPENAI_RESPONSES_URL, payload, headers, provider="openai", model=spec.id, timeout=timeout
            )
            status = str(data.get("status") or "")
            stop_reason = ""
            if status == "incomplete":
                stop_reason = str((data.get("incomplete_details") or {}).get("reason") or "incomplete")
                if reject_truncated:
                    raise LlmResponseError(
                        f"OpenAI ({spec.id}) response incomplete ({stop_reason})",
                        provider="openai",
                        model=spec.id,
                        stop_reason=stop_reason,
                    )
            text = _extract_openai_responses_text(data)
            reasoning_text = _extract_openai_responses_reasoning(data)
            usage = data.get("usage") or {}
            in_tok = int(usage.get("input_tokens") or 0)
            out_tok = int(usage.get("output_tokens") or 0)
            model_id = str(data.get("model") or spec.id)
            response_id = str(data.get("id") or "")

    elif spec.provider == "anthropic":
        headers = {
            **base_headers,
            "x-api-key": api_key.strip(),
            "anthropic-version": ANTHROPIC_VERSION,
        }
        if encoded_images:
            ant_content: Any = [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": mime, "data": b64},
                }
                for b64, mime in encoded_images
            ] + [{"type": "text", "text": prompt}]
        else:
            ant_content = prompt
        payload = {
            "model": spec.id,
            "max_tokens": max_tokens or 4096,
            "messages": [{"role": "user", "content": ant_content}],
        }
        if system:
            payload["system"] = system
        effort = reasoning_effort if reasoning_effort is not None else spec.default_effort
        if spec.supports_reasoning:
            if effort:
                if spec.supported_efforts and effort not in spec.supported_efforts:
                    raise ValueError(
                        f"Unsupported reasoning_effort {effort!r} for {spec.id}; "
                        f"expected one of {', '.join(spec.supported_efforts)}"
                    )
                payload["output_config"] = {"effort": effort}
            if include_reasoning:
                payload["thinking"] = {"type": "adaptive", "display": "summarized"}
        data, elapsed_ms = _post_json(
            ANTHROPIC_MESSAGES_URL, payload, headers, provider="anthropic", model=spec.id, timeout=timeout
        )
        stop_reason = str(data.get("stop_reason") or "")
        if stop_reason == "refusal":
            details = data.get("stop_details") if isinstance(data.get("stop_details"), dict) else {}
            cat_str = str(details.get("category") or "refusal")
            expl = str(details.get("explanation") or "").strip()
            raise LlmResponseError(
                f"Anthropic ({spec.id}) refused ({cat_str})" + (f": {expl}" if expl else ""),
                provider="anthropic",
                model=spec.id,
                stop_reason=f"refusal:{cat_str}",
            )
        if reject_truncated and stop_reason == "max_tokens":
            raise LlmResponseError(
                f"Anthropic ({spec.id}) response cut short (stop_reason=max_tokens)",
                provider="anthropic",
                model=spec.id,
                stop_reason=stop_reason,
            )
        content_blocks = [b for b in (data.get("content") or []) if isinstance(b, dict)]
        text = "".join(b.get("text", "") for b in content_blocks if b.get("type") == "text")
        reasoning_text = "\n\n".join(
            str(b.get("thinking") or "").strip()
            for b in content_blocks
            if b.get("type") == "thinking" and str(b.get("thinking") or "").strip()
        )
        usage = data.get("usage") or {}
        in_tok = (
            int(usage.get("input_tokens") or 0)
            + int(usage.get("cache_creation_input_tokens") or 0)
            + int(usage.get("cache_read_input_tokens") or 0)
        )
        out_tok = int(usage.get("output_tokens") or 0)
        model_id = str(data.get("model") or spec.id)
        response_id = str(data.get("id") or "")

    elif spec.provider == "xai":
        headers = {**base_headers, "Authorization": f"Bearer {api_key.strip()}"}
        if encoded_images:
            xai_parts: list[dict[str, Any]] = [{"type": "input_text", "text": prompt}]
            for b64, mime in encoded_images:
                if mime == "image/webp":
                    raise ValueError("xAI Responses API accepts PNG or JPEG images, not image/webp")
                xai_parts.append({
                    "type": "input_image",
                    "image_url": f"data:{mime};base64,{b64}",
                })
            xai_input: Any = [{"role": "user", "content": xai_parts}]
        else:
            xai_input = prompt
        payload = {"model": spec.id, "input": xai_input, "store": False}
        if system:
            payload["instructions"] = system
        if max_tokens is not None:
            payload["max_output_tokens"] = max_tokens
        effort = reasoning_effort if reasoning_effort is not None else spec.default_effort
        if spec.supports_reasoning and effort:
            payload["reasoning"] = {"effort": effort}
        if json_object:
            payload["text"] = {"format": {"type": "json_object"}}
        data, elapsed_ms = _post_json(
            XAI_RESPONSES_URL, payload, headers, provider="xai", model=spec.id, timeout=timeout
        )
        status = str(data.get("status") or "")
        stop_reason = status
        if status == "incomplete":
            reason = str((data.get("incomplete_details") or {}).get("reason") or "incomplete")
            stop_reason = reason
            if reject_truncated:
                raise LlmResponseError(
                    f"xAI ({spec.id}) response incomplete ({reason})",
                    provider="xai",
                    model=spec.id,
                    stop_reason=reason,
                )
        text = _extract_openai_responses_text(data)
        reasoning_text = _extract_openai_responses_reasoning(data)
        usage = data.get("usage") or {}
        in_tok = int(usage.get("input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)
        model_id = str(data.get("model") or spec.id)
        response_id = str(data.get("id") or "")

    elif spec.provider == "google":
        url = GEMINI_URL_TEMPLATE.format(model=spec.id) + f"?key={api_key.strip()}"
        gem_parts: list[dict[str, Any]] = [{"text": prompt}]
        for b64, mime in encoded_images:
            gem_parts.append({
                "inline_data": {"mime_type": mime, "data": b64},
                "mediaResolution": {"level": "MEDIA_RESOLUTION_ULTRA_HIGH"},
            })
        payload = {"contents": [{"role": "user", "parts": gem_parts}]}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        gen_cfg: dict[str, Any] = {}
        if max_tokens is not None:
            gen_cfg["maxOutputTokens"] = max_tokens
        if json_object:
            gen_cfg["responseMimeType"] = "application/json"
        if include_reasoning and spec.supports_reasoning:
            effort = (reasoning_effort if reasoning_effort is not None else spec.default_effort) or "high"
            gen_cfg["thinkingConfig"] = {"thinkingLevel": effort, "includeThoughts": True}
        if gen_cfg:
            payload["generationConfig"] = gen_cfg
        data, elapsed_ms = _post_json(
            url, payload, base_headers, provider="google", model=spec.id, timeout=timeout
        )
        candidates = data.get("candidates") or []
        if not candidates:
            raise LlmResponseError("Gemini response had no candidates", provider="google", model=spec.id)
        cand = candidates[0]
        stop_reason = str(cand.get("finishReason") or "")
        if reject_truncated and stop_reason == "MAX_TOKENS":
            raise LlmResponseError(
                f"Gemini ({spec.id}) response cut short (finishReason=MAX_TOKENS)",
                provider="google",
                model=spec.id,
                stop_reason=stop_reason,
            )
        parts = [p for p in ((cand.get("content") or {}).get("parts") or []) if isinstance(p, dict)]
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        reasoning_text = "\n\n".join(
            str(p.get("text") or "").strip()
            for p in parts
            if p.get("thought") and str(p.get("text") or "").strip()
        )
        usage = data.get("usageMetadata") or {}
        in_tok = int(usage.get("promptTokenCount") or 0)
        out_tok = int(usage.get("candidatesTokenCount") or 0) + int(usage.get("thoughtsTokenCount") or 0)
        model_id = spec.id
        response_id = str(data.get("responseId") or "")
    else:
        raise ValueError(f"Unsupported provider: {spec.provider!r}")

    cost = spec.estimate_cost_usd(in_tok, out_tok)
    logger.info(
        "llm_kit_complete provider=%s model=%s in_tokens=%d out_tokens=%d latency_ms=%d",
        spec.provider,
        model_id,
        in_tok,
        out_tok,
        elapsed_ms,
    )
    return LlmReply(
        text=text,
        provider=spec.provider,
        model_id=model_id,
        response_id=response_id,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cost_usd=cost,
        stop_reason=stop_reason,
        latency_ms=elapsed_ms,
        raw=data,
        reasoning=reasoning_text,
    )
