"""Unit tests for llm_kit catalog, pricing, client wire contracts, and sync script."""

from __future__ import annotations

import io
import json
import urllib.error
from decimal import Decimal
from unittest import mock

import pytest

import llm_kit
from llm_kit import LlmHttpError, LlmResponseError, complete, default_model, estimate_cost_usd, get_model, list_models


def test_catalog_loads_and_resolves_defaults():
    cat = llm_kit.load_catalog()
    assert cat.schema_version == 1
    assert default_model("openai_flagship").id == "gpt-6.3-astra"
    assert default_model("voice_wei_books").id == "gpt-6.3-astra"
    assert default_model("fuseki_openai").id == "gpt-6.3-astra"
    assert default_model("anthropic_everyday").id == "claude-sonnet-5-5"


def test_pricing_including_long_context_multiplier():
    assert estimate_cost_usd("gpt-6.3-astra", 100_000, 100_000) == Decimal("4.80")
    # Above 272K input tokens: 2x input, 1.5x output
    assert estimate_cost_usd("gpt-6.3-astra", 300_000, 100_000) == Decimal("10.80")
    assert estimate_cost_usd("claude-sonnet-5-5", 1_000_000, 1_000_000) == Decimal("12")
    assert estimate_cost_usd("claude-opus-5-6", 1_000_000, 1_000_000) == Decimal("24")
    assert estimate_cost_usd("claude-opus-5-5", 1_000_000, 1_000_000) == Decimal("24")
    assert estimate_cost_usd("unknown-model", 1000, 1000) is None


def test_role_filters():
    movie_ids = [m.id for m in list_models(role="movie_searcher")]
    assert "gpt-6.3-astra" in movie_ids
    assert "claude-sonnet-5-5" in movie_ids
    matthoom_ids = [m.id for m in list_models(role="matthoom")]
    assert "gpt-6.3-astra" in matthoom_ids
    assert "gpt-6-luna" in matthoom_ids


class _FakeResponse:
    def __init__(self, body: dict):
        self._raw = json.dumps(body).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_openai_chat_uses_max_completion_tokens_for_gpt63():
    captured = {}

    def fake_urlopen(req, timeout=0):
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeResponse(
            {
                "id": "chatcmpl-123",
                "model": "gpt-6.3-astra",
                "choices": [{"finish_reason": "stop", "message": {"content": "hello"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            }
        )

    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        reply = complete(
            "gpt-6.3-astra",
            "Hi",
            api_key="sk-test-1234567890",
            system="Be brief.",
            max_tokens=1024,
            openai_endpoint="chat",
        )

    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured["body"]["max_completion_tokens"] == 1024
    assert "max_tokens" not in captured["body"]
    assert reply.text == "hello"
    assert reply.input_tokens == 100
    assert reply.output_tokens == 50
    assert reply.cost_usd == Decimal("0.0028")


def test_openai_responses_default_sends_reasoning_effort():
    captured = {}

    def fake_urlopen(req, timeout=0):
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeResponse(
            {
                "id": "resp-123",
                "model": "gpt-6.3-astra",
                "status": "completed",
                "output_text": "done",
                "usage": {"input_tokens": 200, "output_tokens": 100},
            }
        )

    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        reply = complete("gpt-6.3-astra", "Hi", api_key="sk-test-1234567890", max_tokens=256)

    assert captured["url"] == "https://api.openai.com/v1/responses"
    assert captured["body"]["max_output_tokens"] == 256
    assert captured["body"]["reasoning"] == {"effort": "medium"}
    assert reply.text == "done"


def test_html_error_page_and_secret_redaction():
    err = urllib.error.HTTPError(
        url="https://api.openai.com/v1/responses",
        code=502,
        msg="Bad Gateway",
        hdrs=None,
        fp=io.BytesIO(b"<html><body>502 Bad Gateway sk-proj-secret123456</body></html>"),
    )
    with mock.patch("urllib.request.urlopen", side_effect=err):
        with pytest.raises(LlmHttpError) as exc_info:
            complete("gpt-6.3-astra", "Hi", api_key="sk-proj-secret123456")

    assert exc_info.value.status == 502
    assert exc_info.value.error_code == "upstream_html_error"
    assert "sk-proj-secret123456" not in str(exc_info.value)
    assert "sk-proj-secret123456" not in exc_info.value.body_snippet


def test_anthropic_truncation_raises_response_error():
    def fake_urlopen(req, timeout=0):
        return _FakeResponse(
            {
                "id": "msg-1",
                "model": "claude-sonnet-5-5",
                "stop_reason": "max_tokens",
                "content": [{"type": "text", "text": "partial"}],
                "usage": {"input_tokens": 50, "output_tokens": 1024},
            }
        )

    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        with pytest.raises(LlmResponseError) as exc_info:
            complete("claude-sonnet-5-5", "Hi", api_key="sk-ant-test123456", max_tokens=1024)

    assert exc_info.value.stop_reason == "max_tokens"


def test_unknown_model_fails_closed():
    with pytest.raises(KeyError):
        get_model("nonexistent-model")


def test_resolve_model_by_wire_id_and_miic_key_and_studio_role():
    assert llm_kit.resolve_model("claude-opus-5-6").label == "Claude Opus 5.6"
    assert llm_kit.resolve_model("manager-claude-opus-5-6").id == "claude-opus-5-6"
    assert llm_kit.resolve_model("claude-opus-5-5").label == "Claude Opus 5.5"
    assert llm_kit.resolve_model("manager-claude-opus-5-5").id == "claude-opus-5-5"
    assert llm_kit.find_model_by_miic_key("manager-gpt-6.3-astra").id == "gpt-6.3-astra"
    studio_ids = {m.id for m in list_models(role="overseer_studio")}
    assert studio_ids == {"gpt-6.3-astra", "claude-opus-5-6", "claude-opus-5-5", "gemini-4-neon", "grok-4.7"}
    with pytest.raises(KeyError):
        llm_kit.resolve_model("manager-unknown")


def test_reasoning_extraction_for_openai_anthropic_and_gemini():
    def fake_openai(req, timeout=0):
        body = json.loads(req.data.decode("utf-8"))
        assert body["reasoning"] == {"effort": "high", "summary": "auto"}
        return _FakeResponse(
            {
                "id": "resp-r1",
                "model": "gpt-6.3-astra",
                "status": "completed",
                "output": [
                    {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Plan step 1"}]},
                    {"type": "message", "content": [{"type": "output_text", "text": '{"ok":true}'}]},
                ],
                "usage": {"input_tokens": 100, "output_tokens": 40},
            }
        )

    with mock.patch("urllib.request.urlopen", side_effect=fake_openai):
        r = complete(
            "gpt-6.3-astra",
            "Make json",
            api_key="sk-test-1234567890",
            reasoning_effort="high",
            include_reasoning=True,
            json_object=True,
        )
    assert r.text == '{"ok":true}'
    assert r.reasoning == "Plan step 1"

    def fake_anthropic(req, timeout=0):
        body = json.loads(req.data.decode("utf-8"))
        assert body["output_config"] == {"effort": "xhigh"}
        assert body["thinking"] == {"type": "adaptive", "display": "summarized"}
        assert "temperature" not in body
        return _FakeResponse(
            {
                "id": "msg-r2",
                "model": "claude-opus-5-6",
                "stop_reason": "end_turn",
                "content": [
                    {"type": "thinking", "thinking": "Considering plot arcs"},
                    {"type": "text", "text": "Result"},
                ],
                "usage": {"input_tokens": 10, "output_tokens": 20},
            }
        )

    with mock.patch("urllib.request.urlopen", side_effect=fake_anthropic):
        ra = complete(
            "claude-opus-5-6",
            "Hi",
            api_key="sk-ant-1234567890",
            reasoning_effort="xhigh",
            include_reasoning=True,
        )
    assert ra.text == "Result"
    assert ra.reasoning == "Considering plot arcs"

    def fake_gemini(req, timeout=0):
        body = json.loads(req.data.decode("utf-8"))
        assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "high", "includeThoughts": True}
        return _FakeResponse(
            {
                "responseId": "gem-1",
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [
                                {"text": "Thinking about medium", "thought": True},
                                {"text": '{"ok":true}'},
                            ]
                        },
                    }
                ],
                "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 20, "thoughtsTokenCount": 10},
            }
        )

    with mock.patch("urllib.request.urlopen", side_effect=fake_gemini):
        rg = complete(
            "gemini-4-neon",
            "Hi",
            api_key="AIzaTestKey1234567890",
            include_reasoning=True,
            json_object=True,
        )
    assert rg.text == '{"ok":true}'
    assert rg.reasoning == "Thinking about medium"
    assert rg.output_tokens == 30


def test_multimodal_images_across_all_four_providers_and_fail_closed():
    sample_png = (b"\x89PNG\r\n\x1a\nfake", "image/png")

    def fake_openai(req, timeout=0):
        body = json.loads(req.data.decode("utf-8"))
        content = body["input"][0]["content"]
        assert content[0] == {"type": "input_text", "text": "Review this"}
        assert content[1]["type"] == "input_image"
        assert content[1]["detail"] == "original"
        assert content[1]["image_url"].startswith("data:image/png;base64,")
        return _FakeResponse({
            "id": "r-img-1", "model": "gpt-6.3-astra", "status": "completed",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        })

    with mock.patch("urllib.request.urlopen", side_effect=fake_openai):
        assert complete("gpt-6.3-astra", "Review this", api_key="sk-test-1234567890", images=[sample_png]).text == "ok"

    def fake_anthropic(req, timeout=0):
        body = json.loads(req.data.decode("utf-8"))
        content = body["messages"][0]["content"]
        assert content[0]["type"] == "image"
        assert content[0]["source"]["media_type"] == "image/png"
        assert content[1] == {"type": "text", "text": "Review this"}
        return _FakeResponse({
            "id": "m-img-1", "model": "claude-opus-5-5", "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "ok"}],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        })

    with mock.patch("urllib.request.urlopen", side_effect=fake_anthropic):
        assert complete("claude-opus-5-5", "Review this", api_key="sk-ant-1234567890", images=[sample_png]).text == "ok"

    def fake_xai(req, timeout=0):
        body = json.loads(req.data.decode("utf-8"))
        content = body["input"][0]["content"]
        assert content[1]["type"] == "input_image"
        assert "detail" not in content[1]
        return _FakeResponse({
            "id": "x-img-1", "model": "grok-4.7", "status": "completed",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        })

    with mock.patch("urllib.request.urlopen", side_effect=fake_xai):
        assert complete("grok-4.7", "Review this", api_key="xai-test-1234567890", images=[sample_png]).text == "ok"

    def fake_gemini(req, timeout=0):
        body = json.loads(req.data.decode("utf-8"))
        parts = body["contents"][0]["parts"]
        assert parts[0] == {"text": "Review this"}
        assert parts[1]["inline_data"]["mime_type"] == "image/png"
        assert parts[1]["mediaResolution"] == {"level": "MEDIA_RESOLUTION_ULTRA_HIGH"}
        return _FakeResponse({
            "responseId": "g-img-1",
            "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "ok"}]}}],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
        })

    with mock.patch("urllib.request.urlopen", side_effect=fake_gemini):
        assert complete("gemini-4-neon", "Review this", api_key="AIzaTestKey1234567890", images=[sample_png]).text == "ok"

    with pytest.raises(ValueError, match="unsupported MIME"):
        complete("gemini-4-neon", "Hi", api_key="AIzaTestKey1234567890", images=[(b"abc", "image/gif")])
    with pytest.raises(ValueError, match="xAI Responses API"):
        complete("grok-4.7", "Hi", api_key="xai-test-1234567890", images=[(b"abc", "image/webp")])


def test_get_best_text_agent_and_fail_closed():
    assert llm_kit.get_best_text_agent().id == "gpt-6.3-astra"
    assert llm_kit.get_best_text_agent(tier="everyday").id == "gpt-6.2-sol"
    assert llm_kit.get_best_text_agent(provider="anthropic").id == "claude-opus-5-6"
    assert llm_kit.get_best_text_agent(provider="anthropic", tier="everyday").id == "claude-sonnet-5-5"
    assert llm_kit.get_best_text_agent(provider="google").id == "gemini-4-neon"
    assert llm_kit.get_best_text_agent(provider="xai").id == "grok-4.7"

    with pytest.raises(KeyError):
        llm_kit.get_best_text_agent(tier="bogus")
    with pytest.raises(KeyError):
        llm_kit.get_best_text_agent(provider="unknown_vendor")


def test_opus_5_6_wire_defaults_and_invalid_effort_fail_closed():
    spec = get_model("claude-opus-5-6")
    assert spec.default_effort == "medium"
    assert spec.supported_efforts == ("low", "medium", "high", "xhigh", "max")
    assert spec.max_output_tokens == 128000
    assert "30 days" in spec.retention

    captured = {}

    def fake_urlopen(req, timeout=0):
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeResponse(
            {
                "id": "msg-o56",
                "model": "claude-opus-5-6",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 12, "cache_read_input_tokens": 8, "output_tokens": 5},
            }
        )

    with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
        reply = complete("claude-opus-5-6", "Ping", api_key="sk-ant-1234567890")

    assert captured["body"]["output_config"] == {"effort": "medium"}
    assert "thinking" not in captured["body"]
    assert "temperature" not in captured["body"]
    assert reply.input_tokens == 20
    assert reply.output_tokens == 5

    with pytest.raises(ValueError, match="Unsupported reasoning_effort"):
        complete("claude-opus-5-6", "Ping", api_key="sk-ant-1234567890", reasoning_effort="turbo")


def test_consumers_manifest_and_sync_targets(tmp_path):
    import sys
    from pathlib import Path

    scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
    sys.path.insert(0, str(scripts_dir))
    import sync as sync_mod

    consumers = sync_mod.load_consumers()
    repos = {c["repo"] for c in consumers}
    assert {"voice-wei", "multi-image-client", "fuseki4_ai", "movie-searcher", "matthoom", "mybrowser"} <= repos
    for c in consumers:
        assert c["mechanism"] in ("js_bundle", "json_copy", "python_pkg")
        assert c["target_path"] and c["sync_command"] and c["test_command"] and c["deploy_target"]

    # Sync into an isolated temp proj_root: writes both js_bundle and json_copy, then --check passes
    (tmp_path / "voice-wei").mkdir()
    (tmp_path / "multi-image-client" / "MultiImageClient" / "TextLLMs").mkdir(parents=True)
    assert sync_mod.main(["--check", "--proj-root", str(tmp_path)]) == 1
    assert sync_mod.main(["--apply", "--proj-root", str(tmp_path)]) == 0
    assert sync_mod.main(["--check", "--proj-root", str(tmp_path)]) == 0
    js_text = (tmp_path / "voice-wei" / "llm-kit-catalog.js").read_text(encoding="utf-8")
    assert "bestTextAgent" in js_text
    assert '"best_text_agent": "gpt-6.3-astra"' in js_text
