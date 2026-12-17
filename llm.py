"""LLM clients and normalized tool-call responses for the navigation agent.

Ollama is the default provider. An OpenAI-compatible client and an offline test
stub share the same response types. Route validation stays in the Python tools.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests


@dataclass
class ToolCall:
    """A normalized tool call requested by the model."""
    name: str
    arguments: Any
    call_id: Optional[str] = None


@dataclass
class LLMResponse:
    """Normalized response from any LLM backend."""
    kind: str  # "tool_calls" or "final"
    tool_calls: List[ToolCall]
    content: str  # Assistant text may be empty for tool calls.
    raw: Optional[Dict[str, Any]] = None


def _env(key: str, default: Optional[str] = None) -> Optional[str]:
    value = os.environ.get(key)
    if value is None or value == "":
        return default
    return value


def _llm_request_timeout_seconds() -> float:
    """Read the HTTP timeout from the environment, rejecting invalid numbers."""
    raw = os.environ.get("LLM_REQUEST_TIMEOUT_SECONDS")
    if raw is None or raw.strip() == "":
        return 300.0
    try:
        v = float(raw)
    except ValueError as exc:
        raise LLMClientError("LLM_REQUEST_TIMEOUT_SECONDS must be a positive number (seconds).") from exc
    if not math.isfinite(v) or v <= 0:
        raise LLMClientError("LLM_REQUEST_TIMEOUT_SECONDS must be a positive number (seconds).")
    return v


class LLMClientError(RuntimeError):
    """Raised when an LLM backend call fails."""


class OllamaClient:
    """Minimal Ollama /api/chat client (tool calling support depends on model/server)."""

    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None):
        self.base_url = (base_url or _env("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        self.model = model or _env("OLLAMA_MODEL", "qwen2.5:3b")
        if not self.model:
            raise LLMClientError("OLLAMA_MODEL is not set")

    def chat(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None) -> LLMResponse:
        url = f"{self.base_url}/api/chat"
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools

        try:
            resp = requests.post(url, json=payload, timeout=_llm_request_timeout_seconds())
        except requests.RequestException as exc:
            raise LLMClientError(f"Ollama request failed: {exc}") from exc

        if resp.status_code >= 400:
            raise LLMClientError(f"Ollama error {resp.status_code}: {resp.text[:500]}")

        try:
            data = resp.json()
        except ValueError as exc:
            raise LLMClientError(f"Ollama returned non-JSON response: {exc}") from exc

        if not isinstance(data, dict) or not isinstance(data.get("message"), dict):
            raise LLMClientError("Ollama response is missing a message object")
        msg = data["message"]
        content = msg.get("content") or ""
        if not isinstance(content, str):
            raise LLMClientError("Ollama message content must be text")
        raw_tool_calls = msg.get("tool_calls") or []
        if not isinstance(raw_tool_calls, list):
            raise LLMClientError("Ollama tool_calls must be a list")

        tool_calls: List[ToolCall] = []
        for tc in raw_tool_calls:
            if not isinstance(tc, dict):
                raise LLMClientError("Ollama tool call must be an object")
            fn = tc.get("function") or {}
            if not isinstance(fn, dict):
                raise LLMClientError("Ollama function call must be an object")
            name = fn.get("name") or tc.get("name")
            args = fn.get("arguments") or tc.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"_raw": args}
            if not isinstance(args, dict):
                args = {"_value": args}
            tool_calls.append(ToolCall(name=name or "", arguments=args, call_id=tc.get("id")))

        if tool_calls:
            return LLMResponse(kind="tool_calls", tool_calls=tool_calls, content=content, raw=data)
        return LLMResponse(kind="final", tool_calls=[], content=content, raw=data)


class OpenAICompatibleClient:
    """OpenAI-style chat/completions client for compatible endpoints."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ):
        self.base_url = (base_url or _env("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or _env("OPENAI_API_KEY", "")
        self.model = model or _env("OPENAI_MODEL", "gpt-4o-mini")
        if not self.model:
            raise LLMClientError("OPENAI_MODEL is not set")

    def chat(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=_llm_request_timeout_seconds())
        except requests.RequestException as exc:
            raise LLMClientError(f"OpenAI-compatible request failed: {exc}") from exc

        if resp.status_code >= 400:
            raise LLMClientError(f"OpenAI-compatible error {resp.status_code}: {resp.text[:500]}")

        try:
            data = resp.json()
        except ValueError as exc:
            raise LLMClientError(f"OpenAI-compatible returned non-JSON response: {exc}") from exc

        if not isinstance(data, dict) or not isinstance(data.get("choices"), list) or not data["choices"]:
            raise LLMClientError("OpenAI-compatible response is missing choices")
        choices = data["choices"]
        if not isinstance(choices[0], dict):
            raise LLMClientError("OpenAI-compatible choice must be an object")
        msg = choices[0].get("message") or {}
        if not isinstance(msg, dict):
            raise LLMClientError("OpenAI-compatible response is missing a message object")
        content = msg.get("content") or ""
        if not isinstance(content, str):
            raise LLMClientError("OpenAI-compatible message content must be text")
        raw_tool_calls = msg.get("tool_calls") or []
        if not isinstance(raw_tool_calls, list):
            raise LLMClientError("OpenAI-compatible tool_calls must be a list")

        tool_calls: List[ToolCall] = []
        for tc in raw_tool_calls:
            if not isinstance(tc, dict):
                raise LLMClientError("OpenAI-compatible tool call must be an object")
            if not isinstance(tc.get("id"), str) or not tc["id"]:
                raise LLMClientError("OpenAI-compatible tool call is missing its id")
            fn = tc.get("function") or {}
            if not isinstance(fn, dict):
                raise LLMClientError("OpenAI-compatible function call must be an object")
            name = fn.get("name")
            args = fn.get("arguments") or "{}"
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"_raw": args}
            if not isinstance(args, dict):
                args = {"_value": args}
            tool_calls.append(ToolCall(name=name or "", arguments=args, call_id=tc.get("id")))

        if tool_calls:
            return LLMResponse(kind="tool_calls", tool_calls=tool_calls, content=content, raw=data)
        return LLMResponse(kind="final", tool_calls=[], content=content, raw=data)


class StubLLMClient:
    """Stub client for offline tests. Returns scripted responses in order."""

    def __init__(self, scripted_responses: List[LLMResponse]):
        self._responses = list(scripted_responses)
        self._i = 0

    def chat(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None) -> LLMResponse:
        if self._i >= len(self._responses):
            return LLMResponse(kind="final", tool_calls=[], content="")
        resp = self._responses[self._i]
        self._i += 1
        return resp


def get_llm_client(provider: Optional[str] = None):
    """Factory: choose provider from argument or LLM_PROVIDER env var.

    Supported: "ollama" (default), "openai_compatible".
    """
    provider_name = (provider or _env("LLM_PROVIDER", "ollama") or "ollama").strip().lower()
    if provider_name == "ollama":
        return OllamaClient()
    if provider_name in ("openai_compatible", "openai-compatible", "openai"):
        return OpenAICompatibleClient()
    raise LLMClientError(f"Unknown LLM_PROVIDER: {provider_name!r}. Use 'ollama' or 'openai_compatible'.")
