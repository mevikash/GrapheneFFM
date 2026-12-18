"""
Provider-agnostic multi-turn tool-calling loop for the agent session.

Each provider adapter keeps its own message history and exposes ``step(tool_results)`` which
returns the assistant's text (its visible reasoning) and the tool calls it requested. The loop
captures every turn into the session trace and stops on ``finish_run``, cancellation, the
turn limit or the wall-clock limit.
"""

from __future__ import annotations

import json
import os
import time
import urllib.parse
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from ..llm_provider import DEFAULT_MODELS, _http_post_json, resolve_api_key, validate_safe_http_url
from .session import TOOL_SPECS, AgentSession, initial_user_prompt, system_prompt, tool_result_json


@dataclass
class ToolCall:
    call_id: str
    name: str
    arguments: Dict[str, Any]


class LlmClient:
    provider = "base"
    model = ""

    def start(self, system: str, user: str, tools: List[Dict[str, Any]]) -> None:
        raise NotImplementedError

    def step(self, results: List[Tuple[ToolCall, str]]) -> Tuple[List[str], List[ToolCall]]:
        raise NotImplementedError

    def nudge(self, text: str) -> None:
        raise NotImplementedError


class GeminiClient(LlmClient):
    provider = "gemini"

    def __init__(self, model: str, api_key: str, timeout: int = 120) -> None:
        self.model = model
        self.key = api_key
        self.timeout = timeout

    def start(self, system, user, tools):
        self.system = system
        self.contents: List[Dict[str, Any]] = [{"role": "user", "parts": [{"text": user}]}]
        self.tools = [{"functionDeclarations": [{"name": t["name"], "description": t["description"], "parameters": _gemini_schema(t["parameters"])} for t in tools]}]

    def _call(self):
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{urllib.parse.quote(self.model)}:generateContent?key={urllib.parse.quote(self.key)}"
        )
        data = _http_post_json(
            url,
            {},
            {"systemInstruction": {"parts": [{"text": self.system}]}, "contents": self.contents, "tools": self.tools},
            timeout=self.timeout,
        )
        parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts")) or []
        self.contents.append({"role": "model", "parts": parts or [{"text": ""}]})
        texts = [p["text"] for p in parts if p.get("text")]
        calls = [ToolCall(f"g{len(self.contents)}_{i}", p["functionCall"]["name"], dict(p["functionCall"].get("args") or {})) for i, p in enumerate(parts) if "functionCall" in p]
        return texts, calls

    def step(self, results):
        if results:
            self.contents.append({"role": "user", "parts": [{"functionResponse": {"name": c.name, "response": {"result": json.loads(r)}}} for c, r in results]})
        return self._call()

    def nudge(self, text):
        self.contents.append({"role": "user", "parts": [{"text": text}]})


class OpenAICompatClient(LlmClient):
    provider = "openai_compatible"

    def __init__(self, model: str, api_key: str, base_url: str, provider: str = "openai_compatible", timeout: int = 120) -> None:
        self.model = model
        self.key = api_key
        self.base = base_url
        self.provider = provider
        self.timeout = timeout

    def start(self, system, user, tools):
        self.messages: List[Dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        self.tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}} for t in tools]

    def step(self, results):
        for c, r in results:
            self.messages.append({"role": "tool", "tool_call_id": c.call_id, "content": r})
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        data = _http_post_json(
            f"{self.base}/chat/completions",
            headers,
            {"model": self.model, "messages": self.messages, "tools": self.tools, "tool_choice": "auto", "temperature": 0.2},
            timeout=self.timeout,
        )
        msg = ((data.get("choices") or [{}])[0].get("message")) or {}
        self.messages.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")} | {"role": "assistant"})
        texts = [msg["content"]] if msg.get("content") else []
        calls = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            raw = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw) if isinstance(raw, str) else dict(raw)
            except json.JSONDecodeError:
                args = {"__unparseable_arguments__": str(raw)[:400]}
            calls.append(ToolCall(tc.get("id") or f"call_{i}", fn.get("name", ""), args))
        return texts, calls

    def nudge(self, text):
        self.messages.append({"role": "user", "content": text})


class AnthropicClient(LlmClient):
    provider = "anthropic"

    def __init__(self, model: str, api_key: str, base_url: str, timeout: int = 180) -> None:
        self.model = model
        self.key = api_key
        self.base = base_url
        self.timeout = timeout

    def start(self, system, user, tools):
        self.system = system
        self.messages: List[Dict[str, Any]] = [{"role": "user", "content": user}]
        self.tools = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools]
        self._pending_text: Optional[str] = None

    def step(self, results):
        if results:
            blocks: List[Dict[str, Any]] = [{"type": "tool_result", "tool_use_id": c.call_id, "content": r} for c, r in results]
            if self._pending_text:
                blocks.append({"type": "text", "text": self._pending_text})
                self._pending_text = None
            self.messages.append({"role": "user", "content": blocks})
        elif self._pending_text:
            self.messages.append({"role": "user", "content": self._pending_text})
            self._pending_text = None
        data = _http_post_json(
            f"{self.base}/v1/messages",
            {"x-api-key": self.key, "anthropic-version": "2023-06-01"},
            {"model": self.model, "max_tokens": 4096, "system": self.system, "messages": self.messages, "tools": self.tools},
            timeout=self.timeout,
        )
        blocks = data.get("content") or []
        self.messages.append({"role": "assistant", "content": blocks})
        texts = [b["text"] for b in blocks if b.get("type") == "text" and b.get("text")]
        calls = [ToolCall(b["id"], b["name"], dict(b.get("input") or {})) for b in blocks if b.get("type") == "tool_use"]
        return texts, calls

    def nudge(self, text):
        self._pending_text = text


def _gemini_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    if not schema.get("properties"):
        return {"type": "object", "properties": {}}
    return schema


def make_client(provider: str, model: str = "", base_url: Optional[str] = None, api_key: Optional[str] = None) -> LlmClient:
    if provider == "scripted" and os.environ.get("AGENT_ALLOW_SCRIPTED") == "1":
        from .demo_client import ScriptedDemoClient

        return ScriptedDemoClient()
    provider = provider if provider in DEFAULT_MODELS else "gemini"
    model = (model or "").strip() or os.environ.get("LLM_MODEL") or DEFAULT_MODELS[provider]
    if provider == "ollama":
        base = validate_safe_http_url(base_url or os.environ.get("OLLAMA_BASE_URL") or "http://localhost:11434/v1")
        if not base.rstrip("/").endswith("/v1"):
            base = base.rstrip("/") + "/v1"
        return OpenAICompatClient(model, api_key or os.environ.get("LLM_API_KEY", ""), base, provider="ollama")
    key = resolve_api_key(provider, api_key)
    if not key:
        hint = {"gemini": "GEMINI_API_KEY", "openai_compatible": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}[provider]
        raise RuntimeError(f"Provider '{provider}' needs {hint} (or LLM_API_KEY) in the agent server environment.")
    if provider == "gemini":
        return GeminiClient(model, key)
    if provider == "anthropic":
        return AnthropicClient(model, key, validate_safe_http_url(base_url or "https://api.anthropic.com"))
    return OpenAICompatClient(model, key, validate_safe_http_url(base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"))


def run_agent(
    session: AgentSession,
    client: LlmClient,
    max_turns: Optional[int] = None,
    max_wall_s: Optional[float] = None,
    initial_prompt: Optional[str] = None,
    turn_offset: int = 0,
) -> Dict[str, Any]:
    """Drive the LLM tool loop. A resumed run passes its briefing as initial_prompt and continues turn numbering."""
    max_turns = int(max_turns or min(400, 14 + 8 * session.max_rois))
    max_wall_s = float(max_wall_s or float(os.environ.get("AGENT_MAX_WALL_S", "5400")))
    session.llm_meta = {"provider": client.provider, "model": client.model, "max_turns": max_turns, "max_wall_s": max_wall_s}
    session.emit("status", {"message": f"Agent started with {client.provider} ({client.model}); backend={session.backend}", "run_id": session.run_id, "budget": session.budget_state(), "simulation_backend": session.backend_info})
    t0 = time.time()
    turns_before = len(session.turns)
    client.start(system_prompt(session), initial_prompt or initial_user_prompt(session), TOOL_SPECS)
    pending: List[Tuple[ToolCall, str]] = []
    nudges = 0
    stop_reason = "turn_limit"
    try:
        for turn in range(turn_offset + 1, turn_offset + max_turns + 1):
            if session.cancelled.is_set():
                stop_reason = "cancelled"
                break
            if time.time() - t0 > max_wall_s:
                stop_reason = "wall_clock_limit"
                break
            texts, calls = client.step(pending)
            pending = []
            turn_rec = {"turn": turn, "assistant_text": texts, "calls": [{"tool": c.name, "arguments": c.arguments} for c in calls], "at": datetime.now(timezone.utc).isoformat()}
            session.turns.append(turn_rec)
            session.emit("turn", turn_rec)
            if not calls:
                if session.finished:
                    stop_reason = "finished"
                    break
                if nudges >= 2:
                    stop_reason = "model_stopped_without_finish_run"
                    break
                nudges += 1
                client.nudge(
                    "You have not called finish_run. If ROIs remain within budget, continue with tool calls; "
                    "otherwise submit findings for every simulated ROI and call finish_run."
                )
                continue
            for c in calls:
                res = session.execute(c.name, c.arguments, turn)
                pending.append((c, tool_result_json(res)))
                if session.cancelled.is_set():
                    break
            if session.finished:
                texts2, _ = client.step(pending)
                pending = []
                if texts2:
                    session.turns.append({"turn": turn + 1, "assistant_text": texts2, "calls": [], "at": datetime.now(timezone.utc).isoformat()})
                    session.emit("turn", session.turns[-1])
                stop_reason = "finished"
                break
    except Exception as exc:  # noqa: BLE001
        session.error = f"{type(exc).__name__}: {exc}"
        stop_reason = "error"
    session.finished_at = datetime.now(timezone.utc).isoformat()
    session.llm_meta["stop_reason"] = stop_reason
    session.llm_meta["wall_time_s"] = round(time.time() - t0, 2)
    session.llm_meta["turns_used"] = len(session.turns) - turns_before
    return session.report()
