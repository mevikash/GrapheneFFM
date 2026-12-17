"""
Provider-Independent BYO-LLM Tool-Calling Client for Python
Supports:
  - 'gemini'            (Google Gemini generateContent REST API)
  - 'openai_compatible' (OpenAI, OpenRouter, DeepSeek, Groq, vLLM /chat/completions)
  - 'anthropic'         (Anthropic Messages API)
  - 'ollama'            (Local Ollama /api/chat tool calling)

Uses Python stdlib `urllib` so zero third-party LLM SDK installation is strictly required,
while allowing custom API keys (`--api-key` or environment variables) and custom Base URLs.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, List, Optional


DEFAULT_MODELS: Dict[str, str] = {
    "gemini": "gemini-3.5-flash-lite",
    "openai_compatible": "gpt-4o-mini",
    "anthropic": "claude-3-5-sonnet-latest",
    "ollama": "llama3.1",
}


def validate_safe_http_url(url_str: str) -> str:
    parsed = urllib.parse.urlparse(url_str.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("base_url must be a valid http:// or https:// URL.")
    return parsed.geturl().rstrip("/")


def resolve_api_key(provider: str, explicit_key: Optional[str] = None) -> str:
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    if provider == "gemini":
        return os.environ.get("LLM_API_KEY") or os.environ.get("GEMINI_API_KEY") or ""
    if provider == "openai_compatible":
        return os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    if provider == "anthropic":
        return os.environ.get("LLM_API_KEY") or os.environ.get("ANTHROPIC_API_KEY") or ""
    return ""


def _http_post_json(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: int = 45) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"LLM API HTTP {err.code}: {body}") from err


def run_provider_tool_loop(
    provider: str,
    model: str,
    system_instruction: str,
    user_prompt: str,
    tool_declarations: List[Dict[str, Any]],
    tool_executor: Callable[[str, Dict[str, Any]], Dict[str, Any]],
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    max_turns: int = 6,
    on_event: Optional[Callable[[str, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Execute a multi-turn function-calling loop across any supported LLM provider."""
    provider = provider if provider in DEFAULT_MODELS else "gemini"
    model = (model or "").strip() or DEFAULT_MODELS[provider]
    key = resolve_api_key(provider, api_key)
    if provider != "ollama" and not key:
        raise RuntimeError(f"Missing API key for provider '{provider}'. Supply --api-key or set environment variable.")

    turns_trace: List[Dict[str, Any]] = []
    final_narrative = ""

    if provider == "gemini":
        endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(model)}:generateContent?key={urllib.parse.quote(key)}"
        contents: List[Dict[str, Any]] = [{"role": "user", "parts": [{"text": user_prompt}]}]
        gemini_tools = [{"functionDeclarations": [
            {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}
            for t in tool_declarations
        ]}]
        for turn in range(1, max_turns + 1):
            data = _http_post_json(
                endpoint,
                {},
                {"systemInstruction": {"parts": [{"text": system_instruction}]}, "contents": contents, "tools": gemini_tools},
            )
            parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts")) or []
            calls = [p["functionCall"] for p in parts if "functionCall" in p]
            thoughts = [p.get("text", "") for p in parts if "text" in p and p.get("text")]
            if not calls:
                final_narrative = "\n".join(thoughts)
                turns_trace.append({"turn": turn, "thoughts": thoughts, "calls": [], "assistantText": final_narrative})
                if on_event:
                    on_event("assistant_message", {"turn": turn, "text": final_narrative})
                break

            contents.append({"role": "model", "parts": parts})
            resp_parts = []
            turn_calls = []
            for fc in calls:
                name = fc["name"]
                args = dict(fc.get("args") or {})
                result = tool_executor(name, args)
                rec = {"tool": name, "arguments": args, "result": result}
                turn_calls.append(rec)
                if on_event:
                    on_event("tool_result", {"turn": turn, **rec})
                resp_parts.append({"functionResponse": {"name": name, "response": {"result": result}}})
            turns_trace.append({"turn": turn, "thoughts": thoughts, "calls": turn_calls})
            contents.append({"role": "user", "parts": resp_parts})

    elif provider == "openai_compatible":
        base = validate_safe_http_url(base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1")
        endpoint = f"{base}/chat/completions"
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_prompt},
        ]
        oai_tools = [
            {"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}}
            for t in tool_declarations
        ]
        for turn in range(1, max_turns + 1):
            data = _http_post_json(
                endpoint,
                {"Authorization": f"Bearer {key}"},
                {"model": model, "messages": messages, "tools": oai_tools, "temperature": 0.15},
            )
            msg = ((data.get("choices") or [{}])[0].get("message")) or {}
            tool_calls = msg.get("tool_calls") or []
            content_text = msg.get("content") or ""
            if not tool_calls:
                final_narrative = content_text
                turns_trace.append({"turn": turn, "thoughts": [content_text] if content_text else [], "calls": [], "assistantText": final_narrative})
                if on_event:
                    on_event("assistant_message", {"turn": turn, "text": final_narrative})
                break

            messages.append(msg)
            turn_calls = []
            for idx, tc in enumerate(tool_calls):
                fn = tc.get("function") or {}
                name = fn.get("name", "")
                raw_args = fn.get("arguments") or "{}"
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                result = tool_executor(name, args)
                rec = {"tool": name, "arguments": args, "result": result}
                turn_calls.append(rec)
                if on_event:
                    on_event("tool_result", {"turn": turn, **rec})
                messages.append({"role": "tool", "tool_call_id": tc.get("id", f"call_{turn}_{idx}"), "content": json.dumps(result)})
            turns_trace.append({"turn": turn, "thoughts": [content_text] if content_text else [], "calls": turn_calls})

    elif provider == "anthropic":
        base = validate_safe_http_url(base_url or "https://api.anthropic.com")
        endpoint = f"{base}/v1/messages"
        messages = [{"role": "user", "content": user_prompt}]
        ant_tools = [
            {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
            for t in tool_declarations
        ]
        for turn in range(1, max_turns + 1):
            data = _http_post_json(
                endpoint,
                {"x-api-key": key, "anthropic-version": "2023-06-01"},
                {"model": model, "max_tokens": 1800, "system": system_instruction, "messages": messages, "tools": ant_tools},
            )
            blocks = data.get("content") or []
            tool_uses = [b for b in blocks if b.get("type") == "tool_use"]
            texts = [b.get("text", "") for b in blocks if b.get("type") == "text" and b.get("text")]
            if not tool_uses:
                final_narrative = "\n".join(texts)
                turns_trace.append({"turn": turn, "thoughts": texts, "calls": [], "assistantText": final_narrative})
                if on_event:
                    on_event("assistant_message", {"turn": turn, "text": final_narrative})
                break

            messages.append({"role": "assistant", "content": blocks})
            tool_res_blocks = []
            turn_calls = []
            for tu in tool_uses:
                name = tu["name"]
                args = dict(tu.get("input") or {})
                result = tool_executor(name, args)
                rec = {"tool": name, "arguments": args, "result": result}
                turn_calls.append(rec)
                if on_event:
                    on_event("tool_result", {"turn": turn, **rec})
                tool_res_blocks.append({"type": "tool_result", "tool_use_id": tu["id"], "content": json.dumps(result)})
            turns_trace.append({"turn": turn, "thoughts": texts, "calls": turn_calls})
            messages.append({"role": "user", "content": tool_res_blocks})

    else:  # ollama
        base = validate_safe_http_url(base_url or os.environ.get("OLLAMA_BASE_URL") or "http://localhost:11434")
        endpoint = f"{base}/api/chat"
        messages = [{"role": "system", "content": system_instruction}, {"role": "user", "content": user_prompt}]
        o_tools = [
            {"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}}
            for t in tool_declarations
        ]
        for turn in range(1, max_turns + 1):
            data = _http_post_json(endpoint, {}, {"model": model, "stream": False, "messages": messages, "tools": o_tools})
            msg = data.get("message") or {}
            tool_calls = msg.get("tool_calls") or []
            content_text = msg.get("content") or ""
            if not tool_calls:
                final_narrative = content_text
                turns_trace.append({"turn": turn, "thoughts": [content_text] if content_text else [], "calls": [], "assistantText": final_narrative})
                if on_event:
                    on_event("assistant_message", {"turn": turn, "text": final_narrative})
                break

            messages.append(msg)
            turn_calls = []
            for tc in tool_calls:
                fn = tc.get("function") or {}
                name = fn.get("name", "")
                raw_args = fn.get("arguments") or {}
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                result = tool_executor(name, args)
                rec = {"tool": name, "arguments": args, "result": result}
                turn_calls.append(rec)
                if on_event:
                    on_event("tool_result", {"turn": turn, **rec})
                messages.append({"role": "tool", "content": json.dumps(result)})
            turns_trace.append({"turn": turn, "thoughts": [content_text] if content_text else [], "calls": turn_calls})

    return {"provider": provider, "model": model, "turns": turns_trace, "finalNarrative": final_narrative}
