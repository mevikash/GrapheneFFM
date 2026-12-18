"""
Standalone Python server: serves the built web app (dist/) and the agentic MACE API on one port.

For the GPU-box setup use ``python -m graphene_lab.agent.server`` instead and let the Node dev
server proxy /api/agent/* to it.
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
from pathlib import Path
from typing import Any, Dict

from .agent.server import AgentHandler
from .llm_provider import resolve_api_key

ROOT_DIR = Path(__file__).resolve().parents[2]
DIST_DIR = ROOT_DIR / "dist"


class GrapheneRequestHandler(AgentHandler):
    def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
        self._json(code, payload)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path.startswith("/api/agent/"):
            super().do_GET()
            return
        if path == "/api/health":
            self._send_json(200, {"ok": True, "runtime": "python-stdlib"})
            return
        if path == "/api/llm-status":
            self._send_json(200, {
                "geminiConfigured": bool(resolve_api_key("gemini")),
                "openaiConfigured": bool(resolve_api_key("openai_compatible")),
                "anthropicConfigured": bool(resolve_api_key("anthropic")),
                "ollamaBaseUrl": os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
            })
            return
        self._serve_static(path)

    def _serve_static(self, path: str) -> None:
        base = DIST_DIR if DIST_DIR.exists() else ROOT_DIR
        rel = path.lstrip("/") or "index.html"
        target = (base / rel).resolve()
        if base.resolve() not in target.parents and target != base.resolve():
            self._send_json(403, {"error": "forbidden"})
            return
        if not target.is_file():
            target = base / "index.html"
        if not target.is_file():
            self._send_json(404, {"error": "not found"})
            return
        ctype = {
            ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css",
            ".json": "application/json", ".svg": "image/svg+xml", ".png": "image/png", ".bin": "application/octet-stream",
        }.get(target.suffix, "application/octet-stream")
        raw = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Python backend for Graphene Force-Field Discovery")
    parser.add_argument("--port", type=int, default=3000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    server = http.server.ThreadingHTTPServer((args.host, args.port), GrapheneRequestHandler)
    print(f"Python Graphene Lab server running on http://{args.host}:{args.port}")
    print(json.dumps({"dist": str(DIST_DIR), "exists": DIST_DIR.exists()}))
    server.serve_forever()


if __name__ == "__main__":
    main()
