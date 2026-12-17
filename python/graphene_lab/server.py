"""
Standalone Python HTTP & Real-Time SSE Backend for Graphene Force-Field Discovery.
Mirrors the Express server routes (`/api/health`, `/api/llm-status`, `/api/agent-defect-loop`,
`/api/agent-defect-loop-stream`) and serves built static files cleanly on port 3000.
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

from .llm_provider import resolve_api_key, run_provider_tool_loop


ROOT_DIR = Path(__file__).resolve().parents[2]
COORDS_FILE = ROOT_DIR / "public" / "data" / "stem_coords.json"
DIST_DIR = ROOT_DIR / "dist"


def _load_atomic_mcp():
    py_dir = str(ROOT_DIR / "python")
    if py_dir not in sys.path:
        sys.path.insert(0, py_dir)
    import atomic_mcp_server  # type: ignore

    if not atomic_mcp_server.CTX.frames_raw and COORDS_FILE.exists():
        atomic_mcp_server.CTX.load_stem_json(COORDS_FILE)
    return atomic_mcp_server


class GrapheneRequestHandler(http.server.SimpleHTTPRequestHandler):
    def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/api/health":
            self._send_json(200, {"ok": True, "runtime": "python-stdlib"})
            return
        if self.path == "/api/llm-status":
            self._send_json(200, {
                "geminiConfigured": bool(resolve_api_key("gemini")),
                "openaiCompatibleConfigured": bool(resolve_api_key("openai_compatible")),
                "anthropicConfigured": bool(resolve_api_key("anthropic")),
                "ollamaDefaultUrl": os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
            })
            return
        super().do_GET()

    def do_POST(self) -> None:
        if self.path not in ("/api/agent-defect-loop", "/api/agent-defect-loop-stream"):
            self._send_json(404, {"error": "Not found"})
            return

        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        provider = str(body.get("provider", "gemini"))
        model = str(body.get("model", ""))
        base_url = body.get("baseUrl")
        frame_idx = int(body.get("frameIdx", 0))
        anchor_si_idx = int(body.get("anchorSiIdx", 0))
        temp_k = float(body.get("tempK", 1200.0))

        mcp_mod = _load_atomic_mcp()
        from agentic_mace_loop import TOOL_DECLARATIONS, TOOL_REGISTRY  # type: ignore

        is_stream = self.path == "/api/agent-defect-loop-stream"
        if is_stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

        def _emit(event: str, payload: Dict[str, Any]) -> None:
            if not is_stream:
                return
            chunk = f"event: {event}\ndata: {json.dumps(payload)}\n\n".encode("utf-8")
            self.wfile.write(chunk)
            self.wfile.flush()

        def _exec(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
            fn = TOOL_REGISTRY.get(name)
            return fn(**args) if fn else {"error": f"Unknown tool: {name}"}

        sys_inst = (
            "You are a computational microscopy scientist operating an Atomic-MCP + MACE server. "
            "Use inspect_outlier_si_sites, draw_bounding_box, extract_defect_supercell, relax_z_only_mlip "
            "(fixing xy columns), run_defect_zoom_md, and commit_calibrated_cutoff."
        )
        prompt = f"Analyze frame {frame_idx}, Si index {anchor_si_idx} at {temp_k} K and commit calibrated cutoffs."
        try:
            res = run_provider_tool_loop(
                provider=provider,
                model=model,
                base_url=base_url,
                system_instruction=sys_inst,
                user_prompt=prompt,
                tool_declarations=TOOL_DECLARATIONS,
                tool_executor=_exec,
                on_event=_emit if is_stream else None,
            )
            if is_stream:
                _emit("done", res)
            else:
                self._send_json(200, res)
        except Exception as exc:
            if is_stream:
                _emit("error", {"error": str(exc)})
            else:
                self._send_json(500, {"error": str(exc)})


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Python backend for Graphene Force-Field Discovery")
    parser.add_argument("--port", type=int, default=3000)
    args = parser.parse_args()
    os.chdir(str(DIST_DIR if DIST_DIR.exists() else ROOT_DIR))
    server = http.server.ThreadingHTTPServer(("0.0.0.0", args.port), GrapheneRequestHandler)
    print(f"Python Graphene Lab server running on http://localhost:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
