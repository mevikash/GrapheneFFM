"""
HTTP + SSE server for the agentic MACE workflow (stdlib only).

Endpoints
  GET  /api/agent/health                  backend, MACE/CUDA status, provider keys, default budget
  POST /api/agent/run-stream              start a run and stream events (text/event-stream);
                                          with "resumeFrom": <run_id> it continues a saved run
  POST /api/agent/runs/{run_id}/cancel    cancel a running run
  GET  /api/agent/runs                    list persisted and active runs (summaries)
  GET  /api/agent/runs/{run_id}/state      full report for loading into the UI (live snapshot if active)
  GET  /api/agent/runs/{run_id}/report.json
  GET  /api/agent/runs/{run_id}/report.html

Runs keep going if the browser disconnects (reload, closed tab) so they can be re-loaded via
/state; set AGENT_CANCEL_ON_DISCONNECT=1 to cancel instead. Reports are checkpointed to disk after
every simulation, finding and cutoff.

Run on the GPU box:  python -m graphene_lab.agent.server --host 127.0.0.1 --port 8765
and tunnel:          ssh -N -L 8765:localhost:8765 user@gpu-host
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..llm_provider import resolve_api_key
from .loop import make_client, run_agent
from .report import render_html
from .session import AgentSession, resume_user_prompt
from .simulation import active_backend, describe_backend, mace_status

RUNS_DIR = Path(os.environ.get("AGENT_RUNS_DIR", Path(__file__).resolve().parents[2] / "runs"))
ACTIVE: Dict[str, AgentSession] = {}
_RUN_ID = re.compile(r"^[A-Za-z0-9_\-]{6,80}$")
MAX_BODY = 4 * 1024 * 1024
_SUMMARIES: Dict[str, Tuple[float, Dict[str, Any]]] = {}
CHECKPOINT_EVENTS = {"ledger_record", "finding", "cutoff"}


def default_budget(max_si_in_any_frame: Optional[int] = None) -> int:
    if max_si_in_any_frame:
        return int(max_si_in_any_frame)
    return int(os.environ.get("AGENT_DEFAULT_MAX_ROIS", "29"))


def persist(report: Dict[str, Any]) -> Path:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    d = RUNS_DIR / report["run_id"]
    d.mkdir(exist_ok=True)
    (d / "report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    (d / "report.html").write_text(render_html(report), encoding="utf-8")
    return d


def summarize(report: Dict[str, Any]) -> Dict[str, Any]:
    llm = report.get("llm") or {}
    frame = report.get("frame") or {}
    budget = report.get("budget") or {}
    return {
        "run_id": report.get("run_id"),
        "resumed_from": report.get("resumed_from"),
        "status": report.get("status"),
        "started_at": report.get("started_at"),
        "finished_at": report.get("finished_at"),
        "frame_idx": frame.get("frame_idx"),
        "provider": llm.get("provider"),
        "model": llm.get("model"),
        "backend": (report.get("simulation_backend") or {}).get("backend"),
        "n_rois": len(report.get("rois") or []),
        "n_findings": len([f for f in report.get("findings") or [] if f.get("type") == "finding"]),
        "simulations_run": budget.get("simulations_run"),
    }


def live_report(sess: AgentSession) -> Dict[str, Any]:
    # The run thread mutates the session while we read it; retry on a concurrent-modification error.
    for _ in range(5):
        try:
            rep = sess.report()
            break
        except RuntimeError:
            continue
    else:
        raise RuntimeError("session busy, try again")
    if rep["status"] == "incomplete":
        rep["status"] = "running"
    return rep


def list_runs() -> List[Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if RUNS_DIR.exists():
        for d in sorted(RUNS_DIR.iterdir(), reverse=True)[:100]:
            f = d / "report.json"
            if not f.exists():
                continue
            mtime = f.stat().st_mtime
            cached = _SUMMARIES.get(d.name)
            if not cached or cached[0] != mtime:
                try:
                    cached = (mtime, summarize(json.loads(f.read_text(encoding="utf-8"))))
                except (OSError, ValueError):
                    continue
                _SUMMARIES[d.name] = cached
            out[d.name] = dict(cached[1])
    for rid, sess in list(ACTIVE.items()):
        out[rid] = {
            **out.get(rid, {}),
            "run_id": rid,
            "resumed_from": sess.resumed_from,
            "status": "running",
            "started_at": sess.started_at,
            "frame_idx": sess.frame_idx,
            "provider": sess.llm_meta.get("provider"),
            "model": sess.llm_meta.get("model"),
            "backend": sess.backend,
            "n_rois": len(sess.rois),
            "simulations_run": sess.budget_state().get("simulations_run"),
        }
    return sorted(out.values(), key=lambda r: str(r.get("started_at") or ""), reverse=True)


def validate_run_request(body: Dict[str, Any]) -> Dict[str, Any]:
    atoms = body.get("frameAtoms")
    if not isinstance(atoms, list) or not (10 <= len(atoms) <= 8000):
        raise ValueError("frameAtoms must be a list of 10-8000 {row, col, species} entries")
    clean = []
    for a in atoms:
        if not isinstance(a, dict):
            raise ValueError("malformed atom entry")
        r, c = float(a.get("row")), float(a.get("col"))
        if not (-100 <= r <= 4096 and -100 <= c <= 4096):
            raise ValueError("atom coordinate out of range")
        clean.append({"row": r, "col": c, "species": 1 if float(a.get("species", 0)) >= 0.5 else 0})
    apx = float(body.get("angstromPerPx", 0))
    if not (0.02 <= apx <= 1.0):
        raise ValueError("angstromPerPx must be in [0.02, 1.0]")
    frame_idx = int(body.get("frameIdx", 0))
    max_rois = int(body.get("maxRois") or default_budget())
    if not (1 <= max_rois <= 500):
        raise ValueError("maxRois must be in [1, 500]")
    max_sims = int(body.get("maxSimsPerRoi") or 4)
    if not (1 <= max_sims <= 20):
        raise ValueError("maxSimsPerRoi must be in [1, 20]")
    max_atoms = int(body.get("maxAtoms") or 400)
    if not (20 <= max_atoms <= 2000):
        raise ValueError("maxAtoms must be in [20, 2000]")
    inten = body.get("intensities")
    if inten is not None and (not isinstance(inten, list) or len(inten) != len(clean)):
        inten = None
    llm = body.get("llm") or {}
    resume_from = body.get("resumeFrom")
    if resume_from is not None and (not isinstance(resume_from, str) or not _RUN_ID.match(resume_from)):
        raise ValueError("resumeFrom must be a run id")
    return {
        "resume_from": resume_from,
        "frame_atoms": clean,
        "angstrom_per_px": apx,
        "frame_idx": frame_idx,
        "max_rois": max_rois,
        "max_sims": max_sims,
        "max_atoms": max_atoms,
        "intensities": [float(v) for v in inten] if inten else None,
        "image_px": int(body.get("imagePx") or 512),
        "objective": str(body.get("objectiveNote") or "")[:600],
        "provider": str(llm.get("provider") or os.environ.get("LLM_PROVIDER") or "gemini"),
        "model": str(llm.get("model") or ""),
        "base_url": (str(llm["baseUrl"]) if llm.get("baseUrl") else None),
    }


class AgentHandler(http.server.BaseHTTPRequestHandler):
    server_version = "GrapheneAgent/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:  # quieter logs
        if os.environ.get("AGENT_HTTP_LOG"):
            super().log_message(fmt, *args)

    def _json(self, code: int, payload: Any) -> None:
        raw = json.dumps(payload, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _file(self, path: Path, mime: str, download_name: str) -> None:
        if not path.exists():
            self._json(404, {"error": "not found"})
            return
        raw = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/api/agent/health":
            try:
                backend = active_backend()
                info = describe_backend(backend)
            except RuntimeError as exc:
                backend, info = "unavailable", {"error": str(exc)}
            self._json(200, {
                "ok": True,
                "backend": backend,
                "backendInfo": info,
                "mace": mace_status(),
                "providers": {
                    "gemini": bool(resolve_api_key("gemini")),
                    "openai_compatible": bool(resolve_api_key("openai_compatible")),
                    "anthropic": bool(resolve_api_key("anthropic")),
                    "ollama": True,
                },
                "scriptedDemo": os.environ.get("AGENT_ALLOW_SCRIPTED") == "1",
                "defaultProvider": os.environ.get("LLM_PROVIDER", "gemini"),
                "defaultModel": os.environ.get("LLM_MODEL", ""),
                "activeRuns": list(ACTIVE),
            })
            return
        if path == "/api/agent/runs":
            self._json(200, {"runs": list_runs()})
            return
        m = re.match(r"^/api/agent/runs/([^/]+)/state$", path)
        if m and _RUN_ID.match(m.group(1)):
            rid = m.group(1)
            sess = ACTIVE.get(rid)
            if sess:
                try:
                    self._json(200, live_report(sess))
                except RuntimeError as exc:
                    self._json(503, {"error": str(exc)})
                return
            f = RUNS_DIR / rid / "report.json"
            if not f.exists():
                self._json(404, {"error": "not found"})
                return
            raw = f.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        m = re.match(r"^/api/agent/runs/([^/]+)/report\.(json|html)$", path)
        if m and _RUN_ID.match(m.group(1)):
            rid, ext = m.group(1), m.group(2)
            mime = "application/json" if ext == "json" else "text/html; charset=utf-8"
            self._file(RUNS_DIR / rid / f"report.{ext}", mime, f"{rid}.{ext}")
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        m = re.match(r"^/api/agent/runs/([^/]+)/cancel$", path)
        if m:
            sess = ACTIVE.get(m.group(1))
            if sess:
                sess.cancelled.set()
            self._json(200, {"cancelled": bool(sess)})
            return
        if path != "/api/agent/run-stream":
            self._json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_BODY:
            self._json(413, {"error": "request body missing or too large"})
            return
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            req = validate_run_request(body)
            client = make_client(req["provider"], req["model"], req["base_url"])
        except (ValueError, TypeError, json.JSONDecodeError, RuntimeError) as exc:
            self._json(400, {"error": str(exc)})
            return
        parent: Optional[Dict[str, Any]] = None
        if req["resume_from"]:
            rid = req["resume_from"]
            if rid in ACTIVE:
                self._json(409, {"error": f"run {rid} is still active; stop it before resuming"})
                return
            f = RUNS_DIR / rid / "report.json"
            if not f.exists():
                self._json(404, {"error": f"no saved report for run {rid}"})
                return
            try:
                parent = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                self._json(400, {"error": f"saved report for {rid} is unreadable: {exc}"})
                return
            if (parent.get("frame") or {}).get("frame_idx") != req["frame_idx"]:
                self._json(400, {"error": f"run {rid} was on frame {(parent.get('frame') or {}).get('frame_idx')}; send that frame's atoms"})
                return

        lock = threading.Lock()
        client_gone = threading.Event()
        cancel_on_disconnect = os.environ.get("AGENT_CANCEL_ON_DISCONNECT") == "1"
        holder: Dict[str, AgentSession] = {}

        def emit(event: str, payload: Dict[str, Any]) -> None:
            if event in CHECKPOINT_EVENTS and "sess" in holder:
                try:
                    persist(holder["sess"].report())
                except Exception:  # noqa: BLE001 - a failed checkpoint must not kill the run
                    pass
            if client_gone.is_set():
                return
            chunk = f"event: {event}\ndata: {json.dumps(payload, default=str)}\n\n".encode("utf-8")
            with lock:
                try:
                    self.wfile.write(chunk)
                    self.wfile.flush()
                except ConnectionError:
                    client_gone.set()
                    if cancel_on_disconnect:
                        raise

        try:
            sess = AgentSession(
                frame_atoms=req["frame_atoms"],
                angstrom_per_px=req["angstrom_per_px"],
                frame_idx=req["frame_idx"],
                max_rois=req["max_rois"],
                max_sims_per_roi=req["max_sims"],
                max_atoms=req["max_atoms"],
                intensities=req["intensities"],
                image_px=req["image_px"],
                objective_note=req["objective"],
                emit=emit,
            )
            if parent is not None:
                sess.restore_from_report(parent)
                done = sess.budget_state()["rois_simulated"]
                if done > sess.max_rois:
                    raise ValueError(f"maxRois ({sess.max_rois}) is below the {done} ROIs this run already simulated")
        except ValueError as exc:
            self._json(400, {"error": str(exc)})
            return
        except Exception as exc:  # noqa: BLE001
            self._json(500, {"error": f"{type(exc).__name__}: {exc}"})
            return

        # Session is built (and restored, for a resume) before committing to an event stream.
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        ACTIVE[sess.run_id] = sess
        try:
            emit("run_started", {
                "run_id": sess.run_id,
                "resumed_from": sess.resumed_from,
                "budget": sess.budget_state(),
                "simulation_backend": sess.backend_info,
                "frame_overview": sess.overview,
            })
            if parent is not None:
                # Replay before checkpointing is enabled, so restored state is not re-persisted per event.
                sess.replay_events()
                emit("status", {"message": f"Resumed from {sess.resumed_from}: {len(sess.rois)} ROIs, {len(sess.ledger.records())} ledger records restored and verified", "budget": sess.budget_state()})
            holder["sess"] = sess
            if parent is not None:
                last_turn = max((int(t.get("turn", 0)) for t in sess.turns), default=0)
                report = run_agent(sess, client, initial_prompt=resume_user_prompt(sess), turn_offset=last_turn)
            else:
                report = run_agent(sess, client)
            persist(report)
            emit("complete", {
                "run_id": sess.run_id,
                "status": report["status"],
                "integrity": report["integrity"],
                "site_reviews": report["site_reviews"],
                "findings": report["findings"],
                "cutoffs": report["cutoffs"],
                "final_summary": report["final_summary"],
                "llm": report["llm"],
                "report_json_url": f"/api/agent/runs/{sess.run_id}/report.json",
                "report_html_url": f"/api/agent/runs/{sess.run_id}/report.html",
            })
        except ConnectionError:
            sess.cancelled.set()
            persist(sess.report())
        except Exception as exc:  # noqa: BLE001
            sess.error = f"{type(exc).__name__}: {exc}"
            persist(sess.report())
            try:
                emit("error", {"error": sess.error, "run_id": sess.run_id})
            except Exception:  # noqa: BLE001
                pass
        finally:
            ACTIVE.pop(sess.run_id, None)


def main() -> None:
    ap = argparse.ArgumentParser(description="Agentic MACE defect workflow server")
    ap.add_argument("--host", default=os.environ.get("AGENT_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("AGENT_PORT", "8765")))
    args = ap.parse_args()
    st = mace_status()
    try:
        backend = active_backend()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"[agent] backend={backend} mace={st['mace']} device={st['device']} gpu={st.get('gpu')} err={st['error']}")
    if backend == "mace":
        print("[agent] warming up MACE model ...")
        from .simulation import _make_calc

        _make_calc("mace", os.environ.get("MACE_WARMUP_MODEL", "medium"))
    srv = http.server.ThreadingHTTPServer((args.host, args.port), AgentHandler)
    print(f"[agent] listening on http://{args.host}:{args.port}  runs -> {RUNS_DIR}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
