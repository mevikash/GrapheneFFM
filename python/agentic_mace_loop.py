#!/usr/bin/env python3
"""
Agentic LLM + MACE defect workflow (command line).

The LLM surveys one HAADF-STEM frame from raw geometry, chooses which Si sites or carbon
regions are ambiguous, builds the exact structures (buffer width, z seeds, vacuum,
constraints), runs MACE-MP-0 relaxations/MD with parameters it picks, and reports findings that
cite immutable ledger results. Writes a JSON and an HTML report.

  python agentic_mace_loop.py --provider anthropic --model claude-sonnet-4-20250514 --frame 0 --max-rois 6
  python agentic_mace_loop.py --provider ollama --model qwen2.5:14b --base-url http://localhost:11434/v1

Environment: GEMINI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY (or LLM_API_KEY),
GRAPHENE_SIM_BACKEND=auto|mace|surrogate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from atomic_mcp_server import calibrate_angstrom_per_px
from graphene_lab.agent import AgentSession, make_client, render_html, run_agent
from graphene_lab.llm_provider import DEFAULT_MODELS


def load_frames(coords_json: str):
    payload = json.loads(Path(coords_json).read_text(encoding="utf-8"))
    stride = int(payload.get("stride", 3))
    frames = []
    for flat in payload["frames"]:
        frames.append([
            {"row": float(flat[k]), "col": float(flat[k + 1]), "species": 1 if float(flat[k + 2]) >= 0.5 else 0}
            for k in range(0, len(flat), stride)
        ])
    return frames


def main() -> None:
    ap = argparse.ArgumentParser(description="Agentic LLM + MACE defect workflow")
    ap.add_argument("--coords", default="public/data/stem_coords.json")
    ap.add_argument("--provider", default="gemini", choices=sorted(DEFAULT_MODELS))
    ap.add_argument("--model", default="")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--max-rois", type=int, default=None, help="ROI simulation budget (default: max Si count in any frame)")
    ap.add_argument("--max-sims-per-roi", type=int, default=4)
    ap.add_argument("--max-atoms", type=int, default=400)
    ap.add_argument("--note", default="", help="optional objective note passed to the agent")
    ap.add_argument("--out", default="agent_report", help="output path prefix (.json and .html are written)")
    args = ap.parse_args()

    frames = load_frames(args.coords)
    if not 0 <= args.frame < len(frames):
        sys.exit(f"--frame must be in [0, {len(frames) - 1}]")
    apx = calibrate_angstrom_per_px(frames[0])
    budget = args.max_rois or max(sum(1 for a in f if a["species"] == 1) for f in frames)

    def emit(event, payload):
        if event in ("status", "rejection"):
            print(f"[{event}] {payload.get('message', payload)}", file=sys.stderr)
        elif event == "tool_call":
            print(f"[turn {payload['turn']}] {payload['tool']} -> {payload['status']}", file=sys.stderr)

    sess = AgentSession(frames[args.frame], apx, args.frame, budget, args.max_sims_per_roi, args.max_atoms, objective_note=args.note, emit=emit)
    client = make_client(args.provider, args.model, args.base_url, args.api_key)
    report = run_agent(sess, client)
    Path(f"{args.out}.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    Path(f"{args.out}.html").write_text(render_html(report), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("run_id", "status", "budget", "integrity")}, indent=2, default=str))
    print(f"wrote {args.out}.json and {args.out}.html")


if __name__ == "__main__":
    main()
