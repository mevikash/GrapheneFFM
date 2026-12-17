#!/usr/bin/env python3
"""
Provider-Independent Agentic LLM + Atomic-MCP + MACE Orchestrator
=================================================================
Supports any LLM chosen by the user:
  --provider gemini | openai_compatible | anthropic | ollama
  --model    <model_id>
  --base-url <custom endpoint>
  --api-key  <explicit API key or read from GEMINI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY>
  --all-frames  Run a batch workflow across ALL unique Si oddities across all 50 frames.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from atomic_mcp_server import (
    CTX,
    analyze_bounding_box_region,
    commit_calibrated_cutoff,
    draw_bounding_box,
    extract_defect_supercell,
    inspect_outlier_si_sites,
    relax_z_only_mlip,
    run_defect_zoom_md,
)
from graphene_lab.llm_provider import DEFAULT_MODELS, run_provider_tool_loop
from graphene_lab.mace_defect_engine import catalog_unique_si_environments_all_frames

TOOL_REGISTRY: Dict[str, Callable[..., Dict[str, Any]]] = {
    "inspect_outlier_si_sites": inspect_outlier_si_sites,
    "draw_bounding_box": draw_bounding_box,
    "analyze_bounding_box_region": analyze_bounding_box_region,
    "extract_defect_supercell": extract_defect_supercell,
    "relax_z_only_mlip": relax_z_only_mlip,
    "run_defect_zoom_md": run_defect_zoom_md,
    "commit_calibrated_cutoff": commit_calibrated_cutoff,
}

TOOL_DECLARATIONS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "name": "inspect_outlier_si_sites",
        "description": "Scan ALL Si sites in frame `frame_idx` (no cap) into 6 physical molecular classes.",
        "parameters": {
            "type": "object",
            "properties": {
                "frame_idx": {"type": "integer"},
                "search_cut_A": {"type": "number"},
                "only_oddities": {"type": "boolean"},
            },
            "required": ["frame_idx"],
        },
    },
    {
        "type": "function",
        "name": "draw_bounding_box",
        "description": "Draw an ROI bounding box in Angstrom coordinates on frame `frame_idx` synced to the wide view.",
        "parameters": {
            "type": "object",
            "properties": {
                "frame_idx": {"type": "integer"},
                "x_min_A": {"type": "number"},
                "y_min_A": {"type": "number"},
                "x_max_A": {"type": "number"},
                "y_max_A": {"type": "number"},
                "label": {"type": "string"},
                "category": {"type": "string"},
                "rationale": {"type": "string"},
            },
            "required": ["frame_idx", "x_min_A", "y_min_A", "x_max_A", "y_max_A", "label"],
        },
    },
    {
        "type": "function",
        "name": "analyze_bounding_box_region",
        "description": "Inspect all Si and C environments inside a drawn ROI bounding box.",
        "parameters": {
            "type": "object",
            "properties": {
                "frame_idx": {"type": "integer"},
                "box_id": {"type": "string"},
                "x_min_A": {"type": "number"},
                "y_min_A": {"type": "number"},
                "x_max_A": {"type": "number"},
                "y_max_A": {"type": "number"},
            },
            "required": ["frame_idx"],
        },
    },
    {
        "type": "function",
        "name": "extract_defect_supercell",
        "description": "Extract a defect supercell around anchor_si_idx preserving strained bulk graphene + nanopores.",
        "parameters": {
            "type": "object",
            "properties": {
                "frame_idx": {"type": "integer"},
                "anchor_si_idx": {"type": "integer"},
                "radius_A": {"type": "number"},
                "preserve_pores": {"type": "boolean"},
            },
            "required": ["frame_idx", "anchor_si_idx"],
        },
    },
    {
        "type": "function",
        "name": "relax_z_only_mlip",
        "description": "Relax ONLY z-coordinates with MACE while fixing (x,y) to observed STEM atomic columns.",
        "parameters": {
            "type": "object",
            "properties": {
                "patch_id": {"type": "string"},
                "model_name": {"type": "string"},
                "fmax_eV_A": {"type": "number"},
                "max_steps": {"type": "integer"},
            },
            "required": ["patch_id"],
        },
    },
    {
        "type": "function",
        "name": "run_defect_zoom_md",
        "description": "Run zoomed NVT Langevin MD inside the defect patch to sample Si-C fluctuations.",
        "parameters": {
            "type": "object",
            "properties": {
                "patch_id": {"type": "string"},
                "model_name": {"type": "string"},
                "temp_K": {"type": "number"},
                "steps": {"type": "integer"},
            },
            "required": ["patch_id"],
        },
    },
    {
        "type": "function",
        "name": "commit_calibrated_cutoff",
        "description": "Commit MLIP-verified bond cutoffs (A) and switching width into the 50-frame pipeline.",
        "parameters": {
            "type": "object",
            "properties": {
                "si_site_class": {"type": "string"},
                "r_cut_cc_A": {"type": "number"},
                "r_cut_sic_A": {"type": "number"},
                "r_cut_sisi_A": {"type": "number"},
                "switching_width_A": {"type": "number"},
                "justification": {"type": "string"},
            },
            "required": ["si_site_class", "r_cut_cc_A", "r_cut_sic_A", "r_cut_sisi_A", "switching_width_A", "justification"],
        },
    },
]


def _execute_tool(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    fn = TOOL_REGISTRY.get(name)
    return fn(**args) if fn else {"error": f"Unknown tool: {name}"}


def run_agentic_mcp_workflow(
    coords_json: str,
    provider: str = "gemini",
    model: str = "",
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    target_frame: int = 0,
    anchor_si_idx: Optional[int] = None,
    all_frames: bool = False,
    max_sites: Optional[int] = None,
    trace_out: str = "agent_mcp_trace.json",
) -> Dict[str, Any]:
    meta = CTX.load_stem_json(coords_json)
    chosen_model = model.strip() or DEFAULT_MODELS.get(provider, "gemini-3.5-flash-lite")

    system_instruction = (
        "You are an autonomous computational microscopy scientist operating an Atomic-MCP + MACE "
        "simulation server on 50-frame HAADF-STEM Si-doped graphene. Never trust fixed half-width cutoffs blindly. "
        "For anomalous Si sites: (1) inspect_outlier_si_sites, (2) draw_bounding_box to mark the wide-view ROI, "
        "(3) extract_defect_supercell preserving strained bulk graphene + nanopores, (4) relax_z_only_mlip fixing (x,y), "
        "(5) optionally run_defect_zoom_md, and (6) commit_calibrated_cutoff."
    )

    targets: List[tuple[int, int]] = []
    if all_frames:
        cat = catalog_unique_si_environments_all_frames(CTX.frames_atoms, CTX.angstrom_per_px)
        sites = cat["odditySites"][:max_sites] if max_sites else cat["odditySites"]
        targets = [(s["frameIdx"], s["anchorSiIdx"]) for s in sites]
    elif anchor_si_idx is not None:
        targets = [(target_frame, anchor_si_idx)]
    else:
        sites = inspect_frame_si_sites_first(target_frame)
        targets = [(target_frame, sites[0]["anchorSiIdx"])] if sites else [(target_frame, 0)]

    runs: List[Dict[str, Any]] = []
    for f_idx, si_idx in targets:
        prompt = (
            f"Loaded 50-frame HAADF-STEM stack ({meta['angstrom_per_px']} A/px). "
            f"Investigate frame {f_idx}, anchor Si index {si_idx}. Draw a bounding box around its motif, "
            "extract the defect supercell, relax ONLY z with MACE, run defect zoom MD, and commit verified cutoffs."
        )
        run_res = run_provider_tool_loop(
            provider=provider,
            model=chosen_model,
            base_url=base_url,
            api_key=api_key,
            system_instruction=system_instruction,
            user_prompt=prompt,
            tool_declarations=TOOL_DECLARATIONS,
            tool_executor=_execute_tool,
        )
        runs.append({"frameIdx": f_idx, "anchorSiIdx": si_idx, **run_res})

    report = {
        "dataset": meta,
        "provider": provider,
        "model": chosen_model,
        "runs": runs,
        "bounding_boxes": list(CTX.bounding_boxes.values()),
        "committed_cutoffs": CTX.committed_cutoffs,
    }
    Path(trace_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def inspect_frame_si_sites_first(frame_idx: int) -> List[Dict[str, Any]]:
    res = inspect_outlier_si_sites(frame_idx=frame_idx, only_oddities=False)
    return list(res.get("sites") or [])


def main() -> None:
    parser = argparse.ArgumentParser(description="BYO-LLM + Atomic-MCP MACE Agent Workflow")
    parser.add_argument("--coords", default="public/data/stem_coords.json")
    parser.add_argument("--provider", default="gemini", choices=["gemini", "openai_compatible", "anthropic", "ollama"])
    parser.add_argument("--model", default="")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--si-idx", type=int, default=None)
    parser.add_argument("--all-frames", action="store_true")
    parser.add_argument("--max-sites", type=int, default=None)
    parser.add_argument("--out", default="agent_mcp_trace.json")
    args = parser.parse_args()
    out = run_agentic_mcp_workflow(
        args.coords,
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        target_frame=args.frame,
        anchor_si_idx=args.si_idx,
        all_frames=args.all_frames,
        max_sites=args.max_sites,
        trace_out=args.out,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
