#!/usr/bin/env python3
"""
Custom Atomic-MCP Server for Defect-Zoom MACE / MLIP Relaxation & Bounding-Box ROI Control
==========================================================================================
Compatible with Atomic-MCP / mcp-atomictoolkit (ASE + MACE MLIP) and pure-Python
fallback via `graphene_lab.mace_defect_engine`:
  1. inspect_outlier_si_sites        — Catalog ALL Si molecular environments across a frame
                                       with zero artificial cap (6 defect/bonding classes).
  2. draw_bounding_box               — Create/commit an Angstrom ROI bounding box on the wide-view
                                       STEM frame synchronized with the web UI.
  3. analyze_bounding_box_region     — Enumerate all Si & C species inside a drawn bounding box.
  4. extract_defect_supercell        — Extract ase.Atoms defect patch preserving bulk graphene + nanopores.
  5. relax_z_only_mlip               — Relax ONLY z-coordinates with MACE while fixing (x,y) STEM columns.
  6. run_defect_zoom_md              — Run zoomed-in NVT Langevin MD to derive thermal cutoffs.
  7. commit_calibrated_cutoff        — Record MLIP-verified cutoff & switching width into registry.
"""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    np = None  # type: ignore

from graphene_lab.mace_defect_engine import (
    SURROGATE_MODEL_NAME,
    create_bounding_box_from_angstrom,
    extract_defect_supercell as _engine_extract_patch,
    inspect_frame_si_outliers,
    relax_patch_z_only_mlip as _engine_relax_z,
    run_defect_zoom_md as _engine_zoom_md,
)

try:
    from ase import Atoms
    from ase.constraints import FixCartesian
    from ase.optimize import FIRE
    from ase.md.langevin import Langevin
    from ase import units
    HAS_ASE = True
except ImportError:
    HAS_ASE = False
    Atoms = Any  # type: ignore

try:
    from mace.calculators import mace_mp
    HAS_MACE = True
except ImportError:
    HAS_MACE = False

try:
    from mcp.server.fastmcp import FastMCP
    mcp = FastMCP("atomic-graphene-mace-mcp")
except ImportError:
    class _ShimMCP:
        def tool(self):
            return lambda fn: fn

        def run(self, **kwargs):
            raise RuntimeError("Install `mcp` (`pip install mcp`) to serve over stdio/SSE.")

    mcp = _ShimMCP()


@dataclass
class DefectPatchRecord:
    patch_id: str
    frame_idx: int
    anchor_si_idx: int
    radius_A: float
    preserve_pores: bool
    angstrom_per_px: float
    payload: Dict[str, Any]
    relaxed: bool = False
    relaxed_payload: Optional[Dict[str, Any]] = None


class StemDatasetContext:
    def __init__(self) -> None:
        self.frames_atoms: List[List[Dict[str, Any]]] = []
        self.angstrom_per_px: float = 0.1568
        self.patches: Dict[str, DefectPatchRecord] = {}
        self.bounding_boxes: Dict[str, Dict[str, Any]] = {}
        self.committed_cutoffs: List[Dict[str, Any]] = []

    def load_stem_json(self, json_path: str | Path) -> Dict[str, Any]:
        payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
        stride = int(payload.get("stride", 3))
        frames: List[List[Dict[str, Any]]] = []
        for flat in payload["frames"]:
            atoms = []
            for k in range(0, len(flat), stride):
                atoms.append({
                    "row": float(flat[k]),
                    "col": float(flat[k + 1]),
                    "species": 1 if float(flat[k + 2]) >= 0.5 else 0,
                })
            frames.append(atoms)
        self.frames_atoms = frames
        self.angstrom_per_px = calibrate_angstrom_per_px(frames[0]) if frames else 0.1568
        return {
            "frames_loaded": len(self.frames_atoms),
            "angstrom_per_px": round(self.angstrom_per_px, 5),
            "fov_nm": round(512.0 * self.angstrom_per_px / 10.0, 3),
        }


CTX = StemDatasetContext()


def calibrate_angstrom_per_px(frame0: List[Dict[str, Any]]) -> float:
    """Calibrate A/px directly from the first C-C nearest-neighbor peak (1.420 A)."""
    c_pts = [(a["col"], a["row"]) for a in frame0 if a["species"] == 0]
    if len(c_pts) < 10:
        return 0.1568
    bins = [0] * 90  # [5.0, 14.0) step 0.1
    sample = c_pts[::2]
    for i in range(len(sample)):
        x1, y1 = sample[i]
        for j in range(i + 1, len(sample)):
            d = math.hypot(sample[j][0] - x1, sample[j][1] - y1)
            if 5.0 <= d < 14.0:
                idx = int((d - 5.0) / 0.1)
                if 0 <= idx < 90:
                    bins[idx] += 1
    if max(bins) == 0:
        return 0.1568
    best_i = max(range(len(bins)), key=lambda idx: bins[idx])
    peak_px = 5.0 + (best_i + 0.5) * 0.1
    return 1.420 / peak_px


@mcp.tool()
def inspect_outlier_si_sites(
    frame_idx: int = 0,
    search_cut_A: float = 2.68,
    only_oddities: bool = False,
) -> Dict[str, Any]:
    """
    Catalog EVERY Si dopant in frame `frame_idx` (no 3-site cap) into 6 physical classes:
    pore_edge_asym, si_si_cluster, under_coord_adatom, over_coord_amorphous,
    pyramidal_sic3, and planar_sic4.
    """
    if not CTX.frames_atoms:
        return {"error": "No STEM coordinate dataset loaded. Call CTX.load_stem_json() first."}
    frame_idx = max(0, min(len(CTX.frames_atoms) - 1, int(frame_idx)))
    frame = CTX.frames_atoms[frame_idx]
    all_sites = inspect_frame_si_outliers(frame, CTX.angstrom_per_px, frame_idx, float(search_cut_A))
    selected = [s for s in all_sites if s["isOddity"]] if only_oddities else all_sites
    total_c = sum(1 for a in frame if a["species"] == 0)
    total_si = sum(1 for a in frame if a["species"] == 1)
    return {
        "frame_idx": frame_idx,
        "total_c": total_c,
        "total_si": total_si,
        "oddity_count": sum(1 for s in all_sites if s["isOddity"]),
        "returned_count": len(selected),
        "sites": selected,
    }


@mcp.tool()
def draw_bounding_box(
    frame_idx: int,
    x_min_A: float,
    y_min_A: float,
    x_max_A: float,
    y_max_A: float,
    label: str = "Agent Defect ROI",
    category: str = "pore_edge_asym",
    rationale: str = "",
) -> Dict[str, Any]:
    """
    Draw/register an ROI bounding box in Angstrom coordinates on frame `frame_idx` so it
    synchronizes onto the wide-view STEM & Lattice inspection canvases.
    """
    if not CTX.frames_atoms:
        return {"error": "No STEM coordinate dataset loaded."}
    frame_idx = max(0, min(len(CTX.frames_atoms) - 1, int(frame_idx)))
    box = create_bounding_box_from_angstrom(
        CTX.frames_atoms[frame_idx],
        CTX.angstrom_per_px,
        frame_idx,
        float(x_min_A),
        float(y_min_A),
        float(x_max_A),
        float(y_max_A),
        source="agent",
        label=label,
        category=category,
        rationale=rationale,
        box_id=f"bbox_agent_f{frame_idx}_{uuid.uuid4().hex[:6]}",
    )
    CTX.bounding_boxes[box["id"]] = box
    return {"status": "drawn", "box": box}


@mcp.tool()
def analyze_bounding_box_region(
    frame_idx: int,
    box_id: Optional[str] = None,
    x_min_A: Optional[float] = None,
    y_min_A: Optional[float] = None,
    x_max_A: Optional[float] = None,
    y_max_A: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Inspect all Si and C environments inside a user-drawn or agent-drawn bounding box.
    """
    if not CTX.frames_atoms:
        return {"error": "No STEM coordinate dataset loaded."}
    frame_idx = max(0, min(len(CTX.frames_atoms) - 1, int(frame_idx)))
    if box_id and box_id in CTX.bounding_boxes:
        b = CTX.bounding_boxes[box_id]
        x0, y0, x1, y1 = b["xMinA"], b["yMinA"], b["xMaxA"], b["yMaxA"]
    elif None not in (x_min_A, y_min_A, x_max_A, y_max_A):
        x0, x1 = min(float(x_min_A), float(x_max_A)), max(float(x_min_A), float(x_max_A))
        y0, y1 = min(float(y_min_A), float(y_max_A)), max(float(y_min_A), float(y_max_A))
    else:
        return {"error": "Provide valid box_id or explicit x_min_A/y_min_A/x_max_A/y_max_A bounds."}

    all_sites = inspect_frame_si_outliers(CTX.frames_atoms[frame_idx], CTX.angstrom_per_px, frame_idx)
    inside_si = [s for s in all_sites if x0 <= s["xA"] <= x1 and y0 <= s["yA"] <= y1]
    c_in_box = sum(
        1 for a in CTX.frames_atoms[frame_idx]
        if a["species"] == 0 and x0 <= a["col"] * CTX.angstrom_per_px <= x1 and y0 <= a["row"] * CTX.angstrom_per_px <= y1
    )
    return {
        "frame_idx": frame_idx,
        "box_bounds_A": [x0, y0, x1, y1],
        "c_atoms_in_box": c_in_box,
        "si_atoms_in_box": len(inside_si),
        "si_sites": inside_si,
    }


@mcp.tool()
def extract_defect_supercell(
    frame_idx: int,
    anchor_si_idx: int,
    radius_A: float = 8.5,
    preserve_pores: bool = True,
) -> Dict[str, Any]:
    """Extract a defect supercell preserving surrounding strained bulk buffer + nanopore holes."""
    if not CTX.frames_atoms:
        return {"error": "No STEM coordinate dataset loaded."}
    frame_idx = max(0, min(len(CTX.frames_atoms) - 1, int(frame_idx)))
    patch = _engine_extract_patch(
        CTX.frames_atoms[frame_idx],
        CTX.angstrom_per_px,
        frame_idx,
        int(anchor_si_idx),
        float(radius_A),
        bool(preserve_pores),
    )
    patch_id = f"patch_f{frame_idx}_si{anchor_si_idx}_{uuid.uuid4().hex[:6]}"
    patch["patchId"] = patch_id
    CTX.patches[patch_id] = DefectPatchRecord(
        patch_id=patch_id,
        frame_idx=frame_idx,
        anchor_si_idx=int(anchor_si_idx),
        radius_A=float(radius_A),
        preserve_pores=bool(preserve_pores),
        angstrom_per_px=CTX.angstrom_per_px,
        payload=patch,
    )
    return {
        "patch_id": patch_id,
        "atom_count": len(patch["atoms"]),
        "c_count": patch["cCount"],
        "si_count": patch["siCount"],
        "bulk_buffer_count": patch["bulkBufferCount"],
        "pore_rim_count": patch["poreRimCount"],
        "detected_nanopore_voids": len(patch["poreVoids"]),
        "xy_constraint": "FixCartesian(mask=[True, True, False]) — (x,y) locked to STEM",
    }


def _relax_z_with_mace(rec: DefectPatchRecord, model_name: str, fmax: float, max_steps: int) -> Dict[str, Any]:
    """Real MACE-MP-0 z-only relaxation. Reported numbers come only from the MACE geometry."""
    patch = rec.payload
    shift = float(patch["radiusA"]) + 2.0
    pos = np.array([[a["xA"] + shift, a["yA"] + shift, a["zA"] + 9.0] for a in patch["atoms"]], dtype=np.float64)
    nums = [14 if a["species"] == 1 else 6 for a in patch["atoms"]]
    box_L = 2.0 * float(patch["radiusA"]) + 4.0
    atoms = Atoms(numbers=nums, positions=pos, cell=[box_L, box_L, 18.0], pbc=False)
    atoms.set_constraint(FixCartesian(list(range(len(atoms))), mask=(True, True, False)))
    size = "small" if "small" in model_name else "large" if "large" in model_name else "medium"
    atoms.calc = mace_mp(model=size, dispersion=False, default_dtype="float64")
    e0 = float(atoms.get_potential_energy())
    opt = FIRE(atoms, logfile=None)
    opt.run(fmax=fmax, steps=max_steps)
    e1 = float(atoms.get_potential_energy())
    fz = np.abs(atoms.get_forces()[:, 2])
    z = atoms.positions[:, 2] - 9.0
    roles = [a["role"] for a in patch["atoms"]]
    bulk = [z[i] for i, r in enumerate(roles) if r == "bulk_buffer"]
    plane = float(np.mean(bulk)) if bulk else 0.0
    ai = int(patch["anchorLocalIdx"])
    bonds = []
    for j, a in enumerate(patch["atoms"]):
        if j == ai:
            continue
        r2d = math.hypot(a["xA"] - patch["atoms"][ai]["xA"], a["yA"] - patch["atoms"][ai]["yA"])
        if r2d > 2.95:
            continue
        r3d = math.hypot(r2d, z[j] - z[ai])
        bonds.append({"neighborLocalIdx": j, "species": "Si" if a["species"] == 1 else "C", "r2dA": round(r2d, 4), "r3dA": round(r3d, 4), "deltaZA": round(float(z[j] - z[ai]), 4)})
    bonds.sort(key=lambda b: b["r3dA"])
    for idx, atom_dict in enumerate(patch["atoms"]):
        atom_dict["zA"] = float(z[idx])
    rec.relaxed = True
    rec.relaxed_payload = None
    return {
        "patch_id": rec.patch_id,
        "backend": "mace",
        "model": f"MACE-MP-0 ({size})",
        "steps_taken": int(opt.nsteps),
        "energy_gain_eV": round(e1 - e0, 4),
        "max_fz_eV_A": round(float(fz.max()), 4),
        "anchor_si_dz_A": round(float(z[ai] - plane), 3),
        "anchor_bonds": bonds,
    }


@mcp.tool()
def relax_z_only_mlip(
    patch_id: str,
    model_name: str = "mace-mp-0-medium",
    fmax_eV_A: float = 0.015,
    max_steps: int = 75,
) -> Dict[str, Any]:
    """
    Relax ONLY z-coordinates using ASE MACE-MP-0 (when installed) or the MACE-fitted Morse surrogate
    analytical z-relaxer while strictly fixing (x,y) columns to observed HAADF-STEM coords.
    """
    rec = CTX.patches.get(patch_id)
    if rec is None:
        return {"error": f"Unknown patch_id: {patch_id}"}

    if HAS_ASE and HAS_MACE and HAS_NUMPY:
        return _relax_z_with_mace(rec, model_name, float(fmax_eV_A), int(max_steps))

    relaxed = _engine_relax_z(rec.payload, float(fmax_eV_A), int(max_steps))
    rec.relaxed = True
    rec.relaxed_payload = relaxed
    return {
        "patch_id": patch_id,
        "backend": "surrogate",
        "model": relaxed["modelName"],
        "steps_taken": relaxed["stepsTaken"],
        "energy_gain_eV": round(relaxed["energyGainEv"], 4),
        "max_fz_eV_A": round(relaxed["maxFzEvA"], 4),
        "anchor_si_dz_A": round(relaxed["anchorSiDzA"], 3),
        "recommended_sic_cut_A": relaxed["recommendedSicCutA"],
        "classification_summary": relaxed["classificationSummary"],
        "anchor_bonds": relaxed["anchorBonds"],
    }


@mcp.tool()
def run_defect_zoom_md(
    patch_id: str,
    model_name: str = "mace-mp-0-medium",
    temp_K: float = 1200.0,
    steps: int = 150,
    dt_fs: float = 0.55,
) -> Dict[str, Any]:
    """Run zoomed NVT Langevin MD in the z-relaxed patch to sample dynamic Si-C bond bounds."""
    rec = CTX.patches.get(patch_id)
    if rec is None:
        return {"error": f"Unknown patch_id: {patch_id}"}
    relaxed = rec.relaxed_payload or _engine_relax_z(rec.payload)
    md = _engine_zoom_md(relaxed, float(temp_K), int(steps), float(dt_fs))
    return {
        "patch_id": patch_id,
        "backend": "surrogate",
        "model": SURROGATE_MODEL_NAME,
        "note": "Legacy MCP MD always uses the analytical surrogate. For MACE MD use graphene_lab.agent (run_mace_md).",
        "temp_K": md["tempK"],
        "steps": md["steps"],
        "mean_si_dz_A": round(md["meanSiDzA"], 3),
        "std_si_dz_A": round(md["stdSiDzA"], 3),
        "derived_sic_cut_A": md["derivedSicCutA"],
        "tracked_bonds": md["trackedBonds"],
    }


@mcp.tool()
def commit_calibrated_cutoff(
    si_site_class: str,
    r_cut_cc_A: float,
    r_cut_sic_A: float,
    r_cut_sisi_A: float,
    switching_width_A: float,
    justification: str,
) -> Dict[str, Any]:
    """Commit MLIP-validated smooth cutoffs into the global calibration registry."""
    entry = {
        "si_site_class": si_site_class,
        "r_cut_cc_A": round(float(r_cut_cc_A), 3),
        "r_cut_sic_A": round(float(r_cut_sic_A), 3),
        "r_cut_sisi_A": round(float(r_cut_sisi_A), 3),
        "switching_width_A": round(float(switching_width_A), 3),
        "justification": justification,
    }
    CTX.committed_cutoffs.append(entry)
    return {"status": "committed", "registry_size": len(CTX.committed_cutoffs), "entry": entry}


if __name__ == "__main__":
    mcp.run(transport="stdio")
