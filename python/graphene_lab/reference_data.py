"""
Reference values: MACE-MP-0 law, DFT literature and measured STEM intervals.

Reads the same JSON files the web app imports, src/data/reference/, which are copied verbatim from
the reference runs by scripts/sync_reference_data.sh. Mirrors src/physics/referenceData.ts.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

REFERENCE_DIR = Path(__file__).resolve().parents[2] / "src" / "data" / "reference"


def _literature(rows: list, prefix: str) -> Dict[str, Any]:
    for r in rows:
        if r["quantity"].startswith(prefix):
            return r
    raise KeyError(f"reference literature row not found: {prefix}")


def _measured(rows: list, label: str) -> Dict[str, Any]:
    for r in rows:
        if r["method"] == "mace" and r["data_label"] == label:
            return r
    raise KeyError(f"reference measured row not found: {label}")


@lru_cache(maxsize=1)
def load_reference_data(reference_dir: str | None = None) -> Dict[str, Any]:
    base = Path(reference_dir) if reference_dir else REFERENCE_DIR
    report = json.loads((base / "force_field_report.json").read_text(encoding="utf-8"))
    data = json.loads((base / "data.json").read_text(encoding="utf-8"))

    law = report["interaction_law"]
    lit = data["literature"]["rows"]
    labels = data["labels"]["rows"]
    mace, tersoff, hess = law["mace"], law["tersoff_comparison"], law["hessian_k_eV_per_A2"]
    dft_sic3 = _literature(lit, "Si‑C₃ Si–C bond, 3D")
    dft_height = _literature(lit, "Si‑C₃ Si height above lattice plane")
    dft_proj = _literature(lit, "Si‑C₃ Si–C bond, projected")
    dft_sic4 = _literature(lit, "Si‑C₄ Si–C bond")

    return {
        "model_label": law["model"],
        "caveats": law["caveats"],
        "mace": mace,
        "tersoff": tersoff,
        "hessian": hess,
        "ratio": {
            "mace_morse": mace["SiC"]["k"] / mace["CC"]["k"],
            "mace_hessian": hess["SiC_3D"] / hess["CC_3D"],
            "tersoff_morse": tersoff["SiC"]["k"] / tersoff["CC"]["k"],
        },
        "dft": {
            "sic3_r0": dft_sic3["reference"],
            "sic3_r0_source": dft_sic3["source"],
            "si_height": dft_height["reference"],
            "si_height_mace": dft_height["mace"],
            "si_height_source": dft_height["source"],
            "projected_sic": dft_proj["reference"],
            "projected_sic_mace": dft_proj["mace"],
            "sic4_r0": dft_sic4["reference"],
        },
        "measured": {
            "sic_3fold": _measured(labels, "3-fold"),
            "sic_clean": _measured(labels, "far_no_short"),
        },
        "scale_A_per_px": report["calibration"]["scale_used_A_per_px"],
        "validation": report["validation"],
        "dataset": report["references"]["dataset"],
    }


def mace_vertical_sic_a(ref: Dict[str, Any] | None = None) -> float:
    ref = ref or load_reference_data()
    r3d = ref["mace"]["SiC"]["r0"]
    proj = ref["dft"]["projected_sic_mace"]
    return math.sqrt(max(0.0, r3d * r3d - proj * proj))
