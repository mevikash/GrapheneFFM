"""
Challenge 2.2 — Graphene Force-Field Discovery (Unified Python Entrypoint)
Dataset: 3DStack13-1-coord.npy & 3DStack13-1-exp.npy
Reference: Valleti, Ziatdinov, Kalinin, Science Advances 7, eabd5084 (2021)

Modular implementation lives under `python/graphene_lab/`:
  1. Unsupervised pixel-to-Angstrom calibration & 50-frame inter-shell g(r) valley detection.
  2. Per-Si adaptive largest-shell-gap coordination (Si@C3 vs Si@C4 & Si-Si pairs) + edge masking.
  3. Boltzmann PMF inversion + Levenberg-Marquardt Morse fitting with 3D buckling de-projection.
  4. Vector Denoising Score Matching & Behler-Parrinello Symmetry-Function NNP (G^2 + G^4).
  5. Lindsay & Broido (2010, sp2 graphene) & Erhart & Albe (2005, Si-C-Si ABOP) bond-order models.
  6. Uncapped 50-frame Si molecular environment taxonomy + Atomic-MCP / MACE defect z-relaxation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from graphene_lab.bond_order import compute_bond_order_scans
from graphene_lab.calibration import build_frame_graph, calibrate_scale, unpack_stem_frames
from graphene_lab.mace_defect_engine import catalog_unique_si_environments_all_frames
from graphene_lab.pmf_morse import calibrate_effective_temperature, discover_pmf_and_morse


def run_cli_summary(coords_path: Path) -> None:
    payload = json.loads(coords_path.read_text(encoding="utf-8"))
    frames = unpack_stem_frames(payload)
    cal = calibrate_scale(frames, int(payload.get("imageSize", 512)))

    r_cc = cal["ccShell"]["valleyCenterA"]
    r_sic = cal["sicShell"]["valleyCenterA"]
    r_sisi = cal["sisiShell"]["valleyCenterA"]

    graphs = [
        build_frame_graph(i, f, cal["angstromPerPx"], r_cc, r_sic, True, 0.16, True, r_sisi)
        for i, f in enumerate(frames)
    ]
    cc_pool = [d for g in graphs for d in g["ccDists"]]
    sic3_pool = [d for g in graphs for d in g["sicDists3Fold"]]
    sic4_pool = [d for g in graphs for d in g["sicDists4Fold"]]
    sisi_pool = [d for g in graphs for d in g["siSiDists"]]

    temp = calibrate_effective_temperature(cc_pool)
    catalog = catalog_unique_si_environments_all_frames(frames, cal["angstromPerPx"])
    bo = compute_bond_order_scans()

    summary = {
        "scale_A_per_px": round(cal["angstromPerPx"], 5),
        "fov_nm": round(cal["fovNm"], 3),
        "valleys_A": {"C-C": round(r_cc, 3), "Si-C": round(r_sic, 3), "Si-Si": round(r_sisi, 3)},
        "kbt_eff_eV": round(temp["kbtEffEv"], 4),
        "t_eff_K": round(temp["tEffK"]),
        "morse_C_C": discover_pmf_and_morse("C-C", "C-C", cc_pool, temp["kbtEffEv"], prior_de=5.18)["morse"],
        "morse_SiC3_3D": discover_pmf_and_morse("Si@C3", "Si@C3", sic3_pool, temp["kbtEffEv"], buckling_dz_a=0.65, prior_de=3.55)["morse"],
        "morse_SiC4": discover_pmf_and_morse("Si@C4", "Si@C4", sic4_pool, temp["kbtEffEv"], prior_de=3.15)["morse"],
        "morse_SiSi": discover_pmf_and_morse("Si-Si", "Si-Si", sisi_pool, temp["kbtEffEv"], prior_de=3.24)["morse"],
        "lindsay_broido_2010_r0_A": round(bo["grapheneLb2010R0A"], 4),
        "erhart_albe_2005_sisi_r0_A": round(bo["sisiAbopR0A"], 4),
        "si_catalog_50frames": {
            "total_si_sites": catalog["totalSiSites"],
            "total_oddities": catalog["totalOddities"],
            "class_counts": catalog["classCounts"],
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 50-frame Graphene Force-Field Discovery")
    default_coords = Path(__file__).resolve().parents[1] / "public" / "data" / "stem_coords.json"
    parser.add_argument("--coords", type=Path, default=default_coords)
    args = parser.parse_args()
    if args.coords.exists():
        run_cli_summary(args.coords)
