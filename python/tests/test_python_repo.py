"""
Verification tests for the converted Python `graphene_lab` package, `atomic_mcp_server`,
`agentic_mace_loop`, uncapped 50-frame Si taxonomy, bounding boxes, and the reference comparison.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

PYTHON_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = PYTHON_DIR.parent
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from atomic_mcp_server import (
    CTX,
    analyze_bounding_box_region,
    draw_bounding_box,
    extract_defect_supercell,
    inspect_outlier_si_sites,
    relax_z_only_mlip,
    run_defect_zoom_md,
)
from graphene_lab.benchmarks import compute_reference_comparison
from graphene_lab.reference_data import load_reference_data
from graphene_lab.bond_order import compute_bond_order_scans, tersoff_cutoff
from graphene_lab.llm_provider import validate_safe_http_url
from graphene_lab.mace_defect_engine import (
    catalog_unique_si_environments_all_frames,
    inspect_frame_si_outliers,
)
from graphene_lab.pmf_morse import evaluate_morse_f, evaluate_morse_u


def _load_real_stem_frames():
    coords_file = ROOT_DIR / "public" / "data" / "stem_coords.json"
    payload = json.loads(coords_file.read_text(encoding="utf-8"))
    stride = int(payload.get("stride", 3))
    frames = []
    for flat in payload["frames"]:
        frames.append([
            {"row": float(flat[k]), "col": float(flat[k + 1]), "species": 1 if float(flat[k + 2]) >= 0.5 else 0}
            for k in range(0, len(flat), stride)
        ])
    return frames


class PythonRepoTests(unittest.TestCase):
    def test_bond_order_and_morse_physics(self) -> None:
        bo = compute_bond_order_scans()
        self.assertAlmostEqual(bo["grapheneLb2010R0A"], 1.42, delta=0.03)
        self.assertAlmostEqual(bo["sisiAbopR0A"], 2.35, delta=0.02)
        fc1, _ = tersoff_cutoff(1.42, 1.85, 0.16)
        fc0, _ = tersoff_cutoff(2.20, 1.85, 0.16)
        self.assertEqual(fc1, 1.0)
        self.assertEqual(fc0, 0.0)
        self.assertAlmostEqual(evaluate_morse_u(1.42, 1.42, 5.2, 2.0), -5.2, places=6)
        self.assertGreater(evaluate_morse_f(1.20, 1.42, 5.2, 2.0), 0.0)

    def test_all_frame_si_catalog_uncapped(self) -> None:
        frames = _load_real_stem_frames()
        cat = catalog_unique_si_environments_all_frames(frames, 0.1568)
        f0 = inspect_frame_si_outliers(frames[0], 0.1568, 0)
        self.assertGreater(len(f0), 10)
        self.assertGreater(cat["totalSiSites"], 500)
        self.assertGreater(cat["totalOddities"], 10)

    def test_reference_data_and_comparison_can_fail(self) -> None:
        ref = load_reference_data()
        self.assertAlmostEqual(ref["mace"]["SiC"]["r0"], 1.804, places=3)
        self.assertEqual(ref["dft"]["sic3_r0"], 1.762)
        self.assertEqual(len(ref["validation"]), 22)

        good = {"sic3_r0": 1.77, "sic3_k": 17.0, "cc_k": 32.0, "buckling_dz": 0.85}
        bad = {"sic3_r0": 5.0, "sic3_k": 1.0, "cc_k": 40.0, "buckling_dz": 0.0}
        g = {r["id"]: r for r in compute_reference_comparison(good)["rows"]}
        b = {r["id"]: r for r in compute_reference_comparison(bad)["rows"]}
        self.assertEqual(g["r0_pmf"]["verdict"], "pass")
        self.assertEqual(g["ratio_pmf"]["verdict"], "pass")
        self.assertEqual(g["buckling_dz"]["verdict"], "pass")
        self.assertEqual(b["r0_pmf"]["verdict"], "fail")
        self.assertEqual(b["ratio_pmf"]["verdict"], "fail")
        self.assertEqual(b["buckling_dz"]["verdict"], "fail")
        self.assertEqual(g["r0_dsm"]["verdict"], "info")  # missing input is reported, not scored

        reviewed = {"0:1": {"key": "0:1", "envClass": "pyramidal_sic3", "anchorSiDzA": 1.70}}
        rev = {r["id"]: r for r in compute_reference_comparison(good, reviewed)["rows"]}
        self.assertEqual(rev["surrogate_si_height"]["verdict"], "pass")
        self.assertEqual(rev["r0_pmf"]["verdict"], g["r0_pmf"]["verdict"])

    def test_atomic_mcp_tools_and_url_validation(self) -> None:
        CTX.load_stem_json(ROOT_DIR / "public" / "data" / "stem_coords.json")
        res = inspect_outlier_si_sites(frame_idx=0)
        self.assertGreater(len(res["sites"]), 10)
        anchor = res["sites"][0]["anchorSiIdx"]

        box_res = draw_bounding_box(0, 10.0, 10.0, 30.0, 30.0, label="Test Pore")
        self.assertEqual(box_res["status"], "drawn")
        reg_res = analyze_bounding_box_region(0, box_id=box_res["box"]["id"])
        self.assertGreaterEqual(reg_res["c_atoms_in_box"], 1)

        patch = extract_defect_supercell(0, anchor, radius_A=8.5, preserve_pores=True)
        rel = relax_z_only_mlip(patch["patch_id"], max_steps=35)
        self.assertGreater(rel["steps_taken"], 1)
        md = run_defect_zoom_md(patch["patch_id"], steps=30)
        self.assertGreater(md["derived_sic_cut_A"], 2.0)

        self.assertEqual(validate_safe_http_url("https://api.openai.com/v1/"), "https://api.openai.com/v1")
        with self.assertRaises(ValueError):
            validate_safe_http_url("ftp://bad-host")


if __name__ == "__main__":
    unittest.main()
