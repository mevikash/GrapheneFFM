"""
Reference comparison against the MACE-MP-0 reference runs. Mirrors src/physics/benchmarks.ts.

Every quantity is set next to an external reference (DFT literature, the MACE-MP-0 law, or the
independently measured STEM interval) and judged by a fixed tolerance stated in the row.
There are no scores, floors, targets or weighting.

`analysis` is a flat dict; any key that is missing gives a row with verdict "info":
    angstrom_per_px, sic3_proj_dists (list), cc_r0, cc_k, sic3_r0, sic3_k,
    dsm_sic_r0, dsm_sic_k, dsm_cc_k, nnp_sic_r0, nnp_sic_k, nnp_cc_k,
    bo_sic3_r0, bo_sic_k, bo_cc_k, buckling_dz, gr_overlap, t_eff_k, ref_cc_k
"""

from __future__ import annotations

from statistics import median
from typing import Any, Dict, List, Optional

from .reference_data import load_reference_data, mace_vertical_sic_a

TOLERANCES = {
    "scale_relative": 0.005,
    "bond_length_A": 0.05,
    "stiffness_ratio": 0.10,
    "buckling_A": 0.10,
    "si_height_A": 0.10,
}


def _within(value: Optional[float], ref: float, tol: float) -> str:
    if value is None:
        return "info"
    return "pass" if abs(value - ref) <= tol else "fail"


def _ratio(num: Optional[float], den: Optional[float]) -> Optional[float]:
    if num is None or den is None or den == 0:
        return None
    return num / den


def _row(**kw: Any) -> Dict[str, Any]:
    v, r = kw.get("value"), kw.get("reference")
    kw["delta"] = (v - r) if (v is not None and r is not None) else None
    return kw


def compute_reference_comparison(
    analysis: Dict[str, Any],
    reviewed_sites: Dict[str, Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    ref = load_reference_data()
    a = analysis
    reviewed_sites = reviewed_sites or {}
    rows: List[Dict[str, Any]] = []
    dft_r0 = ref["dft"]["sic3_r0"]
    ratio_ref = ref["ratio"]["mace_morse"]

    scale = a.get("angstrom_per_px")
    rows.append(_row(
        id="scale", group="data", method="Calibration (C–C pair spectrum)", quantity="Pixel scale",
        unit="Å/px", value=scale, reference=ref["scale_A_per_px"],
        tolerance=f"±{TOLERANCES['scale_relative'] * 100:.1f} %",
        verdict=_within(scale, ref["scale_A_per_px"], TOLERANCES["scale_relative"] * ref["scale_A_per_px"]),
    ))

    m3 = ref["measured"]["sic_3fold"]
    dists = a.get("sic3_proj_dists") or []
    proj = median(dists) if dists else None
    rows.append(_row(
        id="proj_sic3_median", group="data", method="Bond graph (3-fold Si)",
        quantity="Projected Si–C median, 3-fold Si", unit="Å", value=proj, reference=m3["data_SiC_A"],
        tolerance="inside measured 95 % interval",
        verdict="info" if proj is None else ("pass" if m3["data_SiC_A_lo"] <= proj <= m3["data_SiC_A_hi"] else "fail"),
    ))
    rows.append(_row(
        id="cc_r0", group="data", method="PMF + Morse (C–C)", quantity="C–C r₀", unit="Å",
        value=a.get("cc_r0"), reference=1.42, tolerance="—", verdict="not_a_test",
    ))

    dz_mace = mace_vertical_sic_a(ref)
    dz = a.get("buckling_dz")
    rows.append(_row(
        id="buckling_dz", group="inputs", method="Si@C3 buckling correction (config)",
        quantity="Assumed vertical Si–C offset", unit="Å", value=dz, reference=dz_mace,
        tolerance=f"±{TOLERANCES['buckling_A']:.2f} Å", verdict=_within(dz, dz_mace, TOLERANCES["buckling_A"]),
    ))

    for rid, method, key in [
        ("r0_pmf", "PMF + Morse (Si@C3)", "sic3_r0"),
        ("r0_dsm", "Denoising score matching (all Si)", "dsm_sic_r0"),
        ("r0_nnp", "Behler–Parrinello NNP", "nnp_sic_r0"),
        ("r0_bond_order", "Erhart–Albe ABOP (published, not fitted)", "bo_sic3_r0"),
    ]:
        v = a.get(key)
        rows.append(_row(
            id=rid, group="bond_length", method=method, quantity="Si–C r₀, 3D", unit="Å", value=v,
            reference=dft_r0, mace_value=ref["mace"]["SiC"]["r0"],
            tolerance=f"±{TOLERANCES['bond_length_A']:.2f} Å", verdict=_within(v, dft_r0, TOLERANCES["bond_length_A"]),
        ))

    for rid, method, num, den in [
        ("ratio_pmf", "PMF + Morse (Si@C3 / C–C)", "sic3_k", "cc_k"),
        ("ratio_dsm", "Denoising score matching", "dsm_sic_k", "dsm_cc_k"),
        ("ratio_nnp", "Behler–Parrinello NNP", "nnp_sic_k", "nnp_cc_k"),
        ("ratio_bond_order", "ABOP Si–C / Lindsay–Broido C–C", "bo_sic_k", "bo_cc_k"),
    ]:
        v = _ratio(a.get(num), a.get(den))
        rows.append(_row(
            id=rid, group="stiffness_ratio", method=method, quantity="k_SiC / k_CC", unit="", value=v,
            reference=ratio_ref, tolerance=f"±{TOLERANCES['stiffness_ratio']:.2f}",
            verdict=_within(v, ratio_ref, TOLERANCES["stiffness_ratio"]),
        ))

    rows.append(_row(
        id="k_abs_pmf", group="absolute_stiffness", method="PMF + Morse (Si@C3)", quantity="k_SiC",
        unit="eV/Å²", value=a.get("sic3_k"), reference=ref["mace"]["SiC"]["k"], tolerance="—",
        verdict="not_a_test",
        note="T_eff comes from an assumed k_CC and centre scatter is localisation error plus static disorder, "
             "so equipartition does not give an absolute k.",
    ))
    rows.append(_row(
        id="md_gr_overlap", group="in_sample", method="Langevin NVT MD",
        quantity="g(r) overlap with the fitted histograms", unit="", value=a.get("gr_overlap"),
        reference=None, tolerance="—", verdict="not_a_test",
    ))

    sic3_reviews = [r for r in reviewed_sites.values() if r.get("envClass") == "pyramidal_sic3"]
    heights = [r["anchorSiDzA"] for r in sic3_reviews]
    imported = sum(1 for r in sic3_reviews if r.get("origin") in ("traces_json", "csv"))
    mean_h = sum(heights) / len(heights) if heights else None
    rows.append(_row(
        id="surrogate_si_height", group="surrogate",
        method=f"Morse surrogate z-relaxation ({len(heights)} reviewed Si@C3"
               + (f", {imported} imported" if imported else "") + ")",
        quantity="Si height above lattice plane", unit="Å", value=mean_h, reference=ref["dft"]["si_height"],
        mace_value=ref["dft"]["si_height_mace"], tolerance=f"±{TOLERANCES['si_height_A']:.2f} Å",
        verdict="info" if mean_h is None else _within(mean_h, ref["dft"]["si_height"], TOLERANCES["si_height_A"]),
    ))

    tested = [r for r in rows if r["verdict"] in ("pass", "fail")]
    return {
        "referenceModel": ref["model_label"],
        "rows": rows,
        "testedCount": len(tested),
        "passCount": sum(1 for r in tested if r["verdict"] == "pass"),
        "failCount": sum(1 for r in tested if r["verdict"] == "fail"),
        "reviewedSiteCount": len(reviewed_sites),
    }
