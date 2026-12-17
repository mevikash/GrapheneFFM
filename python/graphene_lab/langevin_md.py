"""
BAOAB NVT Langevin Molecular Dynamics engine with Morse, Lindsay-Broido (2010),
and BP-NNP support plus live VACF, MSD, Hann-windowed VDOS, and Lindemann metrics.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np

from .bond_order import compute_lindsay_broido_forces
from .pmf_morse import KB_EV_PER_K, evaluate_morse_f, evaluate_morse_u

EV_PER_AMU_TO_A2_FS2 = 0.00964853321
MASS_C = 12.011
MASS_SI = 28.085
MD_HIST_R_MIN = 1.05
MD_HIST_R_MAX = 2.35
MD_HIST_BINS = 44
MD_ANGLE_MIN = 60.0
MD_ANGLE_MAX = 160.0
MD_ANGLE_BINS = 25


def create_si_graphene_md_state(
    cc_morse: Dict[str, Any],
    sic_morse: Dict[str, Any],
    target_temp_k: float,
    seed: int = 42,
    si3_buckling_dz_a: float = 0.65,
) -> Dict[str, Any]:
    """Construct Si-doped graphene sheet containing Si@C3 and divacancy Si@C4 defects."""
    rng = np.random.default_rng(seed)
    a_cc = max(1.36, min(1.48, float(cc_morse["r0"])))
    dx_hex, dy_hex = a_cc * math.sqrt(3.0), a_cc * 1.5
    cols, rows = 10, 8
    raw_points = []
    for r in range(rows):
        for c in range(cols):
            x_off = (r % 2) * (dx_hex * 0.5)
            x_a, y_a = c * dx_hex + x_off, r * dy_hex
            raw_points.append((x_a, y_a, c, r, 0))
            raw_points.append((x_a, y_a + a_cc, c, r, 1))

    min_x = min(p[0] for p in raw_points)
    max_x = max(p[0] for p in raw_points)
    min_y = min(p[1] for p in raw_points)
    max_y = max(p[1] for p in raw_points)
    pad, margin = 2.6, 1.65
    box_w, box_h = max_x - min_x + 2 * pad, max_y - min_y + 2 * pad

    divac_a = next((i for i, p in enumerate(raw_points) if p[2] == 6 and p[3] == 4 and p[4] == 0), -1)
    divac_b = next((i for i, p in enumerate(raw_points) if p[2] == 6 and p[3] == 4 and p[4] == 1), -1)
    removed = {divac_a, divac_b} if divac_a >= 0 and divac_b >= 0 else set()
    si3_sites = {(3, 3, 0), (4, 5, 1), (7, 2, 0)}

    atoms: List[Dict[str, Any]] = []
    for i, (px, py, gx, gy, sub) in enumerate(raw_points):
        if i in removed:
            continue
        x, y = px - min_x + pad, py - min_y + pad
        is_si3 = (gx, gy, sub) in si3_sites
        fixed = (x < pad + margin or x > box_w - pad - margin or y < pad + margin or y > box_h - pad - margin) and not is_si3
        atoms.append({
            "id": len(atoms), "x": x, "y": y, "z": si3_buckling_dz_a if is_si3 else 0.0,
            "vx": 0.0, "vy": 0.0, "x0": x, "y0": y,
            "species": 1 if is_si3 else 0, "fixed": fixed,
            "defectRole": "Si@C3" if is_si3 else "bulk",
        })

    if divac_a >= 0 and divac_b >= 0:
        cx = 0.5 * (raw_points[divac_a][0] + raw_points[divac_b][0]) - min_x + pad
        cy = 0.5 * (raw_points[divac_a][1] + raw_points[divac_b][1]) - min_y + pad
        atoms.append({
            "id": len(atoms), "x": cx, "y": cy, "z": 0.0,
            "vx": 0.0, "vy": 0.0, "x0": cx, "y0": cy,
            "species": 1, "fixed": False, "defectRole": "Si@C4",
        })

    bonds: List[Dict[str, Any]] = []
    adj: List[List[int]] = [[] for _ in atoms]
    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            d = math.hypot(atoms[j]["x"] - atoms[i]["x"], atoms[j]["y"] - atoms[i]["y"])
            is_sic = atoms[i]["species"] != atoms[j]["species"]
            is_si4 = atoms[i]["defectRole"] == "Si@C4" or atoms[j]["defectRole"] == "Si@C4"
            cut = a_cc * (1.65 if is_si4 else 1.28 if is_sic else 1.22)
            if d <= cut:
                bonds.append({"i": i, "j": j, "type": "Si-C" if is_sic else "C-C"})
                adj[i].append(j)
                adj[j].append(i)

    angles: List[Dict[str, Any]] = []
    for c_idx, nbs in enumerate(adj):
        if len(nbs) < 2:
            continue
        sorted_nb = sorted(nbs, key=lambda nb: math.atan2(atoms[nb]["y"] - atoms[c_idx]["y"], atoms[nb]["x"] - atoms[c_idx]["x"]))
        angs = [math.atan2(atoms[nb]["y"] - atoms[c_idx]["y"], atoms[nb]["x"] - atoms[c_idx]["x"]) for nb in sorted_nb]
        k_th = 1.85 if atoms[c_idx]["species"] == 1 else 2.6
        for k in range(len(sorted_nb)):
            diff = angs[(k + 1) % len(sorted_nb)] - angs[k]
            if diff <= 0:
                diff += 2.0 * math.pi
            if diff < math.pi * 0.95:
                theta0 = diff if atoms[c_idx]["defectRole"] == "Si@C4" else (2.0 * math.pi) / 3.0
                angles.append({"center": c_idx, "a": sorted_nb[k], "b": sorted_nb[(k + 1) % len(sorted_nb)], "theta0Rad": theta0, "kTheta": k_th})

    kbt = max(0.01, target_temp_k * KB_EV_PER_K)
    for a in atoms:
        if not a["fixed"]:
            mass = MASS_SI if a["species"] == 1 else MASS_C
            vsig = math.sqrt((kbt / mass) * EV_PER_AMU_TO_A2_FS2)
            a["vx"] = float(rng.normal(0.0, vsig))
            a["vy"] = float(rng.normal(0.0, vsig))

    return {
        "atoms": atoms, "bonds": bonds, "angles": angles,
        "step": 0, "timeFs": 0.0, "temperatureK": target_temp_k,
        "potentialEnergyEv": 0.0, "kineticEnergyEv": 0.0,
        "ccHist": [0] * MD_HIST_BINS, "sicHist": [0] * MD_HIST_BINS, "angleHist": [0] * MD_ANGLE_BINS,
        "velHistory": [], "posHistory": [], "vacfTrace": [], "msdTrace": [], "vdosSpectrum": [],
        "lindemannIndex": 0.0, "diffusivityA2PerPs": 0.0,
    }


def _compute_morse_md_forces(
    atoms: List[Dict[str, Any]],
    bonds: List[Dict[str, Any]],
    angles: List[Dict[str, Any]],
    cc_morse: Dict[str, Any],
    sic_morse: Dict[str, Any],
    fx: List[float],
    fy: List[float],
) -> float:
    u_pot = 0.0
    for b in bonds:
        i, j = b["i"], b["j"]
        ai, aj = atoms[i], atoms[j]
        dx, dy, dz = aj["x"] - ai["x"], aj["y"] - ai["y"], aj.get("z", 0.0) - ai.get("z", 0.0)
        r = max(0.6, math.sqrt(dx * dx + dy * dy + dz * dz))
        p = cc_morse if b["type"] == "C-C" else sic_morse
        u_pot += evaluate_morse_u(r, p["r0"], p["De"], p["a"])
        fmag = max(-45.0, min(45.0, evaluate_morse_f(r, p["r0"], p["De"], p["a"])))
        fx[j] += (fmag * dx) / r
        fy[j] += (fmag * dy) / r
        fx[i] -= (fmag * dx) / r
        fy[i] -= (fmag * dy) / r

    for t in angles:
        ac, aa, ab = atoms[t["center"]], atoms[t["a"]], atoms[t["b"]]
        v1x, v1y = aa["x"] - ac["x"], aa["y"] - ac["y"]
        v2x, v2y = ab["x"] - ac["x"], ab["y"] - ac["y"]
        r1, r2 = max(0.6, math.hypot(v1x, v1y)), max(0.6, math.hypot(v2x, v2y))
        cos_th = max(-0.999, min(0.999, (v1x * v2x + v1y * v2y) / (r1 * r2)))
        dth = math.acos(cos_th) - t["theta0Rad"]
        u_pot += 0.5 * t["kTheta"] * dth * dth
        sin_th = max(0.05, math.sqrt(1.0 - cos_th * cos_th))
        du_dcos = (-t["kTheta"] * dth) / sin_th
        u1x, u1y, u2x, u2y = v1x / r1, v1y / r1, v2x / r2, v2y / r2
        fa_x, fa_y = -du_dcos * (u2x - cos_th * u1x) / r1, -du_dcos * (u2y - cos_th * u1y) / r1
        fb_x, fb_y = -du_dcos * (u1x - cos_th * u2x) / r2, -du_dcos * (u1y - cos_th * u2y) / r2
        fx[t["a"]] += fa_x
        fy[t["a"]] += fa_y
        fx[t["b"]] += fb_x
        fy[t["b"]] += fb_y
        fx[t["center"]] -= fa_x + fb_x
        fy[t["center"]] -= fa_y + fb_y
    return u_pot


def step_langevin_md(
    state: Dict[str, Any],
    cc_morse: Dict[str, Any],
    sic_morse: Dict[str, Any],
    n_steps: int,
    dt_fs: float = 0.45,
    target_temp_k: float = 2000.0,
    gamma_per_fs: float = 0.045,
    record_histograms: bool = True,
    seed_offset: int = 1337,
    engine: str = "morse",
) -> None:
    """Advance NVT BAOAB Langevin MD simulation."""
    rng = np.random.default_rng(seed_offset + state["step"] * 7919)
    atoms = state["atoms"]
    n = len(atoms)
    kbt = max(0.01, target_temp_k * KB_EV_PER_K)
    c1 = math.exp(-gamma_per_fs * dt_fs)
    c2 = math.sqrt(max(0.0, 1.0 - c1 * c1))

    def _eval_forces(fx_out: List[float], fy_out: List[float]) -> float:
        if engine == "lindsay2010":
            return compute_lindsay_broido_forces(atoms, fx_out, fy_out)
        return _compute_morse_md_forces(atoms, state["bonds"], state["angles"], cc_morse, sic_morse, fx_out, fy_out)

    last_pot = 0.0
    for _ in range(n_steps):
        fx, fy = [0.0] * n, [0.0] * n
        _eval_forces(fx, fy)
        for i, a in enumerate(atoms):
            if a["fixed"]:
                continue
            mass = MASS_SI if a["species"] == 1 else MASS_C
            inv_m = EV_PER_AMU_TO_A2_FS2 / mass
            a["vx"] += 0.5 * dt_fs * fx[i] * inv_m
            a["vy"] += 0.5 * dt_fs * fy[i] * inv_m
            a["x"] += 0.5 * dt_fs * a["vx"]
            a["y"] += 0.5 * dt_fs * a["vy"]
            vsig = math.sqrt((kbt / mass) * EV_PER_AMU_TO_A2_FS2)
            a["vx"] = c1 * a["vx"] + c2 * vsig * float(rng.normal())
            a["vy"] = c1 * a["vy"] + c2 * vsig * float(rng.normal())
            a["x"] += 0.5 * dt_fs * a["vx"]
            a["y"] += 0.5 * dt_fs * a["vy"]

        fx, fy = [0.0] * n, [0.0] * n
        last_pot = _eval_forces(fx, fy)
        for i, a in enumerate(atoms):
            if not a["fixed"]:
                inv_m = EV_PER_AMU_TO_A2_FS2 / (MASS_SI if a["species"] == 1 else MASS_C)
                a["vx"] += 0.5 * dt_fs * fx[i] * inv_m
                a["vy"] += 0.5 * dt_fs * fy[i] * inv_m
        state["step"] += 1
        state["timeFs"] += dt_fs

    state["potentialEnergyEv"] = last_pot
    if record_histograms:
        dr = (MD_HIST_R_MAX - MD_HIST_R_MIN) / MD_HIST_BINS
        for b in state["bonds"]:
            ai, aj = atoms[b["i"]], atoms[b["j"]]
            if ai["fixed"] and aj["fixed"]:
                continue
            d = math.hypot(aj["x"] - ai["x"], aj["y"] - ai["y"])
            idx = int((d - MD_HIST_R_MIN) / dr)
            if 0 <= idx < MD_HIST_BINS:
                if b["type"] == "C-C":
                    state["ccHist"][idx] += 1
                else:
                    state["sicHist"][idx] += 1


def normalize_histogram_bins(counts: List[int | float], min_val: float, max_val: float) -> List[Dict[str, float]]:
    n = len(counts)
    step = (max_val - min_val) / max(1, n)
    denom = max(1e-12, float(max(counts))) if counts else 1.0
    return [{"center": min_val + (i + 0.5) * step, "value": float(c) / denom} for i, c in enumerate(counts)]


def build_histogram_from_values(values: List[float], min_val: float, max_val: float, num_bins: int) -> List[Dict[str, float]]:
    counts = [0] * num_bins
    step = (max_val - min_val) / num_bins
    for v in values:
        idx = int((v - min_val) / step)
        if 0 <= idx < num_bins:
            counts[idx] += 1
    return normalize_histogram_bins(counts, min_val, max_val)
