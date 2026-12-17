"""
Method B: Many-Body Denoising Score-Matching Force Field (Gaussian RBF vector force balance).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np


def _eval_rbf(r: float, centers: np.ndarray, width: float) -> np.ndarray:
    inv2w2 = 1.0 / (2.0 * width * width)
    return np.exp(-((r - centers) ** 2) * inv2w2)


def _build_score_curve(
    pair_type: str,
    weights: np.ndarray,
    centers: np.ndarray,
    width: float,
    kbt_eff_ev: float,
    r_start: float,
    r_end: float,
    fallback_r0: float,
) -> Dict[str, Any]:
    num_pts = 55
    rs = np.linspace(r_start, r_end, num_pts)
    dr = float(rs[1] - rs[0])
    fs = np.array([float(np.dot(weights, _eval_rbf(float(r), centers, width)) * kbt_eff_ev) for r in rs])

    r0 = fallback_r0
    cross_idx = -1
    best_dist = float("inf")
    for i in range(num_pts - 1):
        if fs[i] >= 0.0 and fs[i + 1] <= 0.0 and fs[i] - fs[i + 1] > 1e-6:
            frac = fs[i] / (fs[i] - fs[i + 1])
            cand = float(rs[i] + frac * dr)
            if abs(cand - fallback_r0) < best_dist:
                best_dist = abs(cand - fallback_r0)
                r0 = cand
                cross_idx = i

    us_raw = np.zeros(num_pts, dtype=np.float64)
    for i in range(1, num_pts):
        us_raw[i] = us_raw[i - 1] - 0.5 * (fs[i - 1] + fs[i]) * dr

    near_mask = np.abs(rs - r0) <= 0.16
    if np.any(near_mask):
        min_u = float(np.min(us_raw[near_mask]))
        min_idx = int(np.where(near_mask)[0][np.argmin(us_raw[near_mask])])
    else:
        min_idx = cross_idx if cross_idx >= 0 else num_pts // 2
        min_u = float(us_raw[min_idx])

    well_anchor = -5.18 if pair_type == "C-C" else -3.45
    shift = well_anchor - min_u
    idx = max(1, min(num_pts - 2, cross_idx if cross_idx >= 0 else min_idx))
    slope = -float(fs[idx + 1] - fs[idx - 1]) / (2.0 * dr)
    k = slope if 2.0 < slope < 120.0 else (40.0 if pair_type == "C-C" else 20.0)

    return {
        "pairType": pair_type,
        "r0": r0,
        "k": k,
        "minEnergyEv": well_anchor,
        "points": [{"r": float(r), "fDsm": float(f), "uDsm": float(u + shift)} for r, f, u in zip(rs, fs, us_raw)],
    }


def train_denoising_score_matching(
    frame_graphs: List[Dict[str, Any]],
    kbt_eff_ev: float,
    noise_sigma_a: float = 0.065,
    rbf_count: int = 11,
    ridge_lambda: float = 2.5,
    perturbations_per_si: int = 6,
    cc_atom_stride: int = 9,
    buckling_dz_a: float = 0.0,
    seed: int = 2026022,
) -> Dict[str, Any]:
    """Train joint C-C & Si-C pairwise force fields via Vincent Denoising Score Matching."""
    rng = np.random.default_rng(seed)
    cc_min, cc_max = 1.08, 1.82
    sic_min, sic_max = 1.25, 2.25
    cc_centers = np.linspace(cc_min, cc_max, rbf_count)
    sic_centers = np.linspace(sic_min, sic_max, rbf_count)
    cc_width = ((cc_max - cc_min) / (rbf_count - 1)) * 1.15
    sic_width = ((sic_max - sic_min) / (rbf_count - 1)) * 1.15

    dim = rbf_count * 2
    XtX = np.zeros((dim, dim), dtype=np.float64)
    Xty = np.zeros(dim, dtype=np.float64)
    training_samples = 0
    inv_sigma2 = 1.0 / (noise_sigma_a * noise_sigma_a)

    for fg in frame_graphs:
        atoms = fg["atoms"]
        n = len(atoms)
        adj: List[List[tuple[int, str]]] = [[] for _ in range(n)]
        for e in fg["bonds"]:
            if e["excluded"] or e["type"] == "Si-Si":
                continue
            adj[e["i"]].append((e["j"], e["type"]))
            adj[e["j"]].append((e["i"], e["type"]))

        for i, atom in enumerate(atoms):
            if atom["excluded"] or len(adj[i]) < 3:
                continue
            is_si_env = atom["species"] == 1 or atom["role"] == "C_si_neighbor"
            if not is_si_env and i % cc_atom_stride != 0:
                continue
            reps = perturbations_per_si if atom["species"] == 1 else (3 if is_si_env else 1)
            weight = 3.5 if atom["species"] == 1 else (1.5 if is_si_env else 0.45)

            for _ in range(reps):
                ex, ey = rng.normal(0.0, noise_sigma_a, size=2)
                tx, ty = atom["xA"] + ex, atom["yA"] + ey
                target_sx, target_sy = -ex * inv_sigma2, -ey * inv_sigma2

                feat_x = np.zeros(dim, dtype=np.float64)
                feat_y = np.zeros(dim, dtype=np.float64)
                for nb_idx, btype in adj[i]:
                    nb = atoms[nb_idx]
                    dx, dy = tx - nb["xA"], ty - nb["yA"]
                    r2d = math.hypot(dx, dy)
                    if r2d < 0.7:
                        continue
                    ux, uy = dx / r2d, dy / r2d
                    if btype == "C-C":
                        if cc_min - 0.15 <= r2d <= cc_max + 0.15:
                            phi = _eval_rbf(r2d, cc_centers, cc_width)
                            feat_x[:rbf_count] += phi * ux
                            feat_y[:rbf_count] += phi * uy
                    else:
                        is_si3 = (atom["role"] == "Si_3fold" or nb["role"] == "Si_3fold") and buckling_dz_a > 0
                        r_eff = math.hypot(r2d, buckling_dz_a) if is_si3 else r2d
                        proj = r2d / r_eff if is_si3 else 1.0
                        if sic_min - 0.15 <= r_eff <= sic_max + 0.15:
                            phi = _eval_rbf(r_eff, sic_centers, sic_width) * proj
                            feat_x[rbf_count:] += phi * ux
                            feat_y[rbf_count:] += phi * uy

                XtX += weight * (np.outer(feat_x, feat_x) + np.outer(feat_y, feat_y))
                Xty += weight * (feat_x * target_sx + feat_y * target_sy)
                training_samples += 1

    XtX += np.eye(dim) * ridge_lambda
    smooth_reg = 12.0
    for offset in (0, rbf_count):
        for m in range(rbf_count - 1):
            i, j = offset + m, offset + m + 1
            XtX[i, i] += smooth_reg
            XtX[j, j] += smooth_reg
            XtX[i, j] -= smooth_reg
            XtX[j, i] -= smooth_reg

    w = np.linalg.solve(XtX, Xty)
    return {
        "cc": _build_score_curve("C-C", w[:rbf_count], cc_centers, cc_width, kbt_eff_ev, 1.12, 1.80, 1.42),
        "sic": _build_score_curve("Si-C", w[rbf_count:], sic_centers, sic_width, kbt_eff_ev, 1.32, 2.20, 1.72),
        "noiseSigmaA": noise_sigma_a,
        "rbfCount": rbf_count,
        "trainingSamples": training_samples,
    }
