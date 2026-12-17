"""
Boltzmann Potential-of-Mean-Force (PMF) inversion, equipartition e-beam effective
temperature calibration, and damped Levenberg-Marquardt Morse fitting.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

KB_EV_PER_K = 8.617333262e-5


def evaluate_morse_u(r: float, r0: float, De: float, a: float) -> float:
    e = math.exp(-a * (r - r0))
    term = 1.0 - e
    return De * term * term - De


def evaluate_morse_f(r: float, r0: float, De: float, a: float) -> float:
    e = math.exp(-a * (r - r0))
    return -2.0 * a * De * (1.0 - e) * e


def calibrate_effective_temperature(
    cc_dists: List[float],
    ref_cc_stiffness_ev_a2: float = 42.0,
    loc_noise_sigma_a: float = 0.04,
) -> Dict[str, float]:
    """Calibrate k_B T_eff = k_CC * (sigma_obs^2 - sigma_loc^2) from bulk C-C bond fluctuations."""
    if not cc_dists:
        return {
            "kbtEffEv": 0.25,
            "tEffK": 0.25 / KB_EV_PER_K,
            "meanCcA": 1.42,
            "sigmaObsA": 0.085,
            "sigmaThermalA": 0.075,
        }
    core = [d for d in cc_dists if 1.12 <= d <= 1.72]
    arr = core if len(core) >= 20 else cc_dists
    mean = sum(arr) / len(arr)
    var = sum((d - mean) ** 2 for d in arr) / max(1, len(arr) - 1)
    sigma_obs = math.sqrt(var)
    thermal_var = max(0.0009, sigma_obs * sigma_obs - loc_noise_sigma_a * loc_noise_sigma_a)
    sigma_th = math.sqrt(thermal_var)
    kbt_eff = ref_cc_stiffness_ev_a2 * thermal_var
    return {
        "kbtEffEv": kbt_eff,
        "tEffK": kbt_eff / KB_EV_PER_K,
        "meanCcA": mean,
        "sigmaObsA": sigma_obs,
        "sigmaThermalA": sigma_th,
    }


def _solve_linear_4(A: List[List[float]], b: List[float]) -> Optional[List[float]]:
    M = [list(A[i]) + [b[i]] for i in range(4)]
    for col in range(4):
        pivot = col
        for row in range(col + 1, 4):
            if abs(M[row][col]) > abs(M[pivot][col]):
                pivot = row
        if abs(M[pivot][col]) < 1e-12:
            return None
        if pivot != col:
            M[col], M[pivot] = M[pivot], M[col]
        diag = M[col][col]
        for j in range(col, 5):
            M[col][j] /= diag
        for row in range(4):
            if row == col:
                continue
            factor = M[row][col]
            for j in range(col, 5):
                M[row][j] -= factor * M[col][j]
    return [M[0][4], M[1][4], M[2][4], M[3][4]]


def fit_morse_to_pmf(
    rs: List[float],
    us: List[float],
    weights: List[float],
    init_r0: float,
    init_k: float,
    prior_de: float,
) -> Dict[str, Any]:
    """Damped Levenberg-Marquardt fitter for shifted Morse potential to U_PMF(r)."""
    num_k = sum(w * (r - init_r0) ** 2 * u for r, u, w in zip(rs, us, weights))
    den_k = sum(w * (r - init_r0) ** 4 for r, w in zip(rs, weights))
    est_k = max(5.0, min(80.0, (2.0 * num_k) / den_k)) if den_k > 1e-8 else init_k

    r0 = init_r0
    De = max(2.0, min(7.5, prior_de))
    a = max(1.1, min(3.4, math.sqrt(max(4.0, est_k) / (2.0 * De))))
    offset = 0.0

    n = len(rs)
    if n < 4:
        return {
            "r0": r0, "De": De, "a": a, "k": 2.0 * a * a * De,
            "rSquared": 0.0, "rmseEv": 0.0, "sampleCount": n,
        }

    def _loss(p_r0: float, p_de: float, p_a: float, p_off: float) -> float:
        s = sum(
            w * ((p_de * (1.0 - math.exp(-p_a * (r - p_r0))) ** 2 + p_off) - u) ** 2
            for r, u, w in zip(rs, us, weights)
        )
        return s + 0.08 * (p_de - prior_de) ** 2

    lam = 1e-2
    cur_loss = _loss(r0, De, a, offset)

    for _ in range(80):
        H = [[0.0] * 4 for _ in range(4)]
        g = [0.0] * 4
        for r, u, w in zip(rs, us, weights):
            dr = r - r0
            e = math.exp(-a * dr)
            one_m = 1.0 - e
            pred = De * one_m * one_m + offset
            resid = pred - u
            J = [-2.0 * De * one_m * a * e, one_m * one_m, 2.0 * De * one_m * dr * e, 1.0]
            for p in range(4):
                g[p] += w * J[p] * resid
                for q in range(4):
                    H[p][q] += w * J[p] * J[q]
        g[1] += 0.08 * (De - prior_de)
        H[1][1] += 0.08
        for p in range(4):
            H[p][p] += lam * (H[p][p] + 1e-4)

        step = _solve_linear_4(H, [-g[0], -g[1], -g[2], -g[3]])
        if step is None:
            lam *= 10.0
            continue

        c_r0 = max(init_r0 - 0.16, min(init_r0 + 0.16, r0 + step[0]))
        c_de = max(2.0, min(7.5, De + step[1]))
        c_a = max(1.05, min(3.4, a + step[2]))
        c_off = max(-0.22, min(0.22, offset + step[3]))
        c_loss = _loss(c_r0, c_de, c_a, c_off)

        if c_loss < cur_loss:
            imp = cur_loss - c_loss
            r0, De, a, offset, cur_loss = c_r0, c_de, c_a, c_off, c_loss
            lam = max(1e-6, lam * 0.4)
            if imp < 1e-9:
                break
        else:
            lam = min(1e5, lam * 4.0)

    mean_u = sum(us) / n
    ss_res = sum((De * (1.0 - math.exp(-a * (r - r0))) ** 2 + offset - u) ** 2 for r, u in zip(rs, us))
    ss_tot = sum((u - mean_u) ** 2 for u in us)
    r_sq = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-9 else 0.0

    return {
        "r0": r0,
        "De": De,
        "a": a,
        "k": 2.0 * a * a * De,
        "rSquared": r_sq,
        "rmseEv": math.sqrt(ss_res / n),
        "sampleCount": n,
    }


def discover_pmf_and_morse(
    label: str,
    pair_type: str,
    raw_dists: List[float],
    kbt_eff_ev: float,
    r_min: Optional[float] = None,
    r_max: Optional[float] = None,
    bin_width: float = 0.03,
    buckling_dz_a: float = 0.0,
    prior_de: Optional[float] = None,
    min_count_threshold: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute g(r), U_PMF(r) = -k_B T_eff ln g(r), and analytical Morse parameters."""
    is_sisi = pair_type == "Si-Si"
    r0_min = r_min if r_min is not None else (1.65 if is_sisi else 1.05)
    r0_max = r_max if r_max is not None else (3.05 if is_sisi else 2.35)
    p_de = prior_de if prior_de is not None else (5.18 if pair_type == "C-C" else 3.24 if is_sisi else 3.45)
    min_cnt = min_count_threshold if min_count_threshold is not None else (18 if pair_type == "C-C" else 2 if is_sisi else 4)

    dists = [math.sqrt(r * r + buckling_dz_a * buckling_dz_a) for r in raw_dists] if buckling_dz_a > 0 else list(raw_dists)
    num_bins = round((r0_max - r0_min) / bin_width)
    counts = [0.0] * num_bins
    valid = [d for d in dists if r0_min <= d < r0_max]
    for d in valid:
        idx = int((d - r0_min) / bin_width)
        if 0 <= idx < num_bins:
            counts[idx] += 1.0

    mean_bond = sum(valid) / len(valid) if valid else (1.42 if pair_type == "C-C" else 2.35 if is_sisi else 1.76)
    std_bond = math.sqrt(sum((d - mean_bond) ** 2 for d in valid) / (len(valid) - 1)) if len(valid) > 1 else 0.12

    smooth = [
        0.2 * (counts[i - 1] if i > 0 else counts[i]) + 0.6 * counts[i] + 0.2 * (counts[i + 1] if i < num_bins - 1 else counts[i])
        for i in range(num_bins)
    ]

    s_min = 1.25 if pair_type == "C-C" else 2.02 if is_sisi else 1.52
    s_max = 1.60 if pair_type == "C-C" else 2.72 if is_sisi else 2.12
    gr_raw = [0.0] * num_bins
    max_gr, peak_idx = 0.0, 0
    for i in range(num_bins):
        r = r0_min + (i + 0.5) * bin_width
        g = smooth[i] / (2.0 * math.pi * r * bin_width)
        gr_raw[i] = g
        if s_min <= r <= s_max and g > max_gr:
            max_gr, peak_idx = g, i

    peak_r = r0_min + (peak_idx + 0.5) * bin_width if max_gr > 0 else (2.35 if is_sisi else 1.76)
    half_win = 0.22 if pair_type == "C-C" else 0.34 if is_sisi else 0.26

    fit_rs, fit_us, fit_ws = [], [], []
    for i in range(num_bins):
        r = r0_min + (i + 0.5) * bin_width
        g_norm = gr_raw[i] / max_gr if max_gr > 0 else 0.0
        if counts[i] >= min_cnt and g_norm > 0.20 and abs(r - peak_r) <= half_win:
            fit_rs.append(r)
            fit_us.append(-kbt_eff_ev * math.log(g_norm))
            fit_ws.append(math.sqrt(counts[i]))

    init_k = kbt_eff_ev / max(0.002, std_bond * std_bond)
    morse = fit_morse_to_pmf(fit_rs, fit_us, fit_ws, peak_r, init_k, p_de)

    points = []
    for i in range(num_bins):
        r = r0_min + (i + 0.5) * bin_width
        g_norm = gr_raw[i] / max_gr if max_gr > 0 else 0.0
        has_sup = counts[i] >= min_cnt and g_norm > 0.14 and abs(r - peak_r) <= half_win + 0.06
        points.append({
            "r": r,
            "gr": g_norm,
            "uPmf": (-kbt_eff_ev * math.log(g_norm) - morse["De"]) if has_sup else None,
            "uMorse": evaluate_morse_u(r, morse["r0"], morse["De"], morse["a"]),
            "fMorse": evaluate_morse_f(r, morse["r0"], morse["De"], morse["a"]),
            "count": counts[i],
        })

    return {
        "label": label,
        "pairType": pair_type,
        "morse": morse,
        "points": points,
        "meanBondA": mean_bond,
        "stdBondA": std_bond,
        "bucklingDzA": buckling_dz_a,
    }
