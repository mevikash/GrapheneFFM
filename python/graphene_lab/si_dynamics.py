"""
50-Frame Si Atom Tracking (Hungarian Linear Sum Assignment), Stage-Drift Correction,
Jump Detection, and Kramers Migration Barrier Estimation.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment as _scipy_lsa


def linear_sum_assignment(cost_matrix: List[List[float]]) -> List[Tuple[int, int]]:
    if not cost_matrix or not cost_matrix[0]:
        return []
    r_idx, c_idx = _scipy_lsa(np.asarray(cost_matrix, dtype=np.float64))
    return sorted([(int(r), int(c)) for r, c in zip(r_idx, c_idx)], key=lambda p: p[0])


def _estimate_frame_drift_a(prev_fg: Dict[str, Any], curr_fg: Dict[str, Any]) -> Tuple[float, float]:
    prev_c = [a for a in prev_fg["atoms"] if a["role"] == "C_bulk"]
    curr_c = [a for a in curr_fg["atoms"] if a["role"] == "C_bulk"]
    if len(prev_c) < 20 or len(curr_c) < 20:
        return 0.0, 0.0
    stride = max(1, len(prev_c) // 120)
    dxs, dys = [], []
    for i in range(0, len(prev_c), stride):
        a = prev_c[i]
        best_d2, best_dx, best_dy = 1.0, 0.0, 0.0
        found = False
        for b in curr_c:
            dx, dy = b["xA"] - a["xA"], b["yA"] - a["yA"]
            d2 = dx * dx + dy * dy
            if d2 < best_d2:
                best_d2, best_dx, best_dy, found = d2, dx, dy, True
        if found:
            dxs.append(best_dx)
            dys.append(best_dy)
    if len(dxs) < 10:
        return 0.0, 0.0
    return float(np.median(dxs)), float(np.median(dys))


def analyze_si_dynamics(
    frame_graphs: List[Dict[str, Any]],
    kbt_eff_ev: float,
    sic_morse: Dict[str, Any],
    frame_interval_sec: float = 33.5,
    max_track_gate_a: float = 3.6,
    jump_min_a: float = 1.15,
    jump_max_a: float = 2.85,
) -> Dict[str, Any]:
    """Track Si atoms across all 50 frames and extract Kramers vs Morse bridge barriers."""
    frame_drift = [{"frame": 0, "dxA": 0.0, "dyA": 0.0}]
    jumps: List[Dict[str, Any]] = []
    trajectories: List[Dict[str, Any]] = []
    next_id = 1

    prev_si = [a for a in frame_graphs[0]["atoms"] if a["species"] == 1] if frame_graphs else []
    prev_tids: List[int] = []
    for a in prev_si:
        tid = next_id
        next_id += 1
        prev_tids.append(tid)
        trajectories.append({
            "trackId": tid,
            "points": [{"frame": 0, "xA": a["xA"], "yA": a["yA"], "row": a["row"], "col": a["col"], "role": a["role"]}],
            "totalPathA": 0.0, "netDisplacementA": 0.0, "maxStepA": 0.0, "jumpCount": 0,
        })

    total_si_pairs = 0
    for f in range(1, len(frame_graphs)):
        dx_d, dy_d = _estimate_frame_drift_a(frame_graphs[f - 1], frame_graphs[f])
        frame_drift.append({"frame": f, "dxA": dx_d, "dyA": dy_d})
        curr_si = [a for a in frame_graphs[f]["atoms"] if a["species"] == 1]
        curr_tids = [-1] * len(curr_si)

        if prev_si and curr_si:
            cost = [[math.hypot(ca["xA"] - pa["xA"] - dx_d, ca["yA"] - pa["yA"] - dy_d) for ca in curr_si] for pa in prev_si]
            for r_i, c_i in linear_sum_assignment(cost):
                step_a = cost[r_i][c_i]
                if step_a <= max_track_gate_a:
                    tid = prev_tids[r_i]
                    curr_tids[c_i] = tid
                    total_si_pairs += 1
                    traj = trajectories[tid - 1]
                    pa, ca = prev_si[r_i], curr_si[c_i]
                    traj["points"].append({"frame": f, "xA": ca["xA"], "yA": ca["yA"], "row": ca["row"], "col": ca["col"], "role": ca["role"]})
                    traj["totalPathA"] += step_a
                    traj["maxStepA"] = max(traj["maxStepA"], step_a)
                    if jump_min_a <= step_a <= jump_max_a:
                        traj["jumpCount"] += 1
                        jumps.append({
                            "trackId": tid, "fromFrame": f - 1, "toFrame": f, "displacementA": step_a,
                            "fromX": pa["xA"], "fromY": pa["yA"], "toX": ca["xA"], "toY": ca["yA"],
                            "fromRole": pa["role"], "toRole": ca["role"],
                        })

        for j, ca in enumerate(curr_si):
            if curr_tids[j] == -1:
                tid = next_id
                next_id += 1
                curr_tids[j] = tid
                trajectories.append({
                    "trackId": tid,
                    "points": [{"frame": f, "xA": ca["xA"], "yA": ca["yA"], "row": ca["row"], "col": ca["col"], "role": ca["role"]}],
                    "totalPathA": 0.0, "netDisplacementA": 0.0, "maxStepA": 0.0, "jumpCount": 0,
                })
        prev_si, prev_tids = curr_si, curr_tids

    for tr in trajectories:
        if len(tr["points"]) >= 2:
            p0, p1 = tr["points"][0], tr["points"][-1]
            tr["netDisplacementA"] = math.hypot(p1["xA"] - p0["xA"], p1["yA"] - p0["yA"])

    trajectories.sort(key=lambda t: (-len(t["points"]), -t["jumpCount"]))
    total_exp_sec = max(frame_interval_sec, total_si_pairs * frame_interval_sec)
    hop_rate = max(0.5, float(len(jumps))) / total_exp_sec
    attempt_freq = 1e4
    kramers_ev = max(0.4, -kbt_eff_ev * math.log(min(0.9, hop_rate / attempt_freq)))
    e_bridge = math.exp(-sic_morse["a"] * 0.55)
    morse_bridge_ev = 2.0 * sic_morse["De"] * (1.0 - e_bridge) ** 2

    return {
        "trajectories": trajectories,
        "jumps": jumps,
        "frameDriftA": frame_drift,
        "totalSiFramePairs": total_si_pairs,
        "hopRatePerSec": hop_rate,
        "attemptFreqHz": attempt_freq,
        "kramersBarrierEv": kramers_ev,
        "morseBridgeBarrierEv": morse_bridge_ev,
        "frameIntervalSec": frame_interval_sec,
    }
