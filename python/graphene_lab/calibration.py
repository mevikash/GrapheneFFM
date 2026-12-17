"""
Pixel-to-Angstrom STEM calibration, 50-frame 2D g(r) inter-shell valley detection,
and per-Si adaptive largest-shell-gap molecular coordination graph builder.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.spatial import cKDTree

from .bond_order import tersoff_cutoff

GRAPHENE_CC_REF_A = 1.420


def unpack_stem_frames(payload: Dict[str, Any]) -> List[List[Dict[str, Any]]]:
    """Unpack compact JSON `[row, col, species, ...]` arrays into frame atom lists."""
    stride = int(payload.get("stride", 3))
    frames: List[List[Dict[str, Any]]] = []
    for flat in payload["frames"]:
        n = len(flat) // stride
        frame_atoms: List[Dict[str, Any]] = []
        for i in range(n):
            base = i * stride
            frame_atoms.append({
                "row": float(flat[base]),
                "col": float(flat[base + 1]),
                "species": 1 if float(flat[base + 2]) >= 0.5 else 0,
            })
        frames.append(frame_atoms)
    return frames


def detect_shell_valley(
    dists_a: np.ndarray,
    r_min_a: float,
    r_max_a: float,
    first_range: Tuple[float, float],
    valley_range: Tuple[float, float],
    second_range: Tuple[float, float],
    switching_width_da: float,
) -> Dict[str, Any]:
    step = 0.05
    edges = np.arange(r_min_a, r_max_a + step * 0.5, step)
    counts, _ = np.histogram(dists_a, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    gr = counts / (2.0 * math.pi * centers * step + 1e-12)
    smooth = np.convolve(gr, [0.22, 0.56, 0.22], mode="same")
    norm = float(np.max(smooth)) if len(smooth) and np.max(smooth) > 0 else 1.0

    def _ext(rng: Tuple[float, float], find_max: bool, fallback: float) -> float:
        mask = (centers >= rng[0]) & (centers <= rng[1])
        if not np.any(mask):
            return fallback
        sub = smooth[mask]
        csub = centers[mask]
        idx = int(np.argmax(sub) if find_max else np.argmin(sub))
        return float(csub[idx])

    first_peak = _ext(first_range, True, first_range[0] + 0.2)
    valley_center = _ext(valley_range, False, 0.5 * (valley_range[0] + valley_range[1]))
    second_peak = _ext(second_range, True, second_range[0] + 0.3)

    hist = []
    for r_val, g_val in zip(centers, smooth):
        fc, _ = tersoff_cutoff(float(r_val), valley_center, switching_width_da)
        hist.append({"rA": float(r_val), "grNorm": float(g_val / norm), "fc": float(fc)})

    return {
        "rMinA": r_min_a,
        "rMaxA": r_max_a,
        "valleyCenterA": valley_center,
        "switchingWidthDA": switching_width_da,
        "firstPeakA": first_peak,
        "secondPeakA": second_peak,
        "histogram": hist,
    }


def calibrate_scale(frames: List[List[Dict[str, Any]]], image_width_px: int = 512) -> Dict[str, Any]:
    """Calibrate A/px from the bulk C-C 1st-neighbor peak (1.420 A) and detect 50-frame shell valleys."""
    min_px, max_px, bin_step = 5.0, 22.0, 0.1
    edges = np.arange(min_px, max_px + bin_step * 0.5, bin_step)
    raw_counts = np.zeros(len(edges) - 1, dtype=np.float64)

    frame_stride = 2 if len(frames) > 15 else 1
    cc_sample_px: List[np.ndarray] = []
    sic_sample_px: List[np.ndarray] = []
    sisi_sample_px: List[np.ndarray] = []

    for fi in range(0, len(frames), frame_stride):
        atoms = frames[fi]
        xy = np.array([[a["col"], a["row"]] for a in atoms], dtype=np.float64)
        sp = np.array([a["species"] for a in atoms], dtype=np.int32)
        tree = cKDTree(xy)
        pairs = tree.query_pairs(r=24.0, output_type="ndarray")
        if len(pairs) == 0:
            continue
        d = np.linalg.norm(xy[pairs[:, 0]] - xy[pairs[:, 1]], axis=1)
        s1, s2 = sp[pairs[:, 0]], sp[pairs[:, 1]]

        cc_mask = (s1 == 0) & (s2 == 0) & (d >= min_px) & (d < max_px)
        cc_d = d[cc_mask]
        if len(cc_d):
            c_hist, _ = np.histogram(cc_d, bins=edges)
            raw_counts += c_hist
            if fi % 4 == 0:
                cc_sample_px.append(cc_d[::2])

        sic_d = d[(s1 != s2) & (d >= 4.0) & (d <= 22.0)]
        if len(sic_d):
            sic_sample_px.append(sic_d)

        sisi_d = d[(s1 == 1) & (s2 == 1) & (d >= 6.0) & (d <= 24.0)]
        if len(sisi_d):
            sisi_sample_px.append(sisi_d)

    centers = 0.5 * (edges[:-1] + edges[1:])
    gr_counts = raw_counts / centers
    smooth = np.convolve(gr_counts, [0.061, 0.242, 0.394, 0.242, 0.061], mode="same")

    mask1 = (centers >= 6.0) & (centers <= 12.0)
    idx1 = int(np.where(mask1)[0][np.argmax(smooth[mask1])])
    if 0 < idx1 < len(smooth) - 1:
        yL, yC, yR = smooth[idx1 - 1], smooth[idx1], smooth[idx1 + 1]
        denom = yL - 2.0 * yC + yR
        delta1 = 0.5 * (yL - yR) / denom if abs(denom) > 1e-9 else 0.0
    else:
        delta1 = 0.0
    peak_cc_px = float(centers[idx1] + delta1 * bin_step)

    w_mask = np.abs(centers - peak_cc_px) <= 1.35
    sum_w = float(np.sum(raw_counts[w_mask]))
    cc_sigma_px = float(np.sqrt(np.sum(raw_counts[w_mask] * ((centers[w_mask] - peak_cc_px) ** 2)) / sum_w)) if sum_w > 0 else 0.6

    expected2 = peak_cc_px * math.sqrt(3.0)
    mask2 = (centers >= expected2 - 2.2) & (centers <= expected2 + 2.2)
    idx2 = int(np.where(mask2)[0][np.argmax(smooth[mask2])]) if np.any(mask2) else idx1
    if 0 < idx2 < len(smooth) - 1:
        y2L, y2C, y2R = smooth[idx2 - 1], smooth[idx2], smooth[idx2 + 1]
        denom2 = y2L - 2.0 * y2C + y2R
        delta2 = 0.5 * (y2L - y2R) / denom2 if abs(denom2) > 1e-9 else 0.0
    else:
        delta2 = 0.0
    second_peak_px = float(centers[idx2] + delta2 * bin_step)

    ang_per_px = GRAPHENE_CC_REF_A / peak_cc_px
    fov_nm = (image_width_px * ang_per_px) / 10.0

    cc_all_a = (np.concatenate(cc_sample_px) if cc_sample_px else np.array([9.0])) * ang_per_px
    sic_all_a = (np.concatenate(sic_sample_px) if sic_sample_px else np.array([11.2])) * ang_per_px
    sisi_all_a = (np.concatenate(sisi_sample_px) if sisi_sample_px else np.array([15.0])) * ang_per_px

    return {
        "peakCcPx": peak_cc_px,
        "secondPeakCcPx": second_peak_px,
        "secondToFirstRatio": second_peak_px / peak_cc_px,
        "angstromPerPx": ang_per_px,
        "fovNm": fov_nm,
        "ccSigmaPx": cc_sigma_px,
        "ccSigmaA": cc_sigma_px * ang_per_px,
        "ccShell": detect_shell_valley(cc_all_a, 1.0, 3.0, (1.25, 1.58), (1.68, 2.08), (2.25, 2.68), 0.16),
        "sicShell": detect_shell_valley(sic_all_a, 1.0, 3.2, (1.45, 1.85), (1.95, 2.38), (2.48, 2.95), 0.18),
        "sisiShell": detect_shell_valley(sisi_all_a, 1.6, 3.6, (2.05, 2.55), (2.58, 3.05), (3.08, 3.55), 0.16),
    }


def build_frame_graph(
    frame_index: int,
    raw_atoms: List[Dict[str, Any]],
    angstrom_per_px: float,
    r_cut_cc_a: float = 1.85,
    r_cut_sic_a: float = 2.18,
    exclude_edge_atoms: bool = True,
    cutoff_switch_da: float = 0.16,
    use_adaptive_shell_gap: bool = True,
    r_cut_sisi_a: float = 2.72,
) -> Dict[str, Any]:
    """Construct calibrated bond graph with per-Si shell-gap classification and smooth f_c(r)."""
    n = len(raw_atoms)
    xy = np.array([[a["col"] * angstrom_per_px, a["row"] * angstrom_per_px] for a in raw_atoms], dtype=np.float64)
    sp = np.array([a["species"] for a in raw_atoms], dtype=np.int32)

    search_cc = r_cut_cc_a + cutoff_switch_da
    search_sic = max(r_cut_sic_a + cutoff_switch_da, 2.45) if use_adaptive_shell_gap else r_cut_sic_a + cutoff_switch_da
    search_sisi = r_cut_sisi_a + cutoff_switch_da
    max_cut = max(search_cc, search_sic, search_sisi)

    tree = cKDTree(xy)
    pairs = tree.query_pairs(r=max_cut + 0.05, output_type="ndarray")

    c_nbrs_of: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    si_nbrs_of: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    raw_pairs: List[Tuple[int, int, float, str]] = []

    for i_raw, j_raw in pairs:
        i, j = int(i_raw), int(j_raw)
        dist_a = float(math.hypot(xy[j, 0] - xy[i, 0], xy[j, 1] - xy[i, 1]))
        if dist_a < 0.72:
            continue
        s1, s2 = int(sp[i]), int(sp[j])
        if s1 == 0 and s2 == 0 and dist_a <= search_cc:
            raw_pairs.append((i, j, dist_a, "C-C"))
            c_nbrs_of[i].append((j, dist_a))
            c_nbrs_of[j].append((i, dist_a))
        elif s1 != s2 and dist_a <= search_sic:
            raw_pairs.append((i, j, dist_a, "Si-C"))
            if s1 == 1:
                c_nbrs_of[i].append((j, dist_a))
                si_nbrs_of[j].append((i, dist_a))
            else:
                si_nbrs_of[i].append((j, dist_a))
                c_nbrs_of[j].append((i, dist_a))
        elif s1 == 1 and s2 == 1 and dist_a <= search_sisi:
            raw_pairs.append((i, j, dist_a, "Si-Si"))
            si_nbrs_of[i].append((j, dist_a))
            si_nbrs_of[j].append((i, dist_a))

    si_accepted_bonds: Dict[Tuple[int, int], float] = {}
    si_shell_count = np.zeros(n, dtype=np.int32)
    si_eff_coord = np.zeros(n, dtype=np.float64)

    for i in range(n):
        if sp[i] != 1:
            continue
        sorted_c = sorted(c_nbrs_of[i], key=lambda item: item[1])
        if use_adaptive_shell_gap:
            cands = [nb for nb in sorted_c if nb[1] <= 2.42]
            if len(cands) <= 3:
                shell_size = sum(1 for nb in cands if nb[1] <= r_cut_sic_a + cutoff_switch_da * 0.7)
            else:
                d3, d4 = cands[2][1], cands[3][1]
                d5 = cands[4][1] if len(cands) >= 5 else 2.70
                gap34, gap45 = d4 - d3, d5 - d4
                shell_size = 4 if (d4 <= 2.18 and gap45 > max(0.22, gap34 * 1.25)) else 3
        else:
            shell_size = sum(1 for nb in sorted_c if nb[1] <= r_cut_sic_a)

        eff_z = 0.0
        for k, (j, dist_a) in enumerate(sorted_c):
            fc, _ = tersoff_cutoff(dist_a, r_cut_sic_a, cutoff_switch_da)
            if k < shell_size:
                w = max(0.35, fc) if use_adaptive_shell_gap else fc
                si_accepted_bonds[(i, j)] = w
                eff_z += w
        si_shell_count[i] = shell_size
        si_eff_coord[i] = eff_z

    atoms: List[Dict[str, Any]] = []
    counts = {
        "cBulk": 0, "cSiNeighbor": 0, "cEdge": 0,
        "si3Fold": 0, "si4Fold": 0, "siOther": 0,
        "siSiPairs": 0, "totalC": 0, "totalSi": 0, "totalAtoms": n,
    }

    for i in range(n):
        raw = raw_atoms[i]
        if sp[i] == 1:
            c_n = int(si_shell_count[i])
            si_n = len(si_nbrs_of[i])
            excluded = False
            if c_n == 3:
                role = "Si_3fold"
                counts["si3Fold"] += 1
            elif c_n == 4:
                role = "Si_4fold"
                counts["si4Fold"] += 1
            else:
                role = "Si_other"
                counts["siOther"] += 1
                if exclude_edge_atoms and c_n < 3:
                    excluded = True
            atoms.append({
                "id": i, "row": raw["row"], "col": raw["col"], "species": 1,
                "xA": float(xy[i, 0]), "yA": float(xy[i, 1]),
                "coordination": c_n + si_n, "effectiveCoord": float(si_eff_coord[i]),
                "cNeighborCount": c_n, "siNeighborCount": si_n,
                "role": role, "excluded": excluded,
            })
        else:
            c_n = sum(1 for _, d in c_nbrs_of[i] if d <= r_cut_cc_a + cutoff_switch_da * 0.4)
            eff_c = sum(tersoff_cutoff(d, r_cut_cc_a, cutoff_switch_da)[0] for _, d in c_nbrs_of[i])
            si_n = 0
            for si_idx, _ in si_nbrs_of[i]:
                if (si_idx, i) in si_accepted_bonds:
                    si_n += 1
                    eff_c += si_accepted_bonds[(si_idx, i)]
            coord = c_n + si_n
            excluded = False
            if si_n > 0:
                role = "C_si_neighbor"
                counts["cSiNeighbor"] += 1
            elif coord >= 3 and eff_c >= 2.1:
                role = "C_bulk"
                counts["cBulk"] += 1
            else:
                role = "C_edge"
                counts["cEdge"] += 1
                if exclude_edge_atoms:
                    excluded = True
            atoms.append({
                "id": i, "row": raw["row"], "col": raw["col"], "species": 0,
                "xA": float(xy[i, 0]), "yA": float(xy[i, 1]),
                "coordination": coord, "effectiveCoord": float(eff_c),
                "cNeighborCount": c_n, "siNeighborCount": si_n,
                "role": role, "excluded": excluded,
            })

    bonds: List[Dict[str, Any]] = []
    cc_dists: List[float] = []
    sic_all: List[float] = []
    sic3: List[float] = []
    sic4: List[float] = []
    sisi_dists: List[float] = []
    si_c_neighbors: Dict[int, List[int]] = {}

    for i, j, dist_a, ptype in raw_pairs:
        a1, a2 = atoms[i], atoms[j]
        si_role = None
        if ptype == "C-C":
            if dist_a > r_cut_cc_a + cutoff_switch_da * 0.4:
                continue
            w_fc = tersoff_cutoff(dist_a, r_cut_cc_a, cutoff_switch_da)[0]
        elif ptype == "Si-C":
            si_atom = a1 if a1["species"] == 1 else a2
            c_atom = a1 if a1["species"] == 0 else a2
            w = si_accepted_bonds.get((si_atom["id"], c_atom["id"]))
            if w is None:
                continue
            w_fc = w
            si_role = si_atom["role"]
            si_c_neighbors.setdefault(si_atom["id"], []).append(c_atom["id"])
        else:
            if dist_a > r_cut_sisi_a + cutoff_switch_da * 0.4:
                continue
            w_fc = tersoff_cutoff(dist_a, r_cut_sisi_a, cutoff_switch_da)[0]

        excluded = a1["excluded"] or a2["excluded"]
        bonds.append({
            "i": i, "j": j, "distA": dist_a, "weightFc": w_fc,
            "type": ptype, "siRole": si_role, "excluded": excluded,
        })
        if not excluded:
            if ptype == "C-C" and a1["role"] == "C_bulk" and a2["role"] == "C_bulk":
                cc_dists.append(dist_a)
            elif ptype == "Si-C":
                sic_all.append(dist_a)
                if si_role == "Si_3fold":
                    sic3.append(dist_a)
                elif si_role == "Si_4fold":
                    sic4.append(dist_a)
            elif ptype == "Si-Si":
                sisi_dists.append(dist_a)

    angles_deg: List[float] = []
    for si_idx, nbrs in si_c_neighbors.items():
        si = atoms[si_idx]
        if si["excluded"] or len(nbrs) < 2:
            continue
        sorted_ang = sorted(
            math.atan2(atoms[c]["yA"] - si["yA"], atoms[c]["xA"] - si["xA"])
            for c in nbrs
        )
        for k in range(len(sorted_ang)):
            diff = sorted_ang[(k + 1) % len(sorted_ang)] - sorted_ang[k]
            if diff <= 0:
                diff += 2.0 * math.pi
            deg = math.degrees(diff)
            if 40.0 <= deg <= 175.0:
                angles_deg.append(deg)

    counts["siSiPairs"] = len(sisi_dists)
    counts["totalC"] = counts["cBulk"] + counts["cSiNeighbor"] + counts["cEdge"]
    counts["totalSi"] = counts["si3Fold"] + counts["si4Fold"] + counts["siOther"]

    return {
        "frameIndex": frame_index,
        "atoms": atoms,
        "bonds": bonds,
        "ccDists": cc_dists,
        "sicDistsAll": sic_all,
        "sicDists3Fold": sic3,
        "sicDists4Fold": sic4,
        "siSiDists": sisi_dists,
        "csiCAnglesDeg": angles_deg,
        "counts": counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate STEM dataset & inspect 50-frame cutoffs")
    parser.add_argument("--coords", default="public/data/stem_coords.json")
    args = parser.parse_args()
    payload = json.loads(Path(args.coords).read_text(encoding="utf-8"))
    frames = unpack_stem_frames(payload)
    cal = calibrate_scale(frames, int(payload.get("imageSize", 512)))
    print(json.dumps({
        "angstromPerPx": round(cal["angstromPerPx"], 5),
        "fovNm": round(cal["fovNm"], 3),
        "ccValleyA": round(cal["ccShell"]["valleyCenterA"], 3),
        "sicValleyA": round(cal["sicShell"]["valleyCenterA"], 3),
        "sisiValleyA": round(cal["sisiShell"]["valleyCenterA"], 3),
    }, indent=2))
