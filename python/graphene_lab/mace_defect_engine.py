"""
Defect-zoom surrogate engine: 50-frame Si environment taxonomy, user/agent bounding boxes,
xy-locked z-relaxation and NVT MD.

The energy is a Morse pair potential plus an angular three-body term. C–C and Si–C pairs use
the Morse law fitted to MACE-MP-0 constrained scans in the reference runs (src/data/reference/), so
the surrogate matches MACE near each bond minimum. It is not MACE: for real MACE-MP-0 use
python/atomic_mcp_server.py with mace-torch installed.
"""

from __future__ import annotations

import math
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from .reference_data import load_reference_data


def _mace_envelope(r: float, r_cut: float, r_on: Optional[float] = None) -> Tuple[float, float]:
    ro = max(0.5, r_cut - 0.36) if r_on is None else r_on
    if r >= r_cut:
        return 0.0, 0.0
    if r <= ro:
        return 1.0, 0.0
    width = max(0.12, r_cut - ro)
    u = (r - ro) / width
    u2 = u * u
    u3 = u2 * u
    u4 = u3 * u
    u5 = u4 * u
    f = 1.0 - 10.0 * u3 + 15.0 * u4 - 6.0 * u5
    dfdu = -30.0 * u2 + 60.0 * u3 - 30.0 * u4
    return f, dfdu / width


SURROGATE_MODEL_NAME = "Morse surrogate fitted to MACE-MP-0 (z-relaxed, xy STEM-fixed)"


def _pair_mace_params(s1: int, s2: int) -> Tuple[float, float, float, float, float]:
    """(r0, De, a, r_on, r_cut). C–C and Si–C from the MACE-MP-0 reference Morse fit."""
    law = load_reference_data()["mace"]
    if s1 == 0 and s2 == 0:
        cc = law["CC"]
        return cc["r0"], cc["De"], cc["a"], 1.66, 2.02
    if s1 == 1 and s2 == 1:
        return 2.35, 3.12, 1.48, 2.65, 3.05
    sic = law["SiC"]
    return sic["r0"], sic["De"], sic["a"], 2.08, 2.56


def _angular_shell_params(s1: int, s2: int) -> Tuple[float, float]:
    if s1 == 0 and s2 == 0:
        return 1.60, 1.88
    if s1 == 1 and s2 == 1:
        return 2.50, 2.84
    return 1.94, 2.22


def evaluate_mace_cluster_energy_and_forces(
    atoms: List[Dict[str, Any]],
    z_override: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Evaluate MACE-style higher-order equivariant cluster energy and analytical z-forces."""
    n = len(atoms)
    zs = list(z_override) if z_override is not None else [float(a["zA"]) for a in atoms]
    fz = [0.0] * n
    energy_ev = 0.0
    nbrs: List[List[Tuple[int, float, float, float, float]]] = [[] for _ in range(n)]

    for i in range(n):
        ai = atoms[i]
        for j in range(i + 1, n):
            aj = atoms[j]
            dx = aj["xA"] - ai["xA"]
            dy = aj["yA"] - ai["yA"]
            r2d = math.hypot(dx, dy)
            if r2d > 3.1:
                continue
            dz = zs[j] - zs[i]
            r = math.hypot(r2d, dz)
            r0, De, a, r_on, r_cut = _pair_mace_params(ai["species"], aj["species"])
            if r >= r_cut or r < 0.35:
                continue
            env_f, env_df = _mace_envelope(r, r_cut, r_on)
            exp_term = math.exp(-a * (r - r0))
            one_minus = 1.0 - exp_term
            u_morse = De * (one_minus * one_minus - 1.0)
            du_morse = 2.0 * De * a * one_minus * exp_term
            energy_ev += u_morse * env_f
            dE_dr = du_morse * env_f + u_morse * env_df
            fz_pair = (dE_dr / r) * dz
            fz[i] += fz_pair
            fz[j] -= fz_pair
            nbrs[i].append((j, dx, dy, dz, r))
            nbrs[j].append((i, -dx, -dy, -dz, r))

    for i in range(n):
        ai = atoms[i]
        nlist = nbrs[i]
        eff_coord = 0.0
        for nb_j, _, _, _, nb_r in nlist:
            ang_on, ang_cut = _angular_shell_params(ai["species"], atoms[nb_j]["species"])
            if nb_r < ang_cut:
                eff_coord += _mace_envelope(nb_r, ang_cut, ang_on)[0]
        t4 = max(0.0, min(1.0, (eff_coord - 3.15) / 0.5))
        w4 = t4 * t4 * (3.0 - 2.0 * t4)
        cos_target = -0.3333 * (1.0 - w4) if ai["species"] == 1 else -0.5
        k_ang = (2.65 * (1.0 - w4) + 1.85 * w4) if ai["species"] == 1 else 3.2

        for a_idx in range(len(nlist)):
            j1, dx1, dy1, dz1, r1 = nlist[a_idx]
            on1, cut1 = _angular_shell_params(ai["species"], atoms[j1]["species"])
            if r1 >= cut1:
                continue
            f1, df1 = _mace_envelope(r1, cut1, on1)
            for b_idx in range(a_idx + 1, len(nlist)):
                j2, dx2, dy2, dz2, r2 = nlist[b_idx]
                on2, cut2 = _angular_shell_params(ai["species"], atoms[j2]["species"])
                if r2 >= cut2:
                    continue
                f2, df2 = _mace_envelope(r2, cut2, on2)
                inv_r12 = 1.0 / (r1 * r2)
                cos_th = max(-0.999, min(0.999, (dx1 * dx2 + dy1 * dy2 + dz1 * dz2) * inv_r12))
                if ai["species"] == 1 and w4 > 0.5 and cos_th < -0.78:
                    continue
                diff = cos_th - cos_target
                w12 = f1 * f2
                energy_ev += 0.5 * k_ang * diff * diff * w12
                dEdCos = k_ang * diff * w12
                dCosDz1 = dz2 * inv_r12 - (cos_th * dz1) / (r1 * r1)
                dCosDz2 = dz1 * inv_r12 - (cos_th * dz2) / (r2 * r2)
                dEnv1 = 0.5 * k_ang * diff * diff * f2 * (df1 / r1) * dz1
                dEnv2 = 0.5 * k_ang * diff * diff * f1 * (df2 / r2) * dz2
                dEdz_j = dEdCos * dCosDz1 + dEnv1
                dEdz_k = dEdCos * dCosDz2 + dEnv2
                fz[j1] -= dEdz_j
                fz[j2] -= dEdz_k
                fz[i] += dEdz_j + dEdz_k

        if ai["role"] == "bulk_buffer":
            k_plane = 4.5
            energy_ev += 0.5 * k_plane * zs[i] * zs[i]
            fz[i] -= k_plane * zs[i]

    pair_force_on_anchor: Dict[int, float] = {}
    anchor = next((a for a in atoms if a["role"] == "anchor_si"), None)
    if anchor is not None:
        z_a = zs[anchor["localIdx"]]
        for other in atoms:
            if other["localIdx"] == anchor["localIdx"]:
                continue
            r2d = math.hypot(other["xA"] - anchor["xA"], other["yA"] - anchor["yA"])
            if r2d > 3.1:
                continue
            r = math.hypot(r2d, zs[other["localIdx"]] - z_a)
            r0, De, a, r_on, r_cut = _pair_mace_params(anchor["species"], other["species"])
            if r >= r_cut:
                pair_force_on_anchor[other["localIdx"]] = 0.0
                continue
            f_e, df_e = _mace_envelope(r, r_cut, r_on)
            exp_t = math.exp(-a * (r - r0))
            u = De * ((1.0 - exp_t) ** 2 - 1.0)
            du = 2.0 * De * a * (1.0 - exp_t) * exp_t
            pair_force_on_anchor[other["localIdx"]] = -(du * f_e + u * df_e)

    return {"energyEv": energy_ev, "fz": fz, "pairForceOnAnchor": pair_force_on_anchor}


def inspect_frame_si_outliers(
    atoms: List[Dict[str, Any]],
    angstrom_per_px: float,
    frame_idx: int,
    search_cut_a: float = 2.68,
) -> List[Dict[str, Any]]:
    """Scan ALL Si sites in a frame and classify into 6 physical molecular classes."""
    n = len(atoms)
    xs = [a["col"] * angstrom_per_px for a in atoms]
    ys = [a["row"] * angstrom_per_px for a in atoms]
    fov_a = 512.0 * angstrom_per_px
    half_box_a = 4.2

    outliers: List[Dict[str, Any]] = []
    for i in range(n):
        if atoms[i]["species"] != 1:
            continue
        nbrs: List[Tuple[int, float, int]] = []
        env_atoms_4a = 0
        for j in range(n):
            if i == j:
                continue
            d = math.hypot(xs[j] - xs[i], ys[j] - ys[i])
            if d <= 4.0:
                env_atoms_4a += 1
            if d <= search_cut_a:
                nbrs.append((j, d, int(atoms[j]["species"])))
        nbrs.sort(key=lambda t: t[1])
        cov_shell = [nb for nb in nbrs if nb[1] <= 2.25]
        first_shell = cov_shell if len(cov_shell) >= 2 else nbrs[: min(3, len(nbrs))]
        r_min_a = first_shell[0][1] if first_shell else search_cut_a
        r_max_a = first_shell[-1][1] if first_shell else search_cut_a
        asym_ratio = (r_max_a / max(0.5, r_min_a)) if len(first_shell) >= 2 else 1.0
        si_si_nbrs = sum(1 for _, _, sp in nbrs if sp == 1)
        c_coord_22 = sum(1 for _, d, sp in nbrs if sp == 0 and d <= 2.22)
        pore_adjacent = env_atoms_4a <= 9

        if not nbrs:
            env_class = "under_coord_adatom"
            env_label = "Under-Coord / Adatom"
            reason = "Isolated Si adatom (0 neighbors <= 2.68 A)"
            is_oddity = True
        elif pore_adjacent and asym_ratio >= 1.28:
            env_class = "pore_edge_asym"
            env_label = "Pore-Edge Asymmetric"
            reason = "Pore-edge asymmetric Si (mixed covalent + hole gap)"
            is_oddity = True
        elif si_si_nbrs > 0:
            env_class = "si_si_cluster"
            env_label = "Si–Si Dimer / Cluster"
            reason = f"Si–Si dimer / cluster ({si_si_nbrs} Si nbrs)"
            is_oddity = True
        elif c_coord_22 <= 2:
            env_class = "under_coord_adatom"
            env_label = "Under-Coord / Adatom"
            reason = f"Under-coordinated / pore-rim Si ({c_coord_22} covalent C nbrs <= 2.22 A)"
            is_oddity = True
        elif c_coord_22 >= 5 or (len(nbrs) >= 6 and asym_ratio >= 1.24):
            env_class = "over_coord_amorphous"
            env_label = "Over-Coord / Amorphous"
            reason = f"Over-coordinated / amorphous bridge ({len(nbrs)} nbrs <= 2.68 A, {asym_ratio:.2f}x asym)"
            is_oddity = True
        elif c_coord_22 == 4:
            env_class = "planar_sic4"
            env_label = "Planar / Strained Si@C4"
            reason = f"Asymmetric divacancy Si@C4 ({asym_ratio:.2f}x bond ratio)" if asym_ratio >= 1.32 else "Planar D2h divacancy Si@C4"
            is_oddity = asym_ratio >= 1.32 or pore_adjacent
        else:
            env_class = "pyramidal_sic3"
            env_label = "Pyramidal Si@C3"
            reason = (
                "Nanopore-adjacent 3-fold Si@C3"
                if pore_adjacent
                else f"Strained 3D Si@C3 ({asym_ratio:.2f}x asym)" if asym_ratio >= 1.32 else "3-fold pyramidal Si@C3"
            )
            is_oddity = pore_adjacent or asym_ratio >= 1.32

        outliers.append({
            "key": f"{frame_idx}:{i}",
            "frameIdx": frame_idx,
            "anchorSiIdx": i,
            "colPx": atoms[i]["col"],
            "rowPx": atoms[i]["row"],
            "xA": xs[i],
            "yA": ys[i],
            "coordWithinCut": len(nbrs),
            "cCoord22": c_coord_22,
            "siSiNeighbors": si_si_nbrs,
            "rMinA": r_min_a,
            "rMaxA": r_max_a,
            "asymmetryRatio": asym_ratio,
            "poreAdjacent": pore_adjacent,
            "envAtoms4A": env_atoms_4a,
            "neighborDistancesA": [d for _, d, _ in first_shell],
            "envClass": env_class,
            "envLabel": env_label,
            "isOddity": is_oddity,
            "outlierReason": reason,
            "recommendedBox": {
                "xMinA": max(0.0, round(xs[i] - half_box_a, 2)),
                "yMinA": max(0.0, round(ys[i] - half_box_a, 2)),
                "xMaxA": min(fov_a, round(xs[i] + half_box_a, 2)),
                "yMaxA": min(fov_a, round(ys[i] + half_box_a, 2)),
            },
        })

    outliers.sort(
        key=lambda o: -((2.0 if o["isOddity"] else 0.0) + (1.5 if o["poreAdjacent"] else 0.0) + o["asymmetryRatio"] + o["siSiNeighbors"] * 0.4)
    )
    return outliers


def catalog_unique_si_environments_all_frames(
    raw_frames: List[List[Dict[str, Any]]],
    angstrom_per_px: float,
) -> Dict[str, Any]:
    """Catalog ALL Si sites across all frames (no 3-object cap)."""
    class_counts = {
        "pore_edge_asym": 0,
        "si_si_cluster": 0,
        "under_coord_adatom": 0,
        "over_coord_amorphous": 0,
        "pyramidal_sic3": 0,
        "planar_sic4": 0,
        "user_roi_box": 0,
    }
    all_sites: List[Dict[str, Any]] = []
    oddity_sites: List[Dict[str, Any]] = []
    per_frame_counts: List[Dict[str, int]] = []

    for f_idx, frame in enumerate(raw_frames):
        sites = inspect_frame_si_outliers(frame, angstrom_per_px, f_idx)
        odd_c = 0
        for s in sites:
            all_sites.append(s)
            class_counts[s["envClass"]] += 1
            if s["isOddity"]:
                oddity_sites.append(s)
                odd_c += 1
        per_frame_counts.append({"frameIdx": f_idx, "totalSi": len(sites), "oddityCount": odd_c})

    return {
        "totalSiSites": len(all_sites),
        "totalOddities": len(oddity_sites),
        "classCounts": class_counts,
        "allSites": all_sites,
        "odditySites": oddity_sites,
        "perFrameCounts": per_frame_counts,
    }


def create_bounding_box_from_angstrom(
    atoms: List[Dict[str, Any]],
    angstrom_per_px: float,
    frame_idx: int,
    x_min_a: float,
    y_min_a: float,
    x_max_a: float,
    y_max_a: float,
    source: str,
    label: str,
    category: str,
    rationale: Optional[str] = None,
    box_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a synchronized ROI bounding box over an Angstrom region in a frame."""
    x0, x1 = min(x_min_a, x_max_a), max(x_min_a, x_max_a)
    y0, y1 = min(y_min_a, y_max_a), max(y_min_a, y_max_a)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    c_count, si_count = 0, 0
    si_indices: List[int] = []
    best_dist = float("inf")
    anchor_si_idx: Optional[int] = None

    for i, a in enumerate(atoms):
        x, y = a["col"] * angstrom_per_px, a["row"] * angstrom_per_px
        if x0 <= x <= x1 and y0 <= y <= y1:
            if a["species"] == 1:
                si_count += 1
                si_indices.append(i)
                d = math.hypot(x - cx, y - cy)
                if d < best_dist:
                    best_dist = d
                    anchor_si_idx = i
            else:
                c_count += 1

    return {
        "id": box_id or f"bbox_{source}_f{frame_idx}_{int(time.time() * 1000) % 1000000}",
        "frameIdx": frame_idx,
        "source": source,
        "label": label,
        "category": category,
        "xMinA": round(x0, 2),
        "yMinA": round(y0, 2),
        "xMaxA": round(x1, 2),
        "yMaxA": round(y1, 2),
        "anchorSiIdx": anchor_si_idx,
        "cCount": c_count,
        "siCount": si_count,
        "siIndices": si_indices,
        "rationale": rationale,
        "createdAtIso": datetime.now(timezone.utc).isoformat(),
    }


def extract_defect_supercell(
    atoms: List[Dict[str, Any]],
    angstrom_per_px: float,
    frame_idx: int,
    anchor_si_idx: int,
    radius_a: float = 8.5,
    preserve_pores: bool = True,
    z_seed_a: float = 0.55,
) -> Dict[str, Any]:
    """Slice local defect patch preserving strained graphene bulk buffer + nanopore holes."""
    anchor = atoms[anchor_si_idx] if 0 <= anchor_si_idx < len(atoms) else atoms[0]
    ax, ay = anchor["col"] * angstrom_per_px, anchor["row"] * angstrom_per_px

    selected: List[Tuple[int, float, float, float, int]] = []
    for i, a in enumerate(atoms):
        dx = a["col"] * angstrom_per_px - ax
        dy = a["row"] * angstrom_per_px - ay
        r = math.hypot(dx, dy)
        if r <= radius_a:
            selected.append((i, dx, dy, r, int(a["species"])))

    pore_voids: List[Dict[str, float]] = []
    if preserve_pores:
        step = radius_a * 0.18
        gx = -radius_a * 0.72
        while gx <= radius_a * 0.72 + 1e-9:
            gy = -radius_a * 0.72
            while gy <= radius_a * 0.72 + 1e-9:
                if math.hypot(gx, gy) <= radius_a * 0.8:
                    min_d = min((math.hypot(s[1] - gx, s[2] - gy) for s in selected), default=float("inf"))
                    if 2.35 < min_d < radius_a:
                        pore_voids.append({"xA": gx, "yA": gy, "clearanceRadiusA": min_d})
                gy += step
            gx += step

    anchor_local_idx = 0
    c_count, si_count, bulk_count, pore_rim_count = 0, 0, 0, 0
    patch_atoms: List[Dict[str, Any]] = []
    for idx, (g_idx, dx, dy, r, sp) in enumerate(selected):
        role = "defect_core"
        if g_idx == anchor_si_idx:
            role = "anchor_si"
            anchor_local_idx = idx
        elif r > radius_a * 0.62:
            role = "bulk_buffer"
            bulk_count += 1
        elif preserve_pores and any(math.hypot(dx - v["xA"], dy - v["yA"]) < v["clearanceRadiusA"] + 1.15 for v in pore_voids):
            role = "pore_rim"
            pore_rim_count += 1
        if sp == 0:
            c_count += 1
        else:
            si_count += 1
        patch_atoms.append({
            "localIdx": idx,
            "globalIdx": g_idx,
            "species": sp,
            "xA": dx,
            "yA": dy,
            "zA": z_seed_a if g_idx == anchor_si_idx else (z_seed_a * 0.45 if sp == 1 else 0.0),
            "role": role,
        })

    return {
        "patchId": f"patch_f{frame_idx}_si{anchor_si_idx}_r{radius_a:.1f}",
        "frameIdx": frame_idx,
        "anchorSiIdx": anchor_si_idx,
        "anchorLocalIdx": anchor_local_idx,
        "radiusA": radius_a,
        "preservePores": preserve_pores,
        "angstromPerPx": angstrom_per_px,
        "atoms": patch_atoms,
        "poreVoids": pore_voids,
        "cCount": c_count,
        "siCount": si_count,
        "bulkBufferCount": bulk_count,
        "poreRimCount": pore_rim_count,
    }


def relax_patch_z_only_mlip(
    input_patch: Dict[str, Any],
    fmax_ev_a: float = 0.015,
    max_steps: int = 75,
) -> Dict[str, Any]:
    """Damped FIRE z-only relaxation with (x, y) strictly locked to STEM atomic columns."""
    atoms = [dict(a) for a in input_patch["atoms"]]
    m = len(atoms)
    zs = [float(a["zA"]) for a in atoms]
    vz = [0.0] * m
    anchor_local = int(input_patch["anchorLocalIdx"])
    trace: List[Dict[str, float]] = []

    eval_res = evaluate_mace_cluster_energy_and_forces(atoms, zs)
    initial_e = eval_res["energyEv"]
    dt, alpha, n_pos = 0.08, 0.14, 0

    for step in range(max_steps + 1):
        eval_res = evaluate_mace_cluster_energy_and_forces(atoms, zs)
        fz = eval_res["fz"]
        max_fz = max((abs(v) for v in fz), default=0.0)
        bulk_zs = [zs[i] for i in range(m) if atoms[i]["role"] == "bulk_buffer"]
        z_plane = sum(bulk_zs) / len(bulk_zs) if bulk_zs else 0.0
        trace.append({"step": step, "energyEv": eval_res["energyEv"], "maxFzEvA": max_fz, "siDzA": zs[anchor_local] - z_plane})
        if max_fz < fmax_ev_a and step >= 6:
            break
        power = sum(vz[i] * fz[i] for i in range(m))
        v_norm2 = sum(v * v for v in vz)
        f_norm2 = sum(f * f for f in fz)
        if power > 0:
            scale = math.sqrt(v_norm2 / max(1e-12, f_norm2))
            vz = [(1.0 - alpha) * vz[i] + alpha * fz[i] * scale for i in range(m)]
            n_pos += 1
            if n_pos > 4:
                dt = min(0.14, dt * 1.08)
                alpha *= 0.99
        else:
            vz = [0.0] * m
            dt = max(0.03, dt * 0.65)
            alpha = 0.14
            n_pos = 0
        for i in range(m):
            inv_mass = (1.0 / 28.085) if atoms[i]["species"] == 1 else (1.0 / 12.011)
            vz[i] += fz[i] * inv_mass * 14.0 * dt
            dz_step = max(-0.08, min(0.08, vz[i] * dt))
            zs[i] = max(-1.6, min(1.6, zs[i] + dz_step))

    for i in range(m):
        atoms[i]["zA"] = zs[i]
    final_eval = evaluate_mace_cluster_energy_and_forces(atoms, zs)
    max_fz_final = max((abs(v) for v in final_eval["fz"]), default=0.0)
    bulk_zs = [a["zA"] for a in atoms if a["role"] == "bulk_buffer"]
    z_plane = sum(bulk_zs) / len(bulk_zs) if bulk_zs else 0.0
    anchor_atom = atoms[anchor_local]
    anchor_dz = anchor_atom["zA"] - z_plane

    anchor_bonds: List[Dict[str, Any]] = []
    for j in range(m):
        if j == anchor_local:
            continue
        other = atoms[j]
        r2d = math.hypot(other["xA"] - anchor_atom["xA"], other["yA"] - anchor_atom["yA"])
        if r2d > 2.95:
            continue
        dz = other["zA"] - anchor_atom["zA"]
        r3d = math.hypot(r2d, dz)
        r_ref = 2.35 if other["species"] == 1 else load_reference_data()["mace"]["SiC"]["r0"]
        bo = math.exp(-(r3d - r_ref) / 0.34)
        verdict = "bonded_covalent_3d" if bo >= 0.48 else "strained_pore_bridge" if bo >= 0.24 else "broken_pore_gap"
        anchor_bonds.append({
            "neighborLocalIdx": j,
            "species": "Si" if other["species"] == 1 else "C",
            "role": other["role"],
            "r2dA": r2d,
            "r3dA": r3d,
            "deltaZA": dz,
            "radialForceEvA": final_eval["pairForceOnAnchor"].get(j, 0.0),
            "bondOrder": bo,
            "verdict": verdict,
        })
    anchor_bonds.sort(key=lambda b: b["r3dA"])
    cov_max = max([1.85] + [b["r3dA"] for b in anchor_bonds if b["species"] == "C" and b["verdict"] != "broken_pore_gap"])
    brk_min = min([2.55] + [b["r3dA"] for b in anchor_bonds if b["species"] == "C" and b["verdict"] == "broken_pore_gap"])
    rec_cut = round(max(2.06, min(2.38, 0.5 * (cov_max + brk_min) + 0.08)), 3)

    cov_c = sum(1 for b in anchor_bonds if b["verdict"] == "bonded_covalent_3d")
    bridge_c = sum(1 for b in anchor_bonds if b["verdict"] == "strained_pore_bridge")
    broken_c = sum(1 for b in anchor_bonds if b["verdict"] == "broken_pore_gap")
    return {
        "patch": {**input_patch, "atoms": atoms},
        "modelName": SURROGATE_MODEL_NAME,
        "stepsTaken": len(trace) - 1,
        "initialEnergyEv": initial_e,
        "finalEnergyEv": final_eval["energyEv"],
        "energyGainEv": final_eval["energyEv"] - initial_e,
        "maxFzEvA": max_fz_final,
        "anchorSiDzA": anchor_dz,
        "trace": trace,
        "anchorBonds": anchor_bonds,
        "recommendedSicCutA": rec_cut,
        "classificationSummary": f"Surrogate z-relaxation (MACE-fitted Morse, xy STEM-locked): Si dz = {anchor_dz:+.2f} A · {cov_c} covalent 3D bonds, {bridge_c} strained bridges, {broken_c} pore-gap non-bonded",
    }


def run_defect_zoom_md(
    relaxed: Dict[str, Any],
    temp_k: float = 1200.0,
    steps: int = 150,
    dt_fs: float = 0.55,
) -> Dict[str, Any]:
    """Run zoomed NVT BAOAB Langevin MD inside z-relaxed defect supercell."""
    patch = relaxed["patch"]
    atoms = [dict(a) for a in patch["atoms"]]
    m = len(atoms)
    anchor_idx = patch["anchorLocalIdx"]
    tracked_meta = relaxed["anchorBonds"][:4]
    tracked_idxs = [b["neighborLocalIdx"] for b in tracked_meta]

    xs = [float(a["xA"]) for a in atoms]
    ys = [float(a["yA"]) for a in atoms]
    zs = [float(a["zA"]) for a in atoms]
    vx, vy, vz = [0.0] * m, [0.0] * m, [0.0] * m

    rng_state = (1337 + patch["frameIdx"] * 31 + patch["anchorSiIdx"] * 7) & 0xFFFFFFFF

    def _rand_u() -> float:
        nonlocal rng_state
        rng_state = (rng_state * 1664525 + 1013904223) & 0xFFFFFFFF
        return (rng_state + 0.5) / 4294967296.0

    def _rand_n() -> float:
        u1 = max(1e-7, _rand_u())
        u2 = _rand_u()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

    kB, conv = 8.617333262e-5, 0.009648533
    for i in range(m):
        if atoms[i]["role"] == "bulk_buffer":
            continue
        mass = 28.085 if atoms[i]["species"] == 1 else 12.011
        sig = math.sqrt((kB * temp_k * conv) / mass)
        vx[i], vy[i], vz[i] = _rand_n() * sig * 0.4, _rand_n() * sig * 0.4, _rand_n() * sig * 0.6

    def _forces() -> Tuple[List[float], List[float], List[float]]:
        fx, fy, fz = [0.0] * m, [0.0] * m, [0.0] * m
        for i in range(m):
            for j in range(i + 1, m):
                dx, dy, dz = xs[j] - xs[i], ys[j] - ys[i], zs[j] - zs[i]
                r = math.sqrt(dx * dx + dy * dy + dz * dz)
                r0, De, a, r_on, r_cut = _pair_mace_params(atoms[i]["species"], atoms[j]["species"])
                if r >= r_cut or r < 0.4:
                    continue
                f_e, df_e = _mace_envelope(r, r_cut, r_on)
                exp_t = math.exp(-a * (r - r0))
                u = De * ((1.0 - exp_t) ** 2 - 1.0)
                du = 2.0 * De * a * (1.0 - exp_t) * exp_t
                fs = (du * f_e + u * df_e) / r
                fx[i] += fs * dx
                fy[i] += fs * dy
                fz[i] += fs * dz
                fx[j] -= fs * dx
                fy[j] -= fs * dy
                fz[j] -= fs * dz
            if atoms[i]["role"] != "bulk_buffer":
                fx[i] -= 1.2 * (xs[i] - atoms[i]["xA"])
                fy[i] -= 1.2 * (ys[i] - atoms[i]["yA"])
                if atoms[i]["species"] == 1:
                    fz[i] -= 2.4 * (zs[i] - relaxed["anchorSiDzA"])
                else:
                    fz[i] -= 2.8 * (zs[i] - atoms[i]["zA"])
        return fx, fy, fz

    gamma = 0.045
    c1 = math.exp(-gamma * dt_fs)
    c2 = math.sqrt(max(0.0, 1.0 - c1 * c1))
    fx, fy, fz = _forces()
    mobile_n = sum(1 for a in atoms if a["role"] != "bulk_buffer")
    trace: List[Dict[str, Any]] = []

    for step in range(steps + 1):
        if step % 3 == 0:
            e_kin = sum(
                0.5 * ((28.085 if atoms[i]["species"] == 1 else 12.011) / conv) * (vx[i] ** 2 + vy[i] ** 2 + vz[i] ** 2)
                for i in range(m) if atoms[i]["role"] != "bulk_buffer"
            )
            trace.append({
                "step": step,
                "timeFs": step * dt_fs,
                "siZA": zs[anchor_idx],
                "tempK": (2.0 * e_kin) / (3.0 * mobile_n * kB) if mobile_n > 0 else temp_k,
                "bondLengthsA": [
                    math.sqrt((xs[j] - xs[anchor_idx]) ** 2 + (ys[j] - ys[anchor_idx]) ** 2 + (zs[j] - zs[anchor_idx]) ** 2)
                    for j in tracked_idxs
                ],
            })
        for i in range(m):
            if atoms[i]["role"] == "bulk_buffer":
                continue
            mass = 28.085 if atoms[i]["species"] == 1 else 12.011
            inv_m = conv / mass
            vx[i] += 0.5 * dt_fs * fx[i] * inv_m
            vy[i] += 0.5 * dt_fs * fy[i] * inv_m
            vz[i] += 0.5 * dt_fs * fz[i] * inv_m
            xs[i] += 0.5 * dt_fs * vx[i]
            ys[i] += 0.5 * dt_fs * vy[i]
            zs[i] += 0.5 * dt_fs * vz[i]
            sig = math.sqrt((kB * temp_k * conv) / mass)
            vx[i] = c1 * vx[i] + c2 * sig * _rand_n()
            vy[i] = c1 * vy[i] + c2 * sig * _rand_n()
            vz[i] = c1 * vz[i] + c2 * sig * _rand_n()
            xs[i] += 0.5 * dt_fs * vx[i]
            ys[i] += 0.5 * dt_fs * vy[i]
            zs[i] += 0.5 * dt_fs * vz[i]
        fx, fy, fz = _forces()
        for i in range(m):
            if atoms[i]["role"] == "bulk_buffer":
                continue
            inv_m = conv / (28.085 if atoms[i]["species"] == 1 else 12.011)
            vx[i] += 0.5 * dt_fs * fx[i] * inv_m
            vy[i] += 0.5 * dt_fs * fy[i] * inv_m
            vz[i] += 0.5 * dt_fs * fz[i] * inv_m

    tracked_bonds = []
    for b_idx, b in enumerate(tracked_meta):
        vals = [t["bondLengthsA"][b_idx] if b_idx < len(t["bondLengthsA"]) else b["r3dA"] for t in trace]
        mean = sum(vals) / max(1, len(vals))
        var = sum((v - mean) ** 2 for v in vals) / max(1, len(vals))
        tracked_bonds.append({
            "neighborLocalIdx": b["neighborLocalIdx"],
            "species": b["species"],
            "verdict": b["verdict"],
            "meanRA": mean,
            "stdRA": math.sqrt(var),
            "maxRA": max(vals) if vals else b["r3dA"],
        })

    cov_track = [b for b in tracked_bonds if b["species"] == "C" and b["verdict"] != "broken_pore_gap"]
    derived_cut = (
        round(max(2.08, min(2.38, max(b["meanRA"] + 3.0 * b["stdRA"] for b in cov_track))), 3)
        if cov_track
        else relaxed["recommendedSicCutA"]
    )
    si_zs = [t["siZA"] for t in trace]
    mean_dz = sum(si_zs) / max(1, len(si_zs))
    std_dz = math.sqrt(sum((v - mean_dz) ** 2 for v in si_zs) / max(1, len(si_zs)))
    return {
        "tempK": temp_k,
        "steps": steps,
        "trackedBonds": tracked_bonds,
        "trace": trace,
        "meanSiDzA": mean_dz,
        "stdSiDzA": std_dz,
        "derivedSicCutA": derived_cut,
    }
