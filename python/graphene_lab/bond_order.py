"""
Modern 2D Graphene & Defect-Aware Si-C / Si-Si Bond-Order Potentials:

1. Lindsay & Broido Optimized Graphene Tersoff (PRB 81, 205441, 2010)
   Parameterized specifically for sp2 planar graphene (B = 430.0 eV, h = -0.93000).
2. Erhart & Albe Analytical Bond-Order Potential (PRB 71, 035211, 2005)
   Calibrated to Si-C-Si point defects, dimers, and low-coordinated defect structures.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class TersoffSingleParams:
    A: float
    B: float
    lambda1: float
    lambda2: float
    lambda3: float
    beta: float
    n: float
    c: float
    d: float
    h: float
    R: float
    D: float


TERSOFF_C_LINDSAY_2010 = TersoffSingleParams(
    A=1393.6,
    B=430.0,
    lambda1=3.4879,
    lambda2=2.2119,
    lambda3=0.0,
    beta=1.5724e-7,
    n=0.72751,
    c=38049.0,
    d=4.3484,
    h=-0.93,
    R=1.95,
    D=0.15,
)

ABOP_SI_2005 = TersoffSingleParams(
    A=2145.7,
    B=219.52,
    lambda1=2.8398,
    lambda2=1.5381,
    lambda3=0.0,
    beta=0.114354,
    n=0.78734,
    c=2.00494,
    d=0.81472,
    h=-0.259,
    R=2.82,
    D=0.14,
)

ABOP_C_2005 = TersoffSingleParams(
    A=2019.85,
    B=280.1,
    lambda1=3.4653,
    lambda2=1.9547,
    lambda3=0.0,
    beta=1.5724e-7,
    n=0.72751,
    c=38049.0,
    d=4.3484,
    h=-0.57,
    R=2.0,
    D=0.15,
)

ABOP_PAIR_CONSTANTS: Dict[str, Dict[str, float]] = {
    "CC": {"De": 6.0, "r0": 1.428, "S": 1.22, "beta": 2.1, "R": 2.0, "D": 0.15},
    "SIC": {"De": 4.36, "r0": 1.79, "S": 1.8478, "beta": 1.6991, "R": 2.4, "D": 0.2},
    "SISI": {"De": 3.24, "r0": 2.35, "S": 1.57, "beta": 1.476, "R": 2.82, "D": 0.14},
}


def get_bond_order_pair_params(s1: int, s2: int) -> Dict[str, float]:
    if s1 == 0 and s2 == 0:
        return {
            "A": TERSOFF_C_LINDSAY_2010.A,
            "B": TERSOFF_C_LINDSAY_2010.B,
            "lambda1": TERSOFF_C_LINDSAY_2010.lambda1,
            "lambda2": TERSOFF_C_LINDSAY_2010.lambda2,
            "R": TERSOFF_C_LINDSAY_2010.R,
            "D": TERSOFF_C_LINDSAY_2010.D,
            "chi": 1.0,
        }
    if s1 == 1 and s2 == 1:
        return {
            "A": ABOP_SI_2005.A,
            "B": ABOP_SI_2005.B,
            "lambda1": ABOP_SI_2005.lambda1,
            "lambda2": ABOP_SI_2005.lambda2,
            "R": ABOP_SI_2005.R,
            "D": ABOP_SI_2005.D,
            "chi": 1.0,
        }
    return {
        "A": math.sqrt(TERSOFF_C_LINDSAY_2010.A * ABOP_SI_2005.A),
        "B": math.sqrt(TERSOFF_C_LINDSAY_2010.B * ABOP_SI_2005.B),
        "lambda1": 0.5 * (TERSOFF_C_LINDSAY_2010.lambda1 + ABOP_SI_2005.lambda1),
        "lambda2": 0.5 * (TERSOFF_C_LINDSAY_2010.lambda2 + ABOP_SI_2005.lambda2),
        "R": 2.34,
        "D": 0.16,
        "chi": 0.96,
    }


def tersoff_cutoff(r: float, R: float, D: float) -> Tuple[float, float]:
    """Smooth C1 cosine switching function f_c(r) and derivative df_c/dr."""
    if r <= R - D:
        return 1.0, 0.0
    if r >= R + D:
        return 0.0, 0.0
    arg = (math.pi * (r - R)) / (2.0 * D)
    return 0.5 - 0.5 * math.sin(arg), (-math.pi / (4.0 * D)) * math.cos(arg)


def angular_penalty_g(cos_theta: float, p: TersoffSingleParams) -> Tuple[float, float]:
    c2 = p.c * p.c
    d2 = p.d * p.d
    diff = p.h - cos_theta
    denom = d2 + diff * diff
    g = 1.0 + c2 / d2 - c2 / denom
    dg = (-2.0 * c2 * diff) / (denom * denom)
    return g, dg


def eval_abop_pair(r: float, params: Dict[str, float]) -> Tuple[float, float]:
    De = params["De"]
    r0 = params["r0"]
    S = params["S"]
    beta = params["beta"]
    R = params["R"]
    D = params["D"]
    fc, dfc = tersoff_cutoff(r, R, D)
    k1 = beta * math.sqrt(2.0 * S)
    k2 = beta * math.sqrt(2.0 / S)
    fR = (De / (S - 1.0)) * math.exp(-k1 * (r - r0))
    dfR = -k1 * fR
    fA = (-S * De / (S - 1.0)) * math.exp(-k2 * (r - r0))
    dfA = -k2 * fA
    u = fc * (fR + fA)
    f = -(dfc * (fR + fA) + fc * (dfR + dfA))
    return u, f


def compute_lindsay_broido_forces(
    atoms: List[Dict[str, Any]],
    fx: List[float],
    fy: List[float],
    per_atom_energy: Optional[List[float]] = None,
) -> float:
    """Evaluate Lindsay & Broido (2010) + Erhart & Albe (2005) 2D/3D forces on MD atoms."""
    n = len(atoms)
    total_energy = 0.0
    max_cut2 = 3.05 * 3.05
    neighbors: List[List[int]] = [[] for _ in range(n)]

    for i in range(n):
        xi, yi, zi = atoms[i]["x"], atoms[i]["y"], atoms[i].get("z", 0.0)
        for j in range(i + 1, n):
            dx = atoms[j]["x"] - xi
            dy = atoms[j]["y"] - yi
            dz = atoms[j].get("z", 0.0) - zi
            r2 = dx * dx + dy * dy + dz * dz
            if 0.25 < r2 < max_cut2:
                neighbors[i].append(j)
                neighbors[j].append(i)

    for i in range(n):
        ai = atoms[i]
        p_i = TERSOFF_C_LINDSAY_2010 if ai["species"] == 0 else ABOP_SI_2005
        nbs = neighbors[i]
        for j in nbs:
            aj = atoms[j]
            pair_ij = get_bond_order_pair_params(ai["species"], aj["species"])
            dxij = aj["x"] - ai["x"]
            dyij = aj["y"] - ai["y"]
            dzij = aj.get("z", 0.0) - ai.get("z", 0.0)
            rij = math.sqrt(dxij * dxij + dyij * dyij + dzij * dzij)
            if rij >= pair_ij["R"] + pair_ij["D"] or rij < 1e-8:
                continue
            fc_ij, dfc_ij = tersoff_cutoff(rij, pair_ij["R"], pair_ij["D"])
            uij_x, uij_y = dxij / rij, dyij / rij

            fR = pair_ij["A"] * math.exp(-pair_ij["lambda1"] * rij)
            dfR = -pair_ij["lambda1"] * fR
            fA = -pair_ij["B"] * math.exp(-pair_ij["lambda2"] * rij)
            dfA = -pair_ij["lambda2"] * fA

            zeta = 0.0
            triplets: List[Tuple[int, float, float, float, float, float, float, float, float]] = []
            for k in nbs:
                if k == j:
                    continue
                ak = atoms[k]
                pair_ik = get_bond_order_pair_params(ai["species"], ak["species"])
                dxik = ak["x"] - ai["x"]
                dyik = ak["y"] - ai["y"]
                dzik = ak.get("z", 0.0) - ai.get("z", 0.0)
                rik = math.sqrt(dxik * dxik + dyik * dyik + dzik * dzik)
                if rik >= pair_ik["R"] + pair_ik["D"] or rik < 1e-8:
                    continue
                fc_ik, dfc_ik = tersoff_cutoff(rik, pair_ik["R"], pair_ik["D"])
                cos_th = max(-0.9999, min(0.9999, (dxij * dxik + dyij * dyik + dzij * dzik) / (rij * rik)))
                g, dg = angular_penalty_g(cos_th, p_i)
                zeta += fc_ik * g
                triplets.append((k, rik, dxik / rik, dyik / rik, fc_ik, dfc_ik, g, dg, cos_th))

            b_term = (p_i.beta * zeta) ** p_i.n if zeta > 0 else 0.0
            one_plus_b = 1.0 + b_term
            b_ij = pair_ij["chi"] * (one_plus_b ** (-1.0 / (2.0 * p_i.n)))
            db_dzeta = (
                -0.5
                * pair_ij["chi"]
                * (one_plus_b ** (-1.0 / (2.0 * p_i.n) - 1.0))
                * p_i.beta
                * ((p_i.beta * zeta) ** (p_i.n - 1.0))
                if zeta > 1e-12
                else 0.0
            )

            e_pair = 0.5 * fc_ij * (fR + b_ij * fA)
            total_energy += e_pair
            if per_atom_energy is not None:
                per_atom_energy[i] += e_pair

            dE_dr = 0.5 * (dfc_ij * (fR + b_ij * fA) + fc_ij * (dfR + b_ij * dfA))
            fx[i] += dE_dr * uij_x
            fy[i] += dE_dr * uij_y
            fx[j] -= dE_dr * uij_x
            fy[j] -= dE_dr * uij_y

            pref = 0.5 * fc_ij * fA * db_dzeta
            if abs(pref) > 1e-14:
                for k, rik, uik_x, uik_y, fc_ik, dfc_ik, g, dg, cos_th in triplets:
                    d_zeta_drik = dfc_ik * g
                    d_zeta_dcos = fc_ik * dg
                    gj_x = pref * d_zeta_dcos * ((uik_x - cos_th * uij_x) / rij)
                    gj_y = pref * d_zeta_dcos * ((uik_y - cos_th * uij_y) / rij)
                    gk_x = pref * (d_zeta_drik * uik_x + d_zeta_dcos * ((uij_x - cos_th * uik_x) / rik))
                    gk_y = pref * (d_zeta_drik * uik_y + d_zeta_dcos * ((uij_y - cos_th * uik_y) / rik))
                    fx[j] -= gj_x
                    fy[j] -= gj_y
                    fx[k] -= gk_x
                    fy[k] -= gk_y
                    fx[i] += gj_x + gk_x
                    fy[i] += gj_y + gk_y

    return total_energy


def compute_bond_order_scans() -> Dict[str, Any]:
    """Evaluate Lindsay & Broido (2010) and Erhart & Albe (2005) equilibrium & stiffness metrics."""
    p_lb = TERSOFF_C_LINDSAY_2010
    g_sp2, _ = angular_penalty_g(-0.5, p_lb)
    b_sp2 = (1.0 + (p_lb.beta * 2.0 * g_sp2) ** p_lb.n) ** (-1.0 / (2.0 * p_lb.n))

    lb_curve: List[Dict[str, float]] = []
    min_e = float("inf")
    min_r = 1.42
    r = 1.15
    while r <= 2.055:
        fc, _ = tersoff_cutoff(r, p_lb.R, p_lb.D)
        ecoh = 1.5 * fc * (p_lb.A * math.exp(-p_lb.lambda1 * r) - b_sp2 * p_lb.B * math.exp(-p_lb.lambda2 * r))
        lb_curve.append({"r": round(r, 3), "ecohPerAtom": ecoh})
        if ecoh < min_e:
            min_e = ecoh
            min_r = r
        r += 0.015

    eps = 1e-4

    def _lb_bond_e(rr: float) -> float:
        fc, _ = tersoff_cutoff(rr, p_lb.R, p_lb.D)
        return fc * (p_lb.A * math.exp(-p_lb.lambda1 * rr) - b_sp2 * p_lb.B * math.exp(-p_lb.lambda2 * rr))

    cc_lb_k = (_lb_bond_e(min_r + eps) - 2.0 * _lb_bond_e(min_r) + _lb_bond_e(min_r - eps)) / (eps * eps)

    abop_curve: List[Dict[str, float]] = []
    abop_min_e = float("inf")
    abop_min_r = 1.428
    r = 1.15
    while r <= 2.055:
        u, _ = eval_abop_pair(r, ABOP_PAIR_CONSTANTS["CC"])
        ecoh = 1.23 * u
        abop_curve.append({"r": round(r, 3), "ecohPerAtom": ecoh})
        if ecoh < abop_min_e:
            abop_min_e = ecoh
            abop_min_r = r
        r += 0.015

    def _abop_u(pair: str, rr: float) -> float:
        return eval_abop_pair(rr, ABOP_PAIR_CONSTANTS[pair])[0]

    cc_abop_k = (_abop_u("CC", abop_min_r + eps) - 2.0 * _abop_u("CC", abop_min_r) + _abop_u("CC", abop_min_r - eps)) / (eps * eps)
    sic_r0 = ABOP_PAIR_CONSTANTS["SIC"]["r0"]
    sic_k = (_abop_u("SIC", sic_r0 + eps) - 2.0 * _abop_u("SIC", sic_r0) + _abop_u("SIC", sic_r0 - eps)) / (eps * eps)
    sisi_r0 = ABOP_PAIR_CONSTANTS["SISI"]["r0"]
    sisi_k = (_abop_u("SISI", sisi_r0 + eps) - 2.0 * _abop_u("SISI", sisi_r0) + _abop_u("SISI", sisi_r0 - eps)) / (eps * eps)

    return {
        "citation": "Lindsay & Broido Optimized Graphene (PRB 81, 205441, 2010) · Erhart & Albe SiC ABOP (PRB 71, 035211, 2005)",
        "grapheneLb2010CohVsR": lb_curve,
        "grapheneAbop2005CohVsR": abop_curve,
        "grapheneLb2010R0A": min_r,
        "grapheneLb2010EcohEv": min_e,
        "grapheneAbop2005R0A": abop_min_r,
        "grapheneAbop2005EcohEv": abop_min_e,
        "sic3DEqA": 1.785,
        "sic4DEqA": 1.89,
        "sisiAbopR0A": sisi_r0,
        "sisiAbopDeEv": ABOP_PAIR_CONSTANTS["SISI"]["De"],
        "ccLb2010StiffnessEvA2": cc_lb_k,
        "ccAbop2005StiffnessEvA2": cc_abop_k,
        "sicStiffnessEvA2": sic_k,
        "sisiAbopStiffnessEvA2": sisi_k,
    }
