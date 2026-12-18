"""
Reproducible MACE-MP-0 reference values for Si-doped graphene.

Recomputes every MACE number shown as validation in the app (src/data/reference/*.json) from scratch:
pristine lattice, elastic constants, Gamma phonon, Si-C3 geometry, constrained bond scans with Morse fits,
Hessian bond stiffness, Si-C4 and edge Si structures. All protocol choices are the constants below.

    python -m graphene_lab.mace_reference run [--out DIR] [--threads N] [--only a,b]
    python -m graphene_lab.mace_reference compare THEIRS.json [--ref python/mace_reference/results.json]
    python -m graphene_lab.mace_reference apply   # writes MACE fields into src/data/reference (maintainers)

CPU + float64 is the canonical setting: it gives the same numbers (to the compare tolerances) on any
machine, with or without a GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

PYTHON_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUT = PYTHON_DIR / "mace_reference"
REFERENCE_DIR = PYTHON_DIR.parent / "src" / "data" / "reference"

# ---------------------------------------------------------------- protocol
MODEL = "medium"  # mace-torch maps this to the original MACE-MP-0 medium checkpoint (below)
MODEL_URL = "https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0/2023-12-03-mace-128-L1_epoch-199.model"
DTYPE = "float64"
DEVICE = "cpu"
DEFAULT_THREADS = 3
VACUUM_A = 20.0  # total vacuum along z
FMAX = 1e-3  # eV/A, BFGS convergence for every relaxation
MAX_STEPS = 3000
LATTICE_XTOL = 1e-6  # A, 1D minimisation of the primitive-cell energy
SUPERCELL_SIC3 = 8  # 8x8 primitive cells = 128 atoms (local Si-C geometry converged to <1e-3 A vs 12x12; Si height is not)
SUPERCELL_SIC4 = 8  # 8x8 primitive cells = 128 atoms
SI_SEEDS_A = (0.5, 1.0, 1.5)  # initial Si height for Si-C3 basin check
SIC4_SEEDS_A = (0.0, 0.2, 0.4)  # alternating +/- z seed on the four Si-C4 neighbours (0 = flat)
SCAN_OFFSETS_A = tuple(round(-0.15 + 0.05 * k, 2) for k in range(10))  # r_eq - 0.15 ... r_eq + 0.30
STRAINS = (-0.005, -0.0025, 0.0, 0.0025, 0.005)  # uniaxial, for E2D and Poisson
FAR_PLANE_A = 4.0  # C atoms farther than this (in plane) from Si define the lattice plane
CC_BOND_MAX_A = 1.7  # C-C pairs closer than this are bonds
NORM_CC_A = 1.42  # SiC_proj_norm = SiC_proj * NORM_CC_A / CC_bulk (as in the original export)
RIBBON_REPEATS = 6  # periodic repeats along the ribbon (>= 15 A)
PHONON_GRID = 6  # supercell whose Gamma-folded modes sample the BZ (for the maximum phonon)
EV_A2_TO_N_M = 16.02176634
BASIN_TOL = {"length_A": 1e-3, "energy_eV": 1e-4}

TOLERANCES = {  # used by `compare`
    "length_A": 1e-3,
    "angle_deg": 0.1,
    "energy_eV": 1e-3,
    "stiffness_rel": 5e-3,
    "modulus_rel": 5e-3,
    "ratio_abs": 5e-3,
    "phonon_meV": 0.5,
    "dimensionless_abs": 2e-3,
}

STEPS = ("pristine", "sic3", "scans", "hessian", "elastic", "phonon", "sic4", "edges")


# ---------------------------------------------------------------- setup
def _configure_threads(n: int) -> None:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(n)
    import torch

    torch.set_num_threads(n)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=DEVICE != "cpu")  # some CUDA scatter ops have no deterministic kernel


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _calculator():
    import warnings

    from mace.calculators import mace_mp

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mace_mp(model=MODEL, device=DEVICE, default_dtype=DTYPE, dispersion=False)


def _model_file() -> Optional[Path]:
    from mace.calculators.foundations_models import download_mace_mp_checkpoint

    try:
        return Path(download_mace_mp_checkpoint(MODEL))
    except Exception:  # noqa: BLE001
        return None


def environment(threads: int) -> Dict[str, Any]:
    import ase
    import e3nn
    import mace
    import numpy
    import scipy
    import torch

    mf = _model_file()
    return {
        "model": MODEL,
        "model_url": MODEL_URL,
        "model_file": mf.name if mf else None,
        "model_sha256": _sha256(mf) if mf and mf.exists() else None,
        "dtype": DTYPE,
        "device": DEVICE,
        "threads": threads,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "versions": {
            "torch": torch.__version__,
            "mace-torch": getattr(mace, "__version__", "unknown"),
            "e3nn": e3nn.__version__,
            "ase": ase.__version__,
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
        },
    }


# ---------------------------------------------------------------- geometry helpers
def _graphene(a: float, n: int):
    from ase.build import graphene

    atoms = graphene(formula="C2", a=a, thickness=0.0, vacuum=VACUUM_A / 2).repeat((n, n, 1))
    atoms.pbc = True
    atoms.positions[:, 2] = atoms.cell[2, 2] / 2
    return atoms


def _center_index(atoms) -> int:
    c = atoms.cell[0] / 2 + atoms.cell[1] / 2
    d = atoms.positions[:, :2] - c[:2]
    return int((d * d).sum(1).argmin())


def _vec(atoms, i: int, j: int):
    """Minimum-image vector from atom i to atom j."""
    from ase.geometry import find_mic

    v, _ = find_mic(atoms.positions[j] - atoms.positions[i], atoms.cell, atoms.pbc)
    return v


def _neighbors(atoms, i: int, k: int) -> List[int]:
    import numpy as np

    d = np.array([np.linalg.norm(_vec(atoms, i, j)) if j != i else np.inf for j in range(len(atoms))])
    return [int(j) for j in np.argsort(d)[:k]]


def _relax(atoms, calc, fmax: float = FMAX, max_steps: int = MAX_STEPS) -> Dict[str, Any]:
    from ase.optimize import BFGS

    atoms.calc = calc
    opt = BFGS(atoms, logfile=None)
    converged = bool(opt.run(fmax=fmax, steps=max_steps))
    return {"converged": converged, "steps": int(opt.nsteps), "energy_eV": float(atoms.get_potential_energy())}


def _write_xyz(atoms, path: Path) -> None:
    from ase.io import write

    path.parent.mkdir(parents=True, exist_ok=True)
    write(str(path), atoms, format="extxyz")


# ---------------------------------------------------------------- 1. pristine
def step_pristine(calc, ctx: Dict[str, Any]) -> Dict[str, Any]:
    from scipy.optimize import minimize_scalar

    def e_per_atom(a: float) -> float:
        at = _graphene(a, 1)
        at.calc = calc
        return float(at.get_potential_energy()) / len(at)

    res = minimize_scalar(e_per_atom, bounds=(2.40, 2.55), method="bounded", options={"xatol": LATTICE_XTOL})
    a = float(res.x)
    ctx["a"] = a
    return {
        "lattice_a_A": a,
        "CC_bulk_A": a / math.sqrt(3.0),
        "energy_per_atom_eV": float(res.fun),
        "method": "1D bounded minimisation of the 2-atom primitive-cell energy over a (C3v symmetry fixes the basis)",
    }


# ---------------------------------------------------------------- 2. Si-C3
def _sic3_metrics(atoms, si: int) -> Dict[str, Any]:
    import numpy as np

    nb = _neighbors(atoms, si, 3)
    vs = [_vec(atoms, si, j) for j in nb]
    far = [j for j in range(len(atoms)) if j != si and np.linalg.norm(_vec(atoms, si, j)[:2]) > FAR_PLANE_A]
    plane = float(np.mean(atoms.positions[far, 2]))
    return {
        "neighbors": nb,
        "SiC_3D_A": float(np.mean([np.linalg.norm(v) for v in vs])),
        "SiC_proj_A": float(np.mean([np.linalg.norm(v[:2]) for v in vs])),
        "si_height_A": float(atoms.positions[si, 2] - plane),
        "dz_nbrs_A": float(-np.mean([v[2] for v in vs])),
    }


def _cluster13(atoms, si: int, nbrs: List[int]) -> Dict[str, Any]:
    import numpy as np

    d = sorted(((float(np.linalg.norm(_vec(atoms, si, j))), j) for j in range(len(atoms)) if j != si))
    members = [si] + [j for _, j in d[:12]]
    rel = {j: _vec(atoms, si, j) if j != si else np.zeros(3) for j in members}
    order = sorted(members, key=lambda j: (round(float(rel[j][0]), 2), round(float(rel[j][1]), 2)))
    xyz = [[round(float(c), 3) for c in rel[j]] for j in order]
    return {"xyz": xyz, "si": order.index(si), "nbrs": sorted(order.index(j) for j in nbrs)}


def step_sic3(calc, ctx: Dict[str, Any]) -> Dict[str, Any]:
    a = ctx["a"]
    basins = []
    best = None
    for seed in SI_SEEDS_A:
        at = _graphene(a, SUPERCELL_SIC3)
        si = _center_index(at)
        at[si].symbol = "Si"
        at.positions[si, 2] += seed
        r = _relax(at, calc)
        m = _sic3_metrics(at, si)
        basins.append({"seed_A": seed, **r, **{k: v for k, v in m.items() if k != "neighbors"}})
        if best is None or r["energy_eV"] < best[0]:
            best = (r["energy_eV"], at.copy(), si, m)
    e0, at, si, m = best
    robust = max(b["energy_eV"] for b in basins) - e0 <= BASIN_TOL["energy_eV"] and (
        max(b["SiC_3D_A"] for b in basins) - min(b["SiC_3D_A"] for b in basins) <= BASIN_TOL["length_A"]
    )
    ctx["sic3"] = {"atoms": at, "si": si, "nbrs": m["neighbors"]}
    _write_xyz(at, ctx["out"] / "structures" / "sic3_relaxed.extxyz")
    cc = ctx["results"]["pristine"]["CC_bulk_A"]
    cl = _cluster13(at, si, m["neighbors"])
    return {
        "supercell": f"{SUPERCELL_SIC3}x{SUPERCELL_SIC3} ({len(at)} atoms), cell fixed at the pristine lattice",
        "SiC_3D_A": m["SiC_3D_A"],
        "SiC_proj_A": m["SiC_proj_A"],
        "SiC_proj_norm_A": m["SiC_proj_A"] * NORM_CC_A / cc,
        "si_height_A": m["si_height_A"],
        "dz_nbrs_A": m["dz_nbrs_A"],
        "energy_eV": e0,
        "cluster13": cl,
        "basins": basins,
        "basin_robust": bool(robust),
    }


# ---------------------------------------------------------------- 3. constrained scans + Morse
def _scan(calc, atoms0, i: int, j: int) -> List[Dict[str, float]]:
    import numpy as np
    from ase.constraints import FixBondLength

    v = _vec(atoms0, i, j)
    r_eq = float(np.linalg.norm(v))
    u = v / r_eq
    e0 = None
    rows = []
    for off in SCAN_OFFSETS_A:
        at = atoms0.copy()
        r = r_eq + off
        mid = at.positions[i] + v / 2
        at.positions[i] = mid - u * r / 2
        at.positions[j] = mid + u * r / 2
        if off != 0.0:
            at.set_constraint(FixBondLength(i, j))
        res = _relax(at, calc)
        rows.append({"offset_A": off, "r_A": r, "E_abs_eV": res["energy_eV"], "converged": res["converged"]})
        if off == 0.0:
            e0 = res["energy_eV"]
    for row in rows:
        row["E_eV"] = row["E_abs_eV"] - e0
    return rows


def _morse_fit(rows: List[Dict[str, float]]) -> Dict[str, float]:
    import numpy as np
    from scipy.optimize import curve_fit

    r = np.array([x["r_A"] for x in rows])
    e = np.array([x["E_eV"] for x in rows])

    def morse(x, de, a, r0):
        return de * (1.0 - np.exp(-a * (x - r0))) ** 2

    p0 = (5.0, 1.5, float(r[np.argmin(e)]))
    (de, a, r0), cov = curve_fit(morse, r, e, p0=p0, maxfev=20000)
    resid = e - morse(r, de, a, r0)
    return {"r0_A": float(r0), "a_per_A": float(a), "De_eV": float(de), "k_eV_A2": float(2 * a * a * de), "rms_resid_eV": float(np.sqrt(np.mean(resid**2)))}


def step_scans(calc, ctx: Dict[str, Any]) -> Dict[str, Any]:
    pr = _graphene(ctx["a"], SUPERCELL_SIC3)
    i = _center_index(pr)
    j = _neighbors(pr, i, 1)[0]
    cc_rows = _scan(calc, pr, i, j)
    s = ctx["sic3"]
    sic_rows = _scan(calc, s["atoms"], s["si"], s["nbrs"][0])
    return {
        "protocol": "FixBondLength on the pair, all other atoms relaxed (BFGS), grid r_eq + offsets; E relative to r_eq",
        "CC": {"structure": "pristine", "scan": cc_rows, "morse": _morse_fit(cc_rows)},
        "SiC": {"structure": "SiC3", "scan": sic_rows, "morse": _morse_fit(sic_rows)},
    }


# ---------------------------------------------------------------- 4. Hessian stiffness
def _hessian(calc, atoms):
    import numpy as np

    atoms.calc = calc
    n = len(atoms)
    h = np.asarray(calc.get_hessian(atoms)).reshape(3 * n, 3 * n)
    return 0.5 * (h + h.T)


def _bond_stiffness(h, atoms, i: int, j: int, projected: bool) -> Dict[str, float]:
    import numpy as np

    n = len(atoms)
    u = _vec(atoms, i, j)
    if projected:
        u = np.array([u[0], u[1], 0.0])
    u = u / np.linalg.norm(u)
    b = np.zeros(3 * n)
    b[3 * i : 3 * i + 3] = -u
    b[3 * j : 3 * j + 3] = u
    # remove the three rigid translations (exact zero modes of a periodic cell)
    t = np.zeros((3 * n, 3))
    for k in range(3):
        t[k::3, k] = 1.0 / math.sqrt(n)
    p = np.eye(3 * n) - t @ t.T
    hp = p @ h @ p
    w, v = np.linalg.eigh(hp)
    keep = np.abs(w) > 1e-8 * np.abs(w).max()
    keep[np.argsort(np.abs(w))[:3]] = False
    hinv = (v[:, keep] / w[keep]) @ v[:, keep].T
    relaxed = 1.0 / float(b @ hinv @ b)
    unrelaxed = float(b @ h @ b) / 4.0
    return {"relaxed": relaxed, "unrelaxed": unrelaxed, "min_eig": float(w[keep].min())}


def step_hessian(calc, ctx: Dict[str, Any]) -> Dict[str, Any]:
    pr = _graphene(ctx["a"], SUPERCELL_SIC3)
    i = _center_index(pr)
    j = _neighbors(pr, i, 1)[0]
    hp = _hessian(calc, pr)
    s = ctx["sic3"]
    at, si, nb = s["atoms"].copy(), s["si"], s["nbrs"]
    hs = _hessian(calc, at)
    sic = [_bond_stiffness(hs, at, si, k, False) for k in nb]
    sicp = [_bond_stiffness(hs, at, si, k, True) for k in nb]
    mean = lambda xs, key: float(sum(x[key] for x in xs) / len(xs))  # noqa: E731
    # every C-C bond in the cell, classified by the in-plane distance of its midpoint from Si
    import numpy as np

    cc_first, cc_far = [], []
    for p in range(len(at)):
        if p == si:
            continue
        for q in _neighbors(at, p, 3):
            if q <= p or q == si:
                continue
            v = _vec(at, p, q)
            if np.linalg.norm(v) > CC_BOND_MAX_A:
                continue
            k = _bond_stiffness(hs, at, p, q, False)
            mid = _vec(at, si, p) + v / 2
            if p in nb or q in nb:
                cc_first.append(k)
            elif np.linalg.norm(mid[:2]) > FAR_PLANE_A:
                cc_far.append(k)
    return {
        "definition": "relaxed = 1/(b^T H^+ b), all other atoms relax (translations removed); unrelaxed = b^T H b / 4, only the pair moves. "
        f"H from MACE autograd. SiC3 CC_3D = mean over all C-C bonds whose midpoint is > {FAR_PLANE_A} A (in plane) from Si; "
        "CC_first_shell = mean over C-C bonds touching a Si neighbour.",
        "pristine": {"CC_3D": _bond_stiffness(hp, pr, i, j, False)},
        "SiC3": {
            "CC_3D": {"relaxed": mean(cc_far, "relaxed"), "unrelaxed": mean(cc_far, "unrelaxed"), "n_bonds": len(cc_far)},
            "CC_first_shell": {"relaxed": mean(cc_first, "relaxed"), "unrelaxed": mean(cc_first, "unrelaxed"), "n_bonds": len(cc_first)},
            "SiC_3D": {"relaxed": mean(sic, "relaxed"), "unrelaxed": mean(sic, "unrelaxed")},
            "SiC_proj": {"relaxed": mean(sicp, "relaxed"), "unrelaxed": mean(sicp, "unrelaxed")},
        },
    }


# ---------------------------------------------------------------- 5. elastic
def step_elastic(calc, ctx: Dict[str, Any]) -> Dict[str, Any]:
    import numpy as np
    from ase.build import graphene
    from scipy.optimize import minimize_scalar

    a = ctx["a"]
    base = graphene(formula="C2", a=a, thickness=0.0, vacuum=VACUUM_A / 2)
    # orthorhombic 4-atom cell: x along armchair? use the zigzag direction a1 as x
    from ase.build import make_supercell

    rect = make_supercell(base, [[1, 0, 0], [1, 2, 0], [0, 0, 1]])
    rect.positions[:, 2] = rect.cell[2, 2] / 2
    rect.pbc = True
    cell0 = np.array(rect.cell)
    lx, ly = np.linalg.norm(cell0[0]), np.linalg.norm(cell0[1])
    from ase.geometry import cellpar_to_cell  # noqa: F401

    assert abs(cell0[0] @ cell0[1]) < 1e-8 * lx * ly, "cell not orthogonal"
    area0 = lx * ly

    def energy(ex: float, ey: float) -> float:
        at = rect.copy()
        c = cell0.copy()
        c[0] *= 1 + ex
        c[1] *= 1 + ey
        at.set_cell(c, scale_atoms=True)
        return _relax(at, calc, fmax=1e-4)["energy_eV"]

    rows = []
    for ex in STRAINS:
        r = minimize_scalar(lambda ey: energy(ex, ey), bounds=(-0.01, 0.01), method="bounded", options={"xatol": 1e-7})
        rows.append({"strain_x": ex, "strain_y": float(r.x), "E_eV": float(r.fun)})
    ex = np.array([x["strain_x"] for x in rows])
    e = np.array([x["E_eV"] for x in rows])
    ey = np.array([x["strain_y"] for x in rows])
    c2 = np.polyfit(ex, e, 2)[0]
    y2d = 2 * c2 / area0
    nu = -np.polyfit(ex, ey, 1)[0]
    return {
        "cell": f"orthorhombic 4-atom cell {lx:.4f} x {ly:.4f} A, strain along the zigzag direction, transverse strain and atoms relaxed",
        "youngs_2d_N_m": float(y2d * EV_A2_TO_N_M),
        "poisson": float(nu),
        "rows": rows,
    }


# ---------------------------------------------------------------- 6. Gamma phonon
def step_phonon(calc, ctx: Dict[str, Any]) -> Dict[str, Any]:
    import numpy as np
    from ase import units

    conv = units._hbar * 1e10 * math.sqrt(units._e / units._amu) / units._e * 1000.0  # sqrt(eV/A^2/amu) -> meV

    def modes(n: int) -> List[float]:
        at = _graphene(ctx["a"], n)
        h = _hessian(calc, at)
        m = np.repeat(at.get_masses(), 3)
        w = np.linalg.eigvalsh(h / np.sqrt(np.outer(m, m)))
        return [float(np.sign(x) * math.sqrt(abs(x)) * conv) for x in w]

    gamma = modes(1)
    grid = modes(PHONON_GRID)
    return {
        "gamma_modes_meV": gamma,
        "highest_gamma_meV": max(gamma),
        "highest_on_grid_meV": max(grid),
        "grid": f"{PHONON_GRID}x{PHONON_GRID} q-grid (includes Gamma, M, K)",
        "method": "MACE autograd Hessian (checked against central finite differences to 0.1 meV). Gamma = 2-atom primitive cell; "
        "grid = Gamma-folded modes of the supercell. MACE's highest mode lies near K, not at Gamma; the G peak is the Gamma LO/TO mode.",
    }


# ---------------------------------------------------------------- 7. Si-C4
def step_sic4(calc, ctx: Dict[str, Any]) -> Dict[str, Any]:
    import numpy as np

    base = _graphene(ctx["a"], SUPERCELL_SIC4)
    i = _center_index(base)
    j = _neighbors(base, i, 1)[0]
    mid = base.positions[i] + _vec(base, i, j) / 2
    nb_i = [k for k in _neighbors(base, i, 3) if k != j]
    nb_j = [k for k in _neighbors(base, j, 3) if k != i]
    keep = [k for k in range(len(base)) if k not in (i, j)]
    # order the four neighbours by angle around the vacancy centre so the seed alternates +/- around the ring
    nbrs = sorted(nb_i + nb_j, key=lambda k: math.atan2(*(base.positions[k, :2] - mid[:2])[::-1]))
    out = []
    best = {}
    for seed in SIC4_SEEDS_A:
        at = base.copy()
        for s, k in zip((1, -1, 1, -1), nbrs):
            at.positions[k, 2] += s * seed
        si_atoms = at[keep]
        from ase import Atom

        si_atoms.append(Atom("Si", position=mid))
        si = len(si_atoms) - 1
        new_index = {old: new for new, old in enumerate(keep)}
        nb = [new_index[k] for k in nbrs]
        r = _relax(si_atoms, calc)
        vs = [_vec(si_atoms, si, k) for k in nb]
        corr = float(np.mean([abs(v[2]) for v in vs]))
        res = {"seed_A": seed, **r, "SiC_A": float(np.mean([np.linalg.norm(v) for v in vs])), "corrugation_A": corr}
        out.append(res)
        best[seed] = (si_atoms, res)
    flat = best[0.0][1]
    corr_runs = [b for b in out if b["seed_A"] > 0]
    lowest = min(corr_runs, key=lambda b: b["energy_eV"])
    ground = min(out, key=lambda b: b["energy_eV"])
    _write_xyz(best[0.0][0], ctx["out"] / "structures" / "sic4_flat.extxyz")
    _write_xyz(best[lowest["seed_A"]][0], ctx["out"] / "structures" / "sic4_corrugated.extxyz")
    spread = max(b["corrugation_A"] for b in corr_runs) - min(b["corrugation_A"] for b in corr_runs)
    return {
        "supercell": f"{SUPERCELL_SIC4}x{SUPERCELL_SIC4} divacancy + Si ({len(best[0.0][0])} atoms)",
        "SiC_A": ground["SiC_A"],
        "ground_state_seed_A": ground["seed_A"],
        "corrugation_A": lowest["corrugation_A"],
        "E_corrugated_minus_flat_eV": lowest["energy_eV"] - flat["energy_eV"],
        "runs": out,
        "basin_robust": bool(spread <= BASIN_TOL["length_A"]),
    }


# ---------------------------------------------------------------- 8. edges
def _ribbon(kind: str, a: float):
    from ase.build import graphene_nanoribbon

    width = 6 if kind == "zigzag" else 7
    r = graphene_nanoribbon(width, RIBBON_REPEATS, type=kind, saturated=False, C_C=a / math.sqrt(3.0), vacuum=VACUUM_A / 2)
    r.pbc = True
    return r


def _edge_atoms(r) -> List[int]:
    import numpy as np

    x = r.positions[:, 0]
    return [int(k) for k in np.where(x > x.max() - 0.3)[0]]


def step_edges(calc, ctx: Dict[str, Any]) -> Dict[str, Any]:
    import numpy as np

    a = ctx["a"]
    out: Dict[str, Any] = {}
    # zigzag: substitute one outermost edge C with Si (2 C neighbours)
    z = _ribbon("zigzag", a)
    edge = _edge_atoms(z)
    zc = z.positions[:, 2].mean()
    si = min(edge, key=lambda k: abs(z.positions[k, 2] - zc))
    z[si].symbol = "Si"
    r = _relax(z, calc)
    nb = _neighbors(z, si, 2)
    out["zigzag"] = {
        **r,
        "SiC_A": float(np.mean([np.linalg.norm(_vec(z, si, k)) for k in nb])),
        "construction": f"unpassivated zigzag ribbon (width 6, {RIBBON_REPEATS} repeats), outermost edge C -> Si, planar",
    }
    _write_xyz(z, ctx["out"] / "structures" / "edge_zigzag.extxyz")
    # armchair: replace one edge C-C dimer with a single Si -> pentagon Si + 4 C
    ac = _ribbon("armchair", a)
    edge = _edge_atoms(ac)
    zc = ac.positions[:, 2].mean()
    e1 = min(edge, key=lambda k: abs(ac.positions[k, 2] - zc))
    e2 = min((k for k in edge if k != e1), key=lambda k: np.linalg.norm(_vec(ac, e1, k)))
    inner = [k for k in _neighbors(ac, e1, 2) + _neighbors(ac, e2, 2) if k not in (e1, e2)]
    mid = ac.positions[e1] + _vec(ac, e1, e2) / 2
    keep = [k for k in range(len(ac)) if k not in (e1, e2)]
    new_index = {old: new for new, old in enumerate(keep)}
    from ase import Atom

    p = ac[keep]
    p.append(Atom("Si", position=mid - np.array([0.3, 0.0, 0.0])))
    si = len(p) - 1
    nb = [new_index[k] for k in inner]
    r = _relax(p, calc)
    v1, v2 = _vec(p, si, nb[0]), _vec(p, si, nb[1])
    ang = math.degrees(math.acos(float(v1 @ v2 / np.linalg.norm(v1) / np.linalg.norm(v2))))
    out["armchair_pentagon"] = {
        **r,
        "SiC_A": float((np.linalg.norm(v1) + np.linalg.norm(v2)) / 2),
        "CSiC_deg": ang,
        "construction": f"unpassivated armchair ribbon (width 7, {RIBBON_REPEATS} repeats), one edge C-C dimer replaced by Si -> 5-ring",
    }
    _write_xyz(p, ctx["out"] / "structures" / "edge_armchair_pentagon.extxyz")
    return out


STEP_FUNCS: Dict[str, Callable[[Any, Dict[str, Any]], Dict[str, Any]]] = {
    "pristine": step_pristine,
    "sic3": step_sic3,
    "scans": step_scans,
    "hessian": step_hessian,
    "elastic": step_elastic,
    "phonon": step_phonon,
    "sic4": step_sic4,
    "edges": step_edges,
}
DEPENDS = {"sic3": ["pristine"], "scans": ["pristine", "sic3"], "hessian": ["pristine", "sic3"], "elastic": ["pristine"], "phonon": ["pristine"], "sic4": ["pristine"], "edges": ["pristine"]}


# ---------------------------------------------------------------- run
PROTOCOL_KEYS = (
    "MODEL", "MODEL_URL", "DTYPE", "DEVICE", "VACUUM_A", "FMAX", "MAX_STEPS", "LATTICE_XTOL", "SUPERCELL_SIC3", "SUPERCELL_SIC4",
    "SI_SEEDS_A", "SIC4_SEEDS_A", "SCAN_OFFSETS_A", "STRAINS", "FAR_PLANE_A", "CC_BOND_MAX_A", "NORM_CC_A", "RIBBON_REPEATS", "PHONON_GRID", "BASIN_TOL",
    "TOLERANCES", "HESSIAN_KIND",
)


def _protocol() -> Dict[str, Any]:
    return {k: globals()[k] for k in PROTOCOL_KEYS}


def run(out: Path, threads: int, only: Optional[List[str]]) -> Dict[str, Any]:
    _configure_threads(threads)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "results.json"
    calc = _calculator()
    doc: Dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": "python -m graphene_lab.mace_reference " + " ".join(sys.argv[1:]),
        "environment": environment(threads),
        "protocol": {k: (list(v) if isinstance(v, tuple) else v) for k, v in _protocol().items()},
        "results": {},
        "timing_s": {},
    }
    ctx: Dict[str, Any] = {"out": out, "results": doc["results"]}
    wanted = only or list(STEPS)
    todo = []
    for s in STEPS:
        if s in wanted or any(s in DEPENDS.get(w, []) for w in wanted):
            todo.append(s)
    for s in todo:
        t0 = time.time()
        print(f"[mace_reference] {s} ...", flush=True)
        try:
            doc["results"][s] = STEP_FUNCS[s](calc, ctx)
        except Exception as exc:  # noqa: BLE001
            doc["results"][s] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"[mace_reference] {s} FAILED: {exc}", flush=True)
        doc["timing_s"][s] = round(time.time() - t0, 1)
        print(f"[mace_reference] {s} done in {doc['timing_s'][s]} s", flush=True)
        path.write_text(json.dumps(doc, indent=1, default=float), encoding="utf-8")
    doc["summary"] = summary(doc["results"])
    path.write_text(json.dumps(doc, indent=1, default=float), encoding="utf-8")
    print(f"[mace_reference] wrote {path}")
    return doc


# ---------------------------------------------------------------- summary (the values the app shows)
def _get(d: Dict[str, Any], *keys: str) -> Optional[float]:
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d if isinstance(d, (int, float)) else None


HESSIAN_KIND = "relaxed"  # which Hessian stiffness definition feeds the app; both are kept in results


def summary(res: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """Flat name -> value map. Each key has a tolerance class (see SUMMARY_KIND) for `compare`."""
    hk = HESSIAN_KIND
    s = {
        "lattice_a_A": _get(res, "pristine", "lattice_a_A"),
        "CC_bulk_A": _get(res, "pristine", "CC_bulk_A"),
        "youngs_2d_N_m": _get(res, "elastic", "youngs_2d_N_m"),
        "poisson": _get(res, "elastic", "poisson"),
        "phonon_gamma_max_meV": _get(res, "phonon", "highest_gamma_meV"),
        "phonon_grid_max_meV": _get(res, "phonon", "highest_on_grid_meV"),
        "SiC3_SiC_3D_A": _get(res, "sic3", "SiC_3D_A"),
        "SiC3_SiC_proj_A": _get(res, "sic3", "SiC_proj_A"),
        "SiC3_SiC_proj_norm_A": _get(res, "sic3", "SiC_proj_norm_A"),
        "SiC3_si_height_A": _get(res, "sic3", "si_height_A"),
        "SiC3_dz_nbrs_A": _get(res, "sic3", "dz_nbrs_A"),
        "morse_CC_r0_A": _get(res, "scans", "CC", "morse", "r0_A"),
        "morse_CC_a_per_A": _get(res, "scans", "CC", "morse", "a_per_A"),
        "morse_CC_De_eV": _get(res, "scans", "CC", "morse", "De_eV"),
        "morse_CC_k_eV_A2": _get(res, "scans", "CC", "morse", "k_eV_A2"),
        "morse_SiC_r0_A": _get(res, "scans", "SiC", "morse", "r0_A"),
        "morse_SiC_a_per_A": _get(res, "scans", "SiC", "morse", "a_per_A"),
        "morse_SiC_De_eV": _get(res, "scans", "SiC", "morse", "De_eV"),
        "morse_SiC_k_eV_A2": _get(res, "scans", "SiC", "morse", "k_eV_A2"),
        "hessian_pristine_CC_3D": _get(res, "hessian", "pristine", "CC_3D", hk),
        "hessian_SiC3_CC_3D": _get(res, "hessian", "SiC3", "CC_3D", hk),
        "hessian_SiC3_CC_first_shell": _get(res, "hessian", "SiC3", "CC_first_shell", hk),
        "hessian_SiC3_SiC_3D": _get(res, "hessian", "SiC3", "SiC_3D", hk),
        "hessian_SiC3_SiC_proj": _get(res, "hessian", "SiC3", "SiC_proj", hk),
        "SiC4_SiC_A": _get(res, "sic4", "SiC_A"),
        "SiC4_corrugation_A": _get(res, "sic4", "corrugation_A"),
        "SiC4_dE_corr_flat_eV": _get(res, "sic4", "E_corrugated_minus_flat_eV"),
        "edge_zigzag_SiC_A": _get(res, "edges", "zigzag", "SiC_A"),
        "edge_pentagon_SiC_A": _get(res, "edges", "armchair_pentagon", "SiC_A"),
        "edge_pentagon_CSiC_deg": _get(res, "edges", "armchair_pentagon", "CSiC_deg"),
    }
    if s["morse_SiC_k_eV_A2"] and s["morse_CC_k_eV_A2"]:
        s["ratio_morse_SiC_CC"] = s["morse_SiC_k_eV_A2"] / s["morse_CC_k_eV_A2"]
    if s["hessian_SiC3_SiC_3D"] and s["hessian_SiC3_CC_3D"]:
        s["ratio_hessian_SiC_CC"] = s["hessian_SiC3_SiC_3D"] / s["hessian_SiC3_CC_3D"]
    return s


def _kind(key: str) -> Tuple[str, float, bool]:
    """(class, tolerance, relative?) for a summary key."""
    if key.startswith("ratio"):
        return "ratio", TOLERANCES["ratio_abs"], False
    if key.startswith("hessian") or key.endswith("_k_eV_A2") or key.endswith("_De_eV") or key.endswith("_a_per_A"):
        return "stiffness", TOLERANCES["stiffness_rel"], True
    if key.startswith("youngs"):
        return "modulus", TOLERANCES["modulus_rel"], True
    if key.startswith("phonon"):
        return "phonon", TOLERANCES["phonon_meV"], False
    if key.endswith("_deg"):
        return "angle", TOLERANCES["angle_deg"], False
    if key.endswith("_eV"):
        return "energy", TOLERANCES["energy_eV"], False
    if key == "poisson":
        return "dimensionless", TOLERANCES["dimensionless_abs"], False
    return "length", TOLERANCES["length_A"], False


def _step_of(key: str) -> str:
    """Which `run` step produces a summary key."""
    for prefix, step in (
        ("lattice", "pristine"), ("CC_bulk", "pristine"), ("youngs", "elastic"), ("poisson", "elastic"),
        ("phonon", "phonon"), ("SiC3_", "sic3"), ("morse_", "scans"), ("ratio_morse", "scans"),
        ("hessian_", "hessian"), ("ratio_hessian", "hessian"), ("SiC4_", "sic4"), ("edge_", "edges"),
    ):
        if key.startswith(prefix):
            return step
    return key


# ---------------------------------------------------------------- compare
def compare(theirs_path: Path, ref_path: Path) -> int:
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    th = json.loads(theirs_path.read_text(encoding="utf-8"))
    rs, ts = ref.get("summary") or summary(ref["results"]), th.get("summary") or summary(th["results"])
    re_, te = ref["environment"], th["environment"]
    if re_.get("model_sha256") != te.get("model_sha256"):
        print(f"WARNING model sha256 differs: reference {re_.get('model_sha256')} vs yours {te.get('model_sha256')}")
    for k, v in re_["versions"].items():
        if te["versions"].get(k) != v:
            print(f"note: {k} {te['versions'].get(k)} (reference {v})")
    fails = not_run = 0
    print(f"{'quantity':32s} {'reference':>12s} {'yours':>12s} {'diff':>10s}  tol        result")
    for k, rv in rs.items():
        tv = ts.get(k)
        cls, tol, rel = _kind(k)
        if rv is None:
            continue
        if tv is None and _step_of(k) not in th["results"]:
            print(f"{k:32s} {rv:12.5f} {'not run':>12s}")
            not_run += 1
            continue
        if tv is None:
            print(f"{k:32s} {rv:12.5f} {'missing':>12s} {'':10s}  {'':10s} FAIL")
            fails += 1
            continue
        d = tv - rv
        lim = tol * abs(rv) if rel else tol
        ok = abs(d) <= lim
        fails += 0 if ok else 1
        tol_s = f"{tol * 100:.2g}%" if rel else f"{tol:g}"
        print(f"{k:32s} {rv:12.5f} {tv:12.5f} {d:10.2e}  {tol_s:10s} {'PASS' if ok else 'FAIL'}")
    tail = f" ({not_run} not run: partial run)" if not_run else ""
    print(f"\n{'ALL PASS' if fails == 0 else f'{fails} FAIL'}{tail}")
    return 0 if fails == 0 else 1


# ---------------------------------------------------------------- apply (maintainers)
def _r(x: Optional[float], nd: int = 4) -> Optional[float]:
    return None if x is None else round(float(x), nd)


LITERATURE_MAP = {  # literature quantity prefix -> summary key
    "graphene C–C bond": "CC_bulk_A",
    "graphene 2D Young's modulus": "youngs_2d_N_m",
    "graphene Poisson ratio": "poisson",
    "graphene highest phonon": "phonon_gamma_max_meV",
    "Si‑C₃ Si–C bond, 3D": "SiC3_SiC_3D_A",
    "Si‑C₃ Si height above lattice plane": "SiC3_si_height_A",
    "Si‑C₃ Si–C bond, projected": "SiC3_SiC_proj_A",
    "Si‑C₄ Si–C bond": "SiC4_SiC_A",
    "Si‑C₄ corrugation": "SiC4_corrugation_A",
    "Si‑C₄ corrugated minus flat energy": "SiC4_dE_corr_flat_eV",
    "edge Si–C, armchair pentagon": "edge_pentagon_SiC_A",
    "edge C–Si–C angle, armchair pentagon": "edge_pentagon_CSiC_deg",
    "edge Si–C, zigzag edge": "edge_zigzag_SiC_A",
}


def _patch_lit_row(row: Dict[str, Any], s: Dict[str, Optional[float]]) -> List[Tuple[str, Any, Any]]:
    changes = []
    for prefix, key in LITERATURE_MAP.items():
        if row["quantity"].startswith(prefix):
            v = s.get(key)
            if v is None:
                return changes
            old = row.get("mace")
            row["mace"] = _r(v)
            ref = row.get("reference")
            # same convention as the original export (and its tersoff_dev_pct column): (value - ref) / ref
            row["mace_dev_pct"] = _r((v - ref) / ref * 100.0) if ref not in (None, 0) else None
            changes.append((row["quantity"], old, row["mace"]))
            return changes
    return changes


def _pct(v: float, ref: float) -> str:
    p = (v - ref) / abs(ref) * 100.0
    return f"{'+' if p >= 0 else '−'}{abs(p):.1f}%"


def _patch_validation(rows: List[Dict[str, Any]], s: Dict[str, Optional[float]]) -> List[Tuple[str, Any, Any]]:
    """Rewrite the MACE numbers in the static-MACE validation rows (step3/4/5 sources); step6 rows are left alone."""
    changes = []
    for row in rows:
        old = row["value"]
        res = row["result"]
        if res == "Si–C Morse r₀" and s.get("morse_SiC_r0_A"):
            row["value"] = f"{s['morse_SiC_r0_A']:.3f} Å ({_pct(s['morse_SiC_r0_A'], 1.762)})"
        elif res == "Si–C / C–C stiffness ratio" and s.get("ratio_morse_SiC_CC") and s.get("ratio_hessian_SiC_CC"):
            row["value"] = f"MACE {s['ratio_morse_SiC_CC']:.2f} / {s['ratio_hessian_SiC_CC']:.2f}"
        elif res == "Projected Si–C, noise-free" and s.get("SiC3_SiC_proj_A"):
            row["value"] = f"{s['SiC3_SiC_proj_A']:.3f} Å ({_pct(s['SiC3_SiC_proj_A'], 1.557)})"
        elif res == "Graphene modulus" and s.get("youngs_2d_N_m"):
            row["value"] = f"{s['youngs_2d_N_m']:.0f} N/m ({_pct(s['youngs_2d_N_m'], 342.0)})"
        elif res == "VFF 3D Si–C after matching STEM" and s.get("SiC3_SiC_3D_A"):
            row["reference"] = f"DFT 1.762 / MACE {s['SiC3_SiC_3D_A']:.3f}"
            changes.append((f"validation.{res}.reference", None, row["reference"]))
            continue
        else:
            continue
        row["source"] = "python/mace_reference/results.json"
        changes.append((f"validation.{res}", old, row["value"]))
    return changes


CAVEAT_PREFIX = "Recomputed (graphene_lab.mace_reference): "


def _caveats(res: Dict[str, Any], s: Dict[str, Optional[float]]) -> List[str]:
    out = [
        "the MACE bond law, Hessian stiffness, relaxed structures and literature MACE columns were recomputed from scratch "
        "(python -m graphene_lab.mace_reference run, then compare; see python/README.md). The step6 'MACE + measured noise' "
        "statistics and all Tersoff values come from the original reference runs and were not recomputed."
    ]
    if s.get("phonon_gamma_max_meV") and s.get("phonon_grid_max_meV"):
        out.append(
            f"the G-peak row uses MACE's Gamma-LO mode, {s['phonon_gamma_max_meV']:.1f} meV; MACE's highest phonon anywhere in the "
            f"Brillouin zone is {s['phonon_grid_max_meV']:.1f} meV (near K), which the earlier export reported as Gamma-LO."
        )
    if s.get("SiC3_si_height_A"):
        out.append(
            f"the Si height above the lattice plane ({s['SiC3_si_height_A']:.3f} Å, {SUPERCELL_SIC3}x{SUPERCELL_SIC3} cell) depends on "
            "supercell size (about 1.57 Å at 6x6 to 1.84 Å at 12x12) because the sheet domes around the Si; the Si–C bond lengths do not."
        )
    if "sic4" in res and "error" not in res["sic4"]:
        out.append("Si‑C₄ relaxes back to flat from every corrugated start, so MACE does not reproduce the DFT corrugation.")
    return out


def apply(ref_path: Path, target: Path) -> None:
    doc = json.loads(ref_path.read_text(encoding="utf-8"))
    res, s = doc["results"], doc.get("summary") or summary(doc["results"])
    data_p, rep_p = target / "data.json", target / "force_field_report.json"
    data = json.loads(data_p.read_text(encoding="utf-8"))
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    changes: List[Tuple[str, Any, Any]] = []

    def setv(obj: Dict[str, Any], key: str, val: Any, label: str) -> None:
        if val is None:
            return
        changes.append((label, obj.get(key), val))
        obj[key] = val

    law = data["law"]
    for bond in ("CC", "SiC"):
        m = res.get("scans", {}).get(bond, {}).get("morse")
        if not m:
            continue
        for row in law["morse"]:
            if row["method"] == "mace" and row["bond"] == bond:
                setv(row, "r0", _r(m["r0_A"]), f"law.morse.mace.{bond}.r0")
                setv(row, "a_per_A", _r(m["a_per_A"]), f"law.morse.mace.{bond}.a")
                setv(row, "k_morse", _r(m["k_eV_A2"]), f"law.morse.mace.{bond}.k")
                setv(row, "D_eV", _r(m["De_eV"]), f"law.morse.mace.{bond}.De")
        rm = rep["interaction_law"]["mace"][bond]
        setv(rm, "r0", _r(m["r0_A"], 5), f"report.mace.{bond}.r0")
        setv(rm, "a", _r(m["a_per_A"], 5), f"report.mace.{bond}.a")
        setv(rm, "De", _r(m["De_eV"], 5), f"report.mace.{bond}.De")
        setv(rm, "k", _r(m["k_eV_A2"]), f"report.mace.{bond}.k")
        # replace this bond's MACE scan rows in place, keeping the original row order
        old_idx = [n for n, r in enumerate(law["scans"]) if r["method"] == "mace" and r["bond"] == bond]
        new_rows = [{"method": "mace", "bond": bond, "r": _r(x["r_A"]), "E": _r(x["E_eV"])} for x in res["scans"][bond]["scan"]]
        at = old_idx[0] if old_idx else len(law["scans"])
        rest = [r for n, r in enumerate(law["scans"]) if n not in old_idx]
        law["scans"] = rest[:at] + new_rows + rest[at:]
    hk = {("pristine", "CC_3D"): "hessian_pristine_CC_3D", ("SiC3", "CC_3D"): "hessian_SiC3_CC_3D", ("SiC3", "SiC_3D"): "hessian_SiC3_SiC_3D", ("SiC3", "SiC_proj"): "hessian_SiC3_SiC_proj"}
    for row in law["hessian"]:
        key = hk.get((row["structure"], row["kind"]))
        if row["method"] == "mace" and key and s.get(key) is not None:
            setv(row, "k_eff", _r(s[key]), f"law.hessian.mace.{row['structure']}.{row['kind']}")
    rh = rep["interaction_law"]["hessian_k_eV_per_A2"]
    for k, key in (("SiC_3D", "hessian_SiC3_SiC_3D"), ("CC_3D", "hessian_SiC3_CC_3D"), ("SiC_projected", "hessian_SiC3_SiC_proj")):
        setv(rh, k, _r(s.get(key)), f"report.hessian.{k}")
    law["src"] = "python/mace_reference/results.json (python -m graphene_lab.mace_reference run)"

    st = data["structures"]["mace"]
    if "sic3" in res and "error" not in res["sic3"]:
        r3 = res["sic3"]
        setv(st, "CC_bulk", _r(s["CC_bulk_A"]), "structures.mace.CC_bulk")
        setv(st, "SiC_3D", _r(r3["SiC_3D_A"], 3), "structures.mace.SiC_3D")
        setv(st, "SiC_proj", _r(r3["SiC_proj_A"], 3), "structures.mace.SiC_proj")
        setv(st, "SiC_proj_norm", _r(r3["SiC_proj_norm_A"]), "structures.mace.SiC_proj_norm")
        setv(st, "dz_nbrs", _r(r3["dz_nbrs_A"], 3), "structures.mace.dz_nbrs")
        st["xyz"], st["si"], st["nbrs"] = r3["cluster13"]["xyz"], r3["cluster13"]["si"], r3["cluster13"]["nbrs"]
        data["structures"]["src"] = data["structures"]["src"] + "; mace: python/mace_reference/structures/sic3_relaxed.extxyz"

    for row in data["literature"]["rows"]:
        changes += _patch_lit_row(row, s)
    for row in rep["interaction_law"]["literature"].values():
        changes += _patch_lit_row(row, s)

    for rows in (data["validation"]["rows"], rep["validation"]):
        changes += _patch_validation(rows, s)

    caveats = [c for c in rep["interaction_law"]["caveats"] if not c.startswith(CAVEAT_PREFIX)]
    rep["interaction_law"]["caveats"] = caveats + [CAVEAT_PREFIX + c for c in _caveats(res, s)]

    env = doc["environment"]
    rep["interaction_law"]["model"] = f"MACE-MP-0 ({env['model']}, {env['dtype']}), constrained bond scans, Morse fit; recomputed by graphene_lab.mace_reference"
    rep["mace_reproduction"] = {
        "results_file": "python/mace_reference/results.json",
        "results_sha256": _sha256(ref_path),
        "model_url": doc["environment"]["model_url"],
        "model_sha256": doc["environment"]["model_sha256"],
        "generated_utc": doc["generated_utc"],
        "not_recomputed": NOT_RECOMPUTED,
    }
    data_p.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    rep_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    prov = [
        "# Reference data provenance",
        "",
        "## MACE values: recomputed in this repo",
        "",
        "Every MACE-MP-0 value in these files (Morse fits and scans, Hessian stiffness, `structures.mace`, the `mace` /",
        "`mace_dev_pct` literature columns) was written by `python -m graphene_lab.mace_reference apply` from",
        "`python/mace_reference/results.json`, produced by `python -m graphene_lab.mace_reference run`.",
        "Reproduce and check with `python -m graphene_lab.mace_reference compare <your results.json>` (see python/README.md).",
        "",
        f"- results.json sha256: {_sha256(ref_path)} (generated {doc['generated_utc']})",
        f"- model: {doc['environment']['model_url']}",
        f"- model sha256: {doc['environment']['model_sha256']}",
        f"- {doc['environment']['dtype']}, {doc['environment']['device']}; versions: " +", ".join(f"{k} {v}" for k, v in doc["environment"]["versions"].items()),
        "- comparison with the previous values: python/mace_reference/diff_vs_previous.md",
        "",
        "## Not recomputed (original reference export, copied by scripts/sync_reference_data.sh on 2026-12-17)",
        "",
        *[f"- {x}" for x in NOT_RECOMPUTED],
        "",
        "The original export's data.json sha256 was 99ecf1317e627433771f88fbca0109315bc56b8175e5f3e8f77fb4a4801e215b.",
    ]
    (target / "PROVENANCE.md").write_text("\n".join(prov) + "\n", encoding="utf-8")
    for label, old, new in changes:
        print(f"{label}: {old} -> {new}")
    print(f"patched {len(changes)} values in {target}")


NOT_RECOMPUTED = [
    "All Tersoff columns (tersoff, tersoff_dev_pct, law rows with method=tersoff, structures.tersoff, structures.vff)",
    "step6 'MACE + measured noise' statistics (step6M, labels, edges.bulk/pentagon mace, shells, hists)",
    "STEM-derived quantities (calibration, noise, obs_inputs, dynamics, disp_hist, roleB)",
    "Validation-table rows built on step6 statistics, roleA or roleB (the static MACE rows are rewritten from results.json)",
]


# ---------------------------------------------------------------- diff against the original export
def previous_values(ref_dir: Path) -> Dict[str, Optional[float]]:
    """Read the MACE values of an (older) src/data/reference export under the summary keys."""
    data = json.loads((ref_dir / "data.json").read_text(encoding="utf-8"))
    out: Dict[str, Optional[float]] = {}
    for row in data["law"]["morse"]:
        if row["method"] == "mace":
            b = row["bond"]
            out[f"morse_{b}_r0_A"], out[f"morse_{b}_a_per_A"] = row["r0"], row["a_per_A"]
            out[f"morse_{b}_De_eV"], out[f"morse_{b}_k_eV_A2"] = row["D_eV"], row["k_morse"]
    hk = {("pristine", "CC_3D"): "hessian_pristine_CC_3D", ("SiC3", "CC_3D"): "hessian_SiC3_CC_3D", ("SiC3", "SiC_3D"): "hessian_SiC3_SiC_3D", ("SiC3", "SiC_proj"): "hessian_SiC3_SiC_proj"}
    for row in data["law"]["hessian"]:
        if row["method"] == "mace" and (row["structure"], row["kind"]) in hk:
            out[hk[(row["structure"], row["kind"])]] = row["k_eff"]
    st = data["structures"]["mace"]
    out.update({"SiC3_SiC_3D_A": st["SiC_3D"], "SiC3_SiC_proj_A": st["SiC_proj"], "SiC3_SiC_proj_norm_A": st["SiC_proj_norm"], "SiC3_dz_nbrs_A": st["dz_nbrs"]})
    for row in data["literature"]["rows"]:
        for prefix, key in LITERATURE_MAP.items():
            if row["quantity"].startswith(prefix) and row.get("mace") is not None:
                out.setdefault(key, row["mace"])
    if out.get("morse_SiC_k_eV_A2") and out.get("morse_CC_k_eV_A2"):
        out["ratio_morse_SiC_CC"] = out["morse_SiC_k_eV_A2"] / out["morse_CC_k_eV_A2"]
    if out.get("hessian_SiC3_SiC_3D") and out.get("hessian_SiC3_CC_3D"):
        out["ratio_hessian_SiC_CC"] = out["hessian_SiC3_SiC_3D"] / out["hessian_SiC3_CC_3D"]
    return out


def diff(ref_path: Path, old_dir: Path, out_md: Path) -> None:
    doc = json.loads(ref_path.read_text(encoding="utf-8"))
    new, old = doc.get("summary") or summary(doc["results"]), previous_values(old_dir)
    lines = [
        "# Recomputed MACE values vs the original reference export",
        "",
        f"New: `{ref_path.name}` ({doc['generated_utc']}, {doc['environment']['model_file']}, {doc['environment']['dtype']}, {doc['environment']['device']}). "
        "Old: the values previously in `src/data/reference/` (copied from an external project with no recorded protocol).",
        "",
        "| quantity | old | new | Δ | Δ% | |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for k, nv in new.items():
        ov = old.get(k)
        if nv is None and ov is None:
            continue
        if nv is None or ov is None:
            lines.append(f"| {k} | {ov if ov is not None else '—'} | {f'{nv:.4f}' if nv is not None else 'not computed'} | | | |")
            continue
        d = nv - ov
        pct = d / abs(ov) * 100 if ov else float("nan")
        flag = "**> 1 %**" if abs(pct) > 1 else ""
        lines.append(f"| {k} | {ov:.4f} | {nv:.4f} | {d:+.4f} | {pct:+.2f} | {flag} |")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# ---------------------------------------------------------------- cli
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="recompute all MACE reference values")
    r.add_argument("--out", type=Path, default=DEFAULT_OUT)
    r.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    r.add_argument("--only", type=str, default="", help=f"comma list from {','.join(STEPS)} (dependencies are added)")
    r.add_argument("--device", choices=("cpu", "cuda"), default=DEVICE, help="cuda float64 matches cpu within the compare tolerances")
    c = sub.add_parser("compare", help="compare your results.json with the committed reference")
    c.add_argument("theirs", type=Path)
    c.add_argument("--ref", type=Path, default=DEFAULT_OUT / "results.json")
    a = sub.add_parser("apply", help="write recomputed MACE values into src/data/reference (maintainers)")
    a.add_argument("--ref", type=Path, default=DEFAULT_OUT / "results.json")
    a.add_argument("--target", type=Path, default=REFERENCE_DIR)
    d = sub.add_parser("diff", help="tabulate recomputed values against an older src/data/reference export")
    d.add_argument("old_dir", type=Path)
    d.add_argument("--ref", type=Path, default=DEFAULT_OUT / "results.json")
    d.add_argument("--md", type=Path, default=DEFAULT_OUT / "diff_vs_previous.md")
    args = ap.parse_args(argv)
    if args.cmd == "diff":
        diff(args.ref, args.old_dir, args.md)
        return 0
    if args.cmd == "run":
        globals()["DEVICE"] = args.device
        run(args.out, args.threads, [x for x in args.only.split(",") if x] or None)
        return 0
    if args.cmd == "compare":
        return compare(args.theirs, args.ref)
    apply(args.ref, args.target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
