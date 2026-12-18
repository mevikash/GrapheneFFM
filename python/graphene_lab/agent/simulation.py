"""
Simulation backends for agent-built structures.

Both backends are ASE calculators driven by the same ASE optimizers (FIRE) and integrators
(Langevin NVT), so the only difference between them is the potential energy surface:

* ``mace``      MACE-MP-0 foundation model via ``mace.calculators.mace_mp`` (CUDA when available).
* ``surrogate`` analytical Morse pair potential, used only when MACE is unavailable. Every result
                it produces is tagged ``backend="surrogate"`` together with SURROGATE_DESCRIPTION.
"""

from __future__ import annotations

import inspect
import os
import time
import warnings
from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ..reference_data import load_reference_data
from .structures import BuiltStructure, ParameterRejected, require_choice, require_int, require_number, require_text

try:
    from ase import Atoms, units
    from ase.calculators.calculator import Calculator, all_changes
    from ase.constraints import FixAtoms, FixCartesian
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
    from ase.optimize import BFGS, FIRE

    HAS_ASE = True
except ImportError:  # pragma: no cover - exercised only without ASE
    HAS_ASE = False
    Calculator = object  # type: ignore
    all_changes = []  # type: ignore

MACE_MODELS = ("small", "medium", "large", "medium-mpa-0")
SIM_BOUNDS = {
    "fmax_eV_A": (0.005, 0.5),
    "max_steps": (5, 3000),
    "temperature_K": (10.0, 3000.0),
    "md_steps": (20, 50000),
    "timestep_fs": (0.1, 2.0),
    "friction_per_fs": (0.001, 0.2),
    "sample_every": (1, 500),
    "xy_restraint_k_eV_A2": (0.1, 100.0),
}
BOND_3D_A = {(0, 0): 1.75, (0, 1): 2.15, (1, 1): 2.60}
NONBOND_SEARCH_A = {(0, 0): 2.6, (0, 1): 3.0, (1, 1): 3.2}
PAIR_NAMES = {(0, 0): "C-C", (0, 1): "Si-C", (1, 1): "Si-Si"}
PAIR_KEYS = {"C-C": (0, 0), "Si-C": (0, 1), "Si-Si": (1, 1)}

_SURR_SWITCH = {(0, 0): (1.66, 2.02), (0, 1): (2.08, 2.56), (1, 1): (2.65, 3.05)}


def _surrogate_pair_table() -> Dict[Tuple[int, int], Tuple[float, float, float, float, float]]:
    law = load_reference_data()["mace"]
    cc, sic = law["CC"], law["SiC"]
    return {
        (0, 0): (cc["r0"], cc["De"], cc["a"], *_SURR_SWITCH[(0, 0)]),
        (0, 1): (sic["r0"], sic["De"], sic["a"], *_SURR_SWITCH[(0, 1)]),
        (1, 1): (2.35, 3.12, 1.48, *_SURR_SWITCH[(1, 1)]),
    }


def surrogate_description() -> str:
    t = _surrogate_pair_table()
    cc, sic, sisi = t[(0, 0)], t[(0, 1)], t[(1, 1)]
    return (
        "SURROGATE, NOT MACE. Analytical Morse pair potential E = sum_ij f_c(r_ij) De[(1-exp(-a(r_ij-r0)))^2 - 1] "
        "with a quintic smooth cutoff and no angular or many-body terms. "
        f"C-C (r0={cc[0]:.4f} A, De={cc[1]:.3f} eV, a={cc[2]:.4f} 1/A) and Si-C (r0={sic[0]:.4f} A, De={sic[1]:.3f} eV, a={sic[2]:.4f} 1/A) "
        "are Morse fits to MACE-MP-0 (medium) constrained bond scans from the reference runs in src/data/reference/; "
        "De is a short-scan fit parameter, not a dissociation energy. "
        f"Si-Si (r0={sisi[0]} A, De={sisi[1]} eV, a={sisi[2]} 1/A) is hand-set with no MACE or DFT fit. "
        "It reproduces MACE only near each bond minimum and cannot describe bond breaking, angular stiffness or charge transfer; "
        "treat its outputs as qualitative geometry only."
    )


SURROGATE_MODEL_NAME = "Morse pair surrogate (C-C/Si-C fitted to MACE-MP-0 bond scans)"


class MorseSurrogateCalculator(Calculator):  # type: ignore[misc]
    implemented_properties = ["energy", "forces"]

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.table = _surrogate_pair_table()

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):  # type: ignore[override]
        super().calculate(atoms, properties, system_changes)
        pos = self.atoms.get_positions()
        z = self.atoms.get_atomic_numbers()
        sp = (z == 14).astype(np.int64)
        n = len(pos)
        diff = pos[None, :, :] - pos[:, None, :]
        r = np.linalg.norm(diff, axis=2)
        iu, ju = np.triu_indices(n, 1)
        rij = r[iu, ju]
        key = sp[iu] + sp[ju]
        r0 = np.empty_like(rij)
        de = np.empty_like(rij)
        a = np.empty_like(rij)
        ron = np.empty_like(rij)
        rc = np.empty_like(rij)
        for k, pair in ((0, (0, 0)), (1, (0, 1)), (2, (1, 1))):
            m = key == k
            r0[m], de[m], a[m], ron[m], rc[m] = self.table[pair]
        act = (rij < rc) & (rij > 0.3)
        iu, ju, rij, r0, de, a, ron, rc = (x[act] for x in (iu, ju, rij, r0, de, a, ron, rc))
        ex = np.exp(-a * (rij - r0))
        u = de * ((1.0 - ex) ** 2 - 1.0)
        du = 2.0 * de * a * (1.0 - ex) * ex
        width = np.maximum(0.12, rc - ron)
        t = np.clip((rij - ron) / width, 0.0, 1.0)
        f = 1.0 - 10.0 * t**3 + 15.0 * t**4 - 6.0 * t**5
        df = (-30.0 * t**2 + 60.0 * t**3 - 30.0 * t**4) / width
        df[(rij <= ron)] = 0.0
        energy = float(np.sum(u * f))
        dEdr = du * f + u * df
        unit = diff[iu, ju] / rij[:, None]
        fpair = dEdr[:, None] * unit
        forces = np.zeros((n, 3))
        np.add.at(forces, iu, fpair)
        np.add.at(forces, ju, -fpair)
        self.results["energy"] = energy
        self.results["forces"] = forces


class XYSpring:
    """Harmonic restraint on (x, y) only, letting z relax freely."""

    def __init__(self, indices: List[int], anchors_xy: np.ndarray, k: float) -> None:
        self.index = np.asarray(indices, dtype=int)
        self.anchors = np.asarray(anchors_xy, dtype=float)
        self.k = float(k)

    def adjust_positions(self, atoms, new):  # noqa: D401
        return None

    def adjust_forces(self, atoms, forces):
        dxy = atoms.positions[self.index, :2] - self.anchors
        forces[self.index, :2] -= self.k * dxy

    def adjust_potential_energy(self, atoms):
        dxy = atoms.positions[self.index, :2] - self.anchors
        return 0.5 * self.k * float(np.sum(dxy * dxy))

    def get_removed_dof(self, atoms):
        return 0

    def index_shuffle(self, atoms, ind):
        raise NotImplementedError

    def todict(self):
        return {"name": "XYSpring", "kwargs": {"indices": self.index.tolist(), "k": self.k}}


@lru_cache(maxsize=1)
def mace_status() -> Dict[str, Any]:
    info: Dict[str, Any] = {"ase": HAS_ASE, "mace": False, "torch": None, "cuda": False, "device": "cpu", "error": None}
    try:
        import torch  # type: ignore

        info["torch"] = torch.__version__
        info["cuda"] = bool(torch.cuda.is_available())
        if info["cuda"]:
            info["device"] = "cuda"
            info["gpu"] = torch.cuda.get_device_name(0)
        from mace.calculators import mace_mp  # type: ignore  # noqa: F401

        info["mace"] = True
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def active_backend() -> str:
    choice = os.environ.get("GRAPHENE_SIM_BACKEND", "auto").strip().lower()
    st = mace_status()
    if choice == "surrogate":
        return "surrogate"
    if choice == "mace":
        if not st["mace"]:
            raise RuntimeError(f"GRAPHENE_SIM_BACKEND=mace but MACE is unavailable: {st['error']}")
        return "mace"
    return "mace" if st["mace"] else "surrogate"


@lru_cache(maxsize=4)
def _mace_calc(model: str, device: str, dtype: str):
    from mace.calculators import mace_mp  # type: ignore

    return mace_mp(model=model, device=device, default_dtype=dtype, dispersion=False)


def _make_calc(backend: str, model: str):
    if backend == "mace":
        st = mace_status()
        # float64 everywhere by default: float32 on CUDA is not run-to-run reproducible (MACE_DTYPE=float32 opts in for speed)
        dtype = os.environ.get("MACE_DTYPE", "float64")
        return _mace_calc(model, st["device"], dtype), f"MACE-MP-0 ({model}, {st['device']}, {dtype})"
    return MorseSurrogateCalculator(), SURROGATE_MODEL_NAME


def _atoms_for(struct: BuiltStructure, positions: Optional[np.ndarray] = None) -> "Atoms":
    nums = [14 if s == 1 else 6 for s in struct.species]
    pos = struct.positions if positions is None else positions
    atoms = Atoms(numbers=nums, positions=pos.copy(), cell=struct.cell, pbc=False)
    cons = []
    core = [k for k, r in enumerate(struct.roles) if r != "buffer"]
    buf = [k for k, r in enumerate(struct.roles) if r == "buffer"]
    xy_mode = struct.params["core_xy_mode"]
    if core and xy_mode == "fixed":
        cons.append(FixCartesian(core, mask=(True, True, False)))
    elif core and xy_mode == "restrained":
        cons.append(XYSpring(core, struct.positions[core, :2], struct.params.get("xy_restraint_k_eV_A2", 5.0)))
    if buf:
        if struct.params["buffer_mode"] == "fixed":
            cons.append(FixAtoms(indices=buf))
        elif struct.params["buffer_mode"] == "z_only":
            cons.append(FixCartesian(buf, mask=(True, True, False)))
    atoms.set_constraint(cons)
    return atoms


def _pair_key(a: int, b: int) -> Tuple[int, int]:
    return (min(a, b), max(a, b))


def analyse_geometry(struct: BuiltStructure, pos: np.ndarray) -> Dict[str, Any]:
    """Post-process a relaxed geometry. All values are computed from simulator positions."""
    sp = np.array(struct.species)
    roles = struct.roles
    buf_z = pos[[k for k, r in enumerate(roles) if r == "buffer"], 2]
    plane_z = float(np.median(buf_z)) if buf_z.size else float(np.median(pos[:, 2]))
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    sic_r0 = load_reference_data()["mace"]["SiC"]["r0"]

    si_sites: List[Dict[str, Any]] = []
    for k in np.nonzero(sp == 1)[0].tolist():
        if roles[k] == "buffer":
            continue
        bonds = []
        for j in np.argsort(d[k]).tolist():
            if j == k:
                continue
            key = _pair_key(sp[k], sp[j])
            if d[k, j] > NONBOND_SEARCH_A[key]:
                if d[k, j] > 3.2:
                    break
                continue
            r3 = float(d[k, j])
            r2 = float(np.linalg.norm(pos[k, :2] - pos[j, :2]))
            r_ref = 2.35 if sp[j] == 1 else sic_r0
            bo = float(np.exp(-(r3 - r_ref) / 0.34))
            bonds.append({
                "neighbor_atom_idx": int(struct.indices[j]),
                "species": "Si" if sp[j] == 1 else "C",
                "r_3D_A": round(r3, 4),
                "r_2D_A": round(r2, 4),
                "dz_A": round(float(pos[j, 2] - pos[k, 2]), 4),
                "bonded_3D": bool(r3 <= BOND_3D_A[key]),
                "bond_order_proxy": round(bo, 4),
            })
        nb_c = [b for b in bonds if b["species"] == "C" and b["bonded_3D"]]
        nb_si = [b for b in bonds if b["species"] == "Si" and b["bonded_3D"]]
        local = [pos[np.where(np.array(struct.indices) == b["neighbor_atom_idx"])[0][0], 2] for b in nb_c]
        local_plane = float(np.mean(local)) if local else plane_z
        si_sites.append({
            "atom_idx": int(struct.indices[k]),
            "role": roles[k],
            "height_above_buffer_plane_A": round(float(pos[k, 2] - plane_z), 4),
            "height_above_bonded_C_A": round(float(pos[k, 2] - local_plane), 4),
            "n_C_bonded_3D": len(nb_c),
            "n_Si_bonded_3D": len(nb_si),
            "mean_SiC_bond_3D_A": round(float(np.mean([b["r_3D_A"] for b in nb_c])), 4) if nb_c else None,
            "bonds": bonds[:8],
        })

    core = [k for k, r in enumerate(roles) if r != "buffer"]
    cc_core = []
    for a_i in core:
        if sp[a_i] != 0:
            continue
        for b_i in range(len(sp)):
            if b_i <= a_i or sp[b_i] != 0:
                continue
            if d[a_i, b_i] <= BOND_3D_A[(0, 0)]:
                cc_core.append(float(d[a_i, b_i]))
    core_z = pos[core, 2] - plane_z if core else np.zeros(0)
    coord_core: Dict[str, int] = {}
    for a_i in core:
        cnt = int(sum(1 for b_i in range(len(sp)) if b_i != a_i and d[a_i, b_i] <= BOND_3D_A[_pair_key(sp[a_i], sp[b_i])]))
        coord_core[str(cnt)] = coord_core.get(str(cnt), 0) + 1
    return {
        "buffer_plane_z_A": round(plane_z - struct.cell[2] / 2.0, 4),
        "core_out_of_plane_rms_A": round(float(np.sqrt(np.mean(core_z**2))), 4) if core_z.size else None,
        "core_out_of_plane_max_A": round(float(np.max(np.abs(core_z))), 4) if core_z.size else None,
        "core_CC_bond_3D_mean_A": round(float(np.mean(cc_core)), 4) if cc_core else None,
        "core_CC_bond_3D_std_A": round(float(np.std(cc_core)), 4) if cc_core else None,
        "core_CC_bond_3D_min_A": round(float(np.min(cc_core)), 4) if cc_core else None,
        "core_CC_bond_3D_max_A": round(float(np.max(cc_core)), 4) if cc_core else None,
        "core_coordination_3D_hist": dict(sorted(coord_core.items(), key=lambda kv: int(kv[0]))),
        "si_sites": si_sites,
        "bond_definition_3D_A": {PAIR_NAMES[k]: v for k, v in BOND_3D_A.items()},
    }


def validate_relax_args(args: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "model": require_choice("model", args.get("model", "medium"), MACE_MODELS),
        "fmax_eV_A": require_number("fmax_eV_A", args.get("fmax_eV_A", 0.02), *SIM_BOUNDS["fmax_eV_A"]),
        "max_steps": require_int("max_steps", args.get("max_steps", 300), *SIM_BOUNDS["max_steps"]),
        "optimizer": require_choice("optimizer", args.get("optimizer", "FIRE"), ("FIRE", "BFGS")),
        "rationale": require_text("rationale", args.get("rationale")),
    }


def validate_md_args(args: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "model": require_choice("model", args.get("model", "medium"), MACE_MODELS),
        "temperature_K": require_number("temperature_K", args.get("temperature_K"), *SIM_BOUNDS["temperature_K"]),
        "steps": require_int("steps", args.get("steps"), *SIM_BOUNDS["md_steps"]),
        "timestep_fs": require_number("timestep_fs", args.get("timestep_fs", 0.5), *SIM_BOUNDS["timestep_fs"]),
        "friction_per_fs": require_number("friction_per_fs", args.get("friction_per_fs", 0.02), *SIM_BOUNDS["friction_per_fs"]),
        "sample_every": require_int("sample_every", args.get("sample_every", 5), *SIM_BOUNDS["sample_every"]),
        "seed": require_int("seed", args.get("seed", 7), 0, 2**31 - 1),
        "rationale": require_text("rationale", args.get("rationale")),
    }


ProgressFn = Optional[Callable[[Dict[str, Any]], None]]


def run_relax(
    struct: BuiltStructure,
    p: Dict[str, Any],
    backend: str,
    progress: ProgressFn = None,
    cancel: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    if not HAS_ASE:
        raise RuntimeError("ASE is required for simulations (pip install ase).")
    calc, model_label = _make_calc(backend, p["model"])
    atoms = _atoms_for(struct)
    atoms.calc = calc
    t0 = time.time()
    e0 = float(atoms.get_potential_energy())
    opt_cls = FIRE if p["optimizer"] == "FIRE" else BFGS
    opt = opt_cls(atoms, logfile=None)
    traj: List[Dict[str, float]] = []

    def _obs() -> None:
        f = atoms.get_forces()
        fmax = float(np.sqrt((f**2).sum(axis=1)).max()) if len(f) else 0.0
        rec = {"step": int(opt.nsteps), "energy_eV": float(atoms.get_potential_energy()), "fmax_eV_A": fmax}
        traj.append(rec)
        if progress and opt.nsteps % 10 == 0:
            progress({"phase": "relax", **rec})
        if cancel and cancel():
            raise KeyboardInterrupt("cancelled")

    opt.attach(_obs, interval=1)
    converged = bool(opt.run(fmax=p["fmax_eV_A"], steps=p["max_steps"]))
    pos = atoms.get_positions()
    f = atoms.get_forces()
    e1 = float(atoms.get_potential_energy())
    geom = analyse_geometry(struct, pos)
    outputs = {
        "converged": converged,
        "steps_taken": int(opt.nsteps),
        "initial_energy_eV": round(e0, 6),
        "final_energy_eV": round(e1, 6),
        "energy_change_eV": round(e1 - e0, 6),
        "final_fmax_eV_A": round(float(np.sqrt((f**2).sum(axis=1)).max()) if len(f) else 0.0, 6),
        "n_atoms": struct.n_atoms,
        "wall_time_s": round(time.time() - t0, 3),
        **geom,
    }
    arrays = {
        "relaxed_z_A": [round(float(z - struct.cell[2] / 2.0), 5) for z in pos[:, 2]],
        "relaxed_xy_shift_A": [round(float(np.linalg.norm(pos[k, :2] - struct.positions[k, :2])), 5) for k in range(len(pos))],
        "energy_trace": traj[:: max(1, len(traj) // 200)],
        "positions_A": np.round(pos, 5).tolist(),
    }
    return {"model_label": model_label, "outputs": outputs, "arrays": arrays}


def run_md(
    struct: BuiltStructure,
    p: Dict[str, Any],
    backend: str,
    start_positions: Optional[np.ndarray],
    progress: ProgressFn = None,
    cancel: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    if not HAS_ASE:
        raise RuntimeError("ASE is required for simulations (pip install ase).")
    calc, model_label = _make_calc(backend, p["model"])
    atoms = _atoms_for(struct, start_positions)
    atoms.calc = calc
    rng = np.random.default_rng(p["seed"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        MaxwellBoltzmannDistribution(atoms, temperature_K=p["temperature_K"], rng=rng)
    Stationary(atoms)
    lkw: Dict[str, Any] = {}
    if "fixcm" in inspect.signature(Langevin.__init__).parameters:
        lkw["fixcm"] = False
    dyn = Langevin(
        atoms,
        timestep=p["timestep_fs"] * units.fs,
        temperature_K=p["temperature_K"],
        friction=p["friction_per_fs"] / units.fs,
        rng=rng,
        **lkw,
    )
    sp = np.array(struct.species)
    pos0 = atoms.get_positions()
    d0 = np.linalg.norm(pos0[:, None, :] - pos0[None, :, :], axis=2)
    core = [k for k, r in enumerate(struct.roles) if r != "buffer"]
    tracked: List[Tuple[int, int, str]] = []
    for a_i in core:
        for b_i in range(len(sp)):
            if b_i == a_i or (b_i in core and b_i < a_i):
                continue
            key = _pair_key(sp[a_i], sp[b_i])
            if d0[a_i, b_i] <= NONBOND_SEARCH_A[key]:
                tracked.append((a_i, b_i, PAIR_NAMES[key]))
    tracked_idx = np.array([(a, b) for a, b, _ in tracked], dtype=int).reshape(-1, 2)
    samples: List[np.ndarray] = []
    temps: List[float] = []
    epots: List[float] = []
    si_core = [k for k in core if sp[k] == 1]
    si_z: List[List[float]] = []
    t0 = time.time()

    def _obs() -> None:
        pos = atoms.get_positions()
        if tracked_idx.size:
            samples.append(np.linalg.norm(pos[tracked_idx[:, 0]] - pos[tracked_idx[:, 1]], axis=1))
        temps.append(float(atoms.get_temperature()))
        epots.append(float(atoms.get_potential_energy()))
        si_z.append([float(pos[k, 2]) for k in si_core])
        if progress and len(temps) % 10 == 0:
            progress({"phase": "md", "step": int(dyn.nsteps), "temperature_K": temps[-1]})
        if cancel and cancel():
            raise KeyboardInterrupt("cancelled")

    dyn.attach(_obs, interval=p["sample_every"])
    dyn.run(p["steps"])
    S = np.array(samples) if samples else np.zeros((0, len(tracked)))
    n_eq = S.shape[0] // 5
    S_eq = S[n_eq:] if S.shape[0] > 4 else S

    pair_stats: Dict[str, Dict[str, Any]] = {}
    per_pair: List[Dict[str, Any]] = []
    for col, (a_i, b_i, name) in enumerate(tracked):
        series = S_eq[:, col] if S_eq.size else np.array([d0[a_i, b_i]])
        mu, sd = float(series.mean()), float(series.std())
        bonded = bool(d0[a_i, b_i] <= BOND_3D_A[PAIR_KEYS[name]])
        per_pair.append({
            "atom_i": int(struct.indices[a_i]),
            "atom_j": int(struct.indices[b_i]),
            "pair": name,
            "bonded_at_start": bonded,
            "start_r_A": round(float(d0[a_i, b_i]), 4),
            "mean_r_A": round(mu, 4),
            "std_r_A": round(sd, 4),
            "min_r_A": round(float(series.min()), 4),
            "max_r_A": round(float(series.max()), 4),
        })
    for name in ("C-C", "Si-C", "Si-Si"):
        b = [q for q in per_pair if q["pair"] == name and q["bonded_at_start"]]
        nb = [q for q in per_pair if q["pair"] == name and not q["bonded_at_start"]]
        if not b and not nb:
            continue
        pair_stats[name] = {
            "n_bonded_pairs": len(b),
            "n_nonbonded_pairs_tracked": len(nb),
            "bonded_mean_r_A": round(float(np.mean([q["mean_r_A"] for q in b])), 4) if b else None,
            "bonded_max_mu_plus_3sigma_A": round(max(q["mean_r_A"] + 3 * q["std_r_A"] for q in b), 4) if b else None,
            "nonbonded_min_mu_minus_3sigma_A": round(min(q["mean_r_A"] - 3 * q["std_r_A"] for q in nb), 4) if nb else None,
        }
    temps_eq = temps[len(temps) // 5 :] if len(temps) > 4 else temps
    si_z_arr = np.array(si_z) if si_z else np.zeros((0, 0))
    si_dyn = []
    plane = float(np.median(pos0[[k for k, r in enumerate(struct.roles) if r == "buffer"], 2])) if "buffer" in struct.roles else float(np.median(pos0[:, 2]))
    for c, k in enumerate(si_core):
        col = si_z_arr[len(si_z_arr) // 5 :, c] if si_z_arr.size else np.array([pos0[k, 2]])
        si_dyn.append({
            "atom_idx": int(struct.indices[k]),
            "mean_height_above_buffer_plane_A": round(float(col.mean() - plane), 4),
            "std_height_A": round(float(col.std()), 4),
        })
    outputs = {
        "n_atoms": struct.n_atoms,
        "steps": int(dyn.nsteps),
        "simulated_time_fs": round(dyn.nsteps * p["timestep_fs"], 3),
        "samples_used": int(S_eq.shape[0]),
        "equilibration_discarded_samples": int(n_eq),
        "mean_temperature_K": round(float(np.mean(temps_eq)), 2) if temps_eq else None,
        "std_temperature_K": round(float(np.std(temps_eq)), 2) if temps_eq else None,
        "mean_potential_energy_eV": round(float(np.mean(epots[len(epots) // 5 :])), 6) if epots else None,
        "pair_stats": pair_stats,
        "si_dynamics": si_dyn,
        "wall_time_s": round(time.time() - t0, 3),
    }
    per_pair.sort(key=lambda q: (q["pair"], q["atom_i"], q["start_r_A"]))
    arrays = {
        "tracked_pairs": per_pair[:400],
        "temperature_trace_K": [round(t, 2) for t in temps[:: max(1, len(temps) // 300)]],
    }
    return {"model_label": model_label, "outputs": outputs, "arrays": arrays}


@lru_cache(maxsize=1)
def _package_versions() -> Dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for pkg in ("torch", "mace-torch", "e3nn", "ase", "numpy"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = "missing"
    return out


def describe_backend(backend: str) -> Dict[str, Any]:
    st = mace_status()
    if backend == "mace":
        return {
            "backend": "mace",
            "description": "MACE-MP-0 universal machine-learned interatomic potential (Batatia et al.), evaluated through ASE.",
            "device": st["device"],
            "gpu": st.get("gpu"),
            "dtype": os.environ.get("MACE_DTYPE", "float64"),
            "versions": _package_versions(),
        }
    return {"backend": "surrogate", "description": surrogate_description(), "fallback_reason": st["error"] or "forced by GRAPHENE_SIM_BACKEND"}


__all__ = [
    "ParameterRejected",
    "SURROGATE_MODEL_NAME",
    "MorseSurrogateCalculator",
    "active_backend",
    "analyse_geometry",
    "describe_backend",
    "mace_status",
    "run_md",
    "run_relax",
    "surrogate_description",
    "validate_md_args",
    "validate_relax_args",
]
