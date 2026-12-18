"""
Agent-defined ROIs and the exact atomic structures sent to the simulator.

An ROI is a core rectangle on the frame. ``build_structure`` adds an agent-chosen buffer width
around the core and selects exactly the atoms inside core ∪ buffer. The resulting atom indices
are what the UI draws and what MACE receives. Every parameter is validated and out-of-range
values are rejected (never clamped) so the agent must retry with valid values.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np

from .perception import FrameGeometry


class ParameterRejected(ValueError):
    """Raised when an agent-supplied parameter is outside its allowed range."""

    def __init__(self, param: str, value: Any, allowed: str) -> None:
        super().__init__(f"{param}={value!r} rejected; allowed {allowed}")
        self.param = param
        self.value = value
        self.allowed = allowed

    def as_dict(self) -> Dict[str, Any]:
        return {"param": self.param, "value": self.value, "allowed": self.allowed}


PARAM_BOUNDS: Dict[str, tuple] = {
    "roi_side_A": (3.0, 40.0),
    "buffer_width_A": (2.0, 12.0),
    "z_seed_A": (-2.0, 2.0),
    "vacuum_A": (8.0, 30.0),
    "max_atoms": (8, 600),
}
XY_MODES = ("fixed", "restrained", "free")
BUFFER_MODES = ("fixed", "z_only", "free")


def require_number(name: str, value: Any, lo: float, hi: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ParameterRejected(name, value, f"a number in [{lo}, {hi}]") from None
    if not np.isfinite(v) or v < lo or v > hi:
        raise ParameterRejected(name, value, f"[{lo}, {hi}]")
    return v


def require_int(name: str, value: Any, lo: int, hi: int) -> int:
    v = require_number(name, value, lo, hi)
    if abs(v - round(v)) > 1e-9:
        raise ParameterRejected(name, value, f"an integer in [{lo}, {hi}]")
    return int(round(v))


def require_choice(name: str, value: Any, choices: tuple) -> str:
    if value not in choices:
        raise ParameterRejected(name, value, f"one of {list(choices)}")
    return str(value)


def require_text(name: str, value: Any, min_len: int = 8, max_len: int = 1200) -> str:
    if not isinstance(value, str) or len(value.strip()) < min_len:
        raise ParameterRejected(name, value, f"a non-empty explanation of at least {min_len} characters")
    return value.strip()[:max_len]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Roi:
    roi_id: str
    frame_idx: int
    x_min_A: float
    y_min_A: float
    x_max_A: float
    y_max_A: float
    target_kind: str
    label: str
    rationale: str
    priority: int
    anchor_si_idx: Optional[int]
    core_indices: List[int]
    created_at: str = field(default_factory=_now)
    status: str = "proposed"

    def as_dict(self, geo: Optional[FrameGeometry] = None) -> Dict[str, Any]:
        d = {
            "roi_id": self.roi_id,
            "frame_idx": self.frame_idx,
            "bounds_A": [self.x_min_A, self.y_min_A, self.x_max_A, self.y_max_A],
            "target_kind": self.target_kind,
            "label": self.label,
            "rationale": self.rationale,
            "priority": self.priority,
            "anchor_si_idx": self.anchor_si_idx,
            "core_atom_count": len(self.core_indices),
            "status": self.status,
            "created_at": self.created_at,
        }
        if geo is not None:
            d["core_Si_indices"] = [i for i in self.core_indices if geo.species[i] == 1]
        return d


@dataclass
class BuiltStructure:
    structure_id: str
    roi_id: str
    frame_idx: int
    params: Dict[str, Any]
    indices: List[int]
    roles: List[str]
    species: List[int]
    positions: np.ndarray
    cell: List[float]
    outer_bounds_A: List[float]
    origin_A: List[float]
    rationale: str
    structure_hash: str
    created_at: str = field(default_factory=_now)

    @property
    def n_atoms(self) -> int:
        return len(self.indices)

    def summary(self) -> Dict[str, Any]:
        roles = {r: self.roles.count(r) for r in sorted(set(self.roles))}
        return {
            "structure_id": self.structure_id,
            "roi_id": self.roi_id,
            "n_atoms": self.n_atoms,
            "n_Si": int(sum(1 for s in self.species if s == 1)),
            "n_C": int(sum(1 for s in self.species if s == 0)),
            "role_counts": roles,
            "outer_bounds_A": self.outer_bounds_A,
            "cell_A": self.cell,
            "params": self.params,
            "structure_hash": self.structure_hash,
        }

    def ui_payload(self) -> Dict[str, Any]:
        return {
            **self.summary(),
            "frame_idx": self.frame_idx,
            "atom_indices": self.indices,
            "roles": self.roles,
            "z_seed_A": [round(float(z), 4) for z in self.positions[:, 2] - self.cell[2] / 2.0],
        }


def make_roi(
    geo: FrameGeometry,
    roi_id: str,
    x_min_A: Any,
    y_min_A: Any,
    x_max_A: Any,
    y_max_A: Any,
    target_kind: Any,
    label: Any,
    rationale: Any,
    priority: Any,
) -> Roi:
    lo, hi = PARAM_BOUNDS["roi_side_A"]
    fov = geo.fov_A
    x0 = require_number("x_min_A", x_min_A, 0.0, fov)
    y0 = require_number("y_min_A", y_min_A, 0.0, fov)
    x1 = require_number("x_max_A", x_max_A, 0.0, fov)
    y1 = require_number("y_max_A", y_max_A, 0.0, fov)
    if x1 - x0 < lo or x1 - x0 > hi:
        raise ParameterRejected("x_max_A - x_min_A", round(x1 - x0, 3), f"[{lo}, {hi}] A")
    if y1 - y0 < lo or y1 - y0 > hi:
        raise ParameterRejected("y_max_A - y_min_A", round(y1 - y0, 3), f"[{lo}, {hi}] A")
    kind = require_choice("target_kind", target_kind, ("si_site", "carbon_region", "mixed"))
    pri = require_int("priority", priority, 1, 5)
    why = require_text("rationale", rationale)
    lab = str(label or roi_id)[:120]
    core = geo.indices_in_rect(x0, y0, x1, y1).tolist()
    if not core:
        raise ParameterRejected("bounds", [x0, y0, x1, y1], "a rectangle containing at least one atom")
    si_core = [i for i in core if geo.species[i] == 1]
    anchor: Optional[int] = None
    if si_core:
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        anchor = min(si_core, key=lambda i: (geo.xy[i, 0] - cx) ** 2 + (geo.xy[i, 1] - cy) ** 2)
    if kind == "si_site" and anchor is None:
        raise ParameterRejected("target_kind", kind, "'si_site' only when the rectangle contains a Si atom")
    return Roi(
        roi_id=roi_id,
        frame_idx=geo.frame_idx,
        x_min_A=round(x0, 3),
        y_min_A=round(y0, 3),
        x_max_A=round(x1, 3),
        y_max_A=round(y1, 3),
        target_kind=kind,
        label=lab,
        rationale=why,
        priority=pri,
        anchor_si_idx=anchor,
        core_indices=core,
    )


def build_structure(
    geo: FrameGeometry,
    roi: Roi,
    structure_id: str,
    buffer_width_A: Any,
    z_seed_default_A: Any,
    z_seed_overrides: Optional[List[Dict[str, Any]]],
    vacuum_A: Any,
    core_xy_mode: Any,
    buffer_mode: Any,
    rationale: Any,
    max_atoms: int,
) -> BuiltStructure:
    bw = require_number("buffer_width_A", buffer_width_A, *PARAM_BOUNDS["buffer_width_A"])
    z0 = require_number("z_seed_default_A", z_seed_default_A, *PARAM_BOUNDS["z_seed_A"])
    vac = require_number("vacuum_A", vacuum_A, *PARAM_BOUNDS["vacuum_A"])
    xy_mode = require_choice("core_xy_mode", core_xy_mode, XY_MODES)
    buf_mode = require_choice("buffer_mode", buffer_mode, BUFFER_MODES)
    why = require_text("rationale", rationale)

    overrides: Dict[int, float] = {}
    for k, ov in enumerate(z_seed_overrides or []):
        if not isinstance(ov, dict):
            raise ParameterRejected(f"z_seed_overrides[{k}]", ov, "an object {atom_idx, z_A}")
        idx = require_int(f"z_seed_overrides[{k}].atom_idx", ov.get("atom_idx"), 0, geo.n - 1)
        overrides[idx] = require_number(f"z_seed_overrides[{k}].z_A", ov.get("z_A"), *PARAM_BOUNDS["z_seed_A"])

    ox0, oy0 = max(0.0, roi.x_min_A - bw), max(0.0, roi.y_min_A - bw)
    ox1, oy1 = min(geo.fov_A, roi.x_max_A + bw), min(geo.fov_A, roi.y_max_A + bw)
    sel = geo.indices_in_rect(ox0, oy0, ox1, oy1).tolist()
    if len(sel) > max_atoms:
        raise ParameterRejected(
            "buffer_width_A",
            bw,
            f"a value that keeps the structure at or below {max_atoms} atoms (this choice gives {len(sel)}); shrink the ROI or buffer",
        )
    if len(sel) < 8:
        raise ParameterRejected("buffer_width_A", bw, "a value giving at least 8 atoms")
    for idx in overrides:
        if idx not in sel:
            raise ParameterRejected("z_seed_overrides.atom_idx", idx, "an atom index inside the built structure")

    core_set = set(roi.core_indices)
    roles = ["core" if i in core_set else "buffer" for i in sel]
    if roi.anchor_si_idx is not None and roi.anchor_si_idx in sel:
        roles[sel.index(roi.anchor_si_idx)] = "anchor_si"

    span_x, span_y = ox1 - ox0, oy1 - oy0
    pad = 6.0
    cell = [round(span_x + pad, 4), round(span_y + pad, 4), round(vac, 4)]
    zc = vac / 2.0
    pos = np.zeros((len(sel), 3))
    sp: List[int] = []
    for k, i in enumerate(sel):
        pos[k, 0] = geo.xy[i, 0] - ox0 + pad / 2.0
        pos[k, 1] = geo.xy[i, 1] - oy0 + pad / 2.0
        z = overrides.get(i, z0 if geo.species[i] == 1 and roles[k] != "buffer" else 0.0)
        pos[k, 2] = zc + z
        sp.append(int(geo.species[i]))

    params = {
        "buffer_width_A": round(bw, 4),
        "z_seed_default_A": round(z0, 4),
        "z_seed_overrides": [{"atom_idx": i, "z_A": round(z, 4)} for i, z in sorted(overrides.items())],
        "vacuum_A": round(vac, 4),
        "core_xy_mode": xy_mode,
        "buffer_mode": buf_mode,
        "pbc": [False, False, False],
    }
    canon = json.dumps(
        {"idx": sel, "sp": sp, "pos": np.round(pos, 5).tolist(), "cell": cell, "params": params},
        sort_keys=True,
        separators=(",", ":"),
    )
    return BuiltStructure(
        structure_id=structure_id,
        roi_id=roi.roi_id,
        frame_idx=roi.frame_idx,
        params=params,
        indices=sel,
        roles=roles,
        species=sp,
        positions=pos,
        cell=cell,
        outer_bounds_A=[round(ox0, 3), round(oy0, 3), round(ox1, 3), round(oy1, 3)],
        origin_A=[round(ox0 - pad / 2.0, 4), round(oy0 - pad / 2.0, 4)],
        rationale=why,
        structure_hash=hashlib.sha256(canon.encode("utf-8")).hexdigest(),
    )
