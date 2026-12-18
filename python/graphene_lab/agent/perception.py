"""
Raw geometric perception of one HAADF-STEM frame for the agent.

Everything here is derived only from the 2D atomic-column coordinates, the Si/C labels and
(optionally) the HAADF intensity sampled at each column. No heuristic "oddity" labels or
environment classes are produced: the agent decides what is ambiguous.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# 2D projected bond cutoffs (Å) used to build the observed bond graph.
BOND_CUT_2D: Dict[Tuple[int, int], float] = {(0, 0): 1.85, (0, 1): 2.25, (1, 1): 2.75}
MAX_RING = 9
VOID_CLEARANCE_A = 2.6
VOID_GRID_A = 0.5
EDGE_MARGIN_A = 3.0


def pair_cut(s1: int, s2: int) -> float:
    return BOND_CUT_2D[(min(s1, s2), max(s1, s2))]


def _r(v: float, nd: int = 3) -> float:
    return float(round(float(v), nd))


class FrameGeometry:
    """Neighbour lists, bond graph, ring perception and void map for one frame."""

    def __init__(
        self,
        xy_A: np.ndarray,
        species: np.ndarray,
        fov_A: float,
        angstrom_per_px: float,
        frame_idx: int = 0,
        intensity: Optional[np.ndarray] = None,
    ) -> None:
        self.xy = np.asarray(xy_A, dtype=np.float64).reshape(-1, 2)
        self.species = np.asarray(species, dtype=np.int64)
        self.n = int(len(self.species))
        self.fov_A = float(fov_A)
        self.angstrom_per_px = float(angstrom_per_px)
        self.frame_idx = int(frame_idx)
        self.intensity = None if intensity is None else np.asarray(intensity, dtype=np.float64)
        self._pairs_i, self._pairs_j, self._pairs_d = self._pairs_within(4.0)
        self._build_bonds()
        self._build_rings()
        self._build_voids()

    @classmethod
    def from_columns(
        cls,
        frame_atoms: Sequence[Dict[str, Any]],
        angstrom_per_px: float,
        frame_idx: int = 0,
        intensity: Optional[Sequence[float]] = None,
        image_px: int = 512,
    ) -> "FrameGeometry":
        xy = np.array([[float(a["col"]) * angstrom_per_px, float(a["row"]) * angstrom_per_px] for a in frame_atoms])
        sp = np.array([1 if float(a["species"]) >= 0.5 else 0 for a in frame_atoms])
        inten = None
        if intensity is not None and len(intensity) == len(frame_atoms):
            inten = np.asarray(intensity, dtype=np.float64)
        return cls(xy, sp, image_px * angstrom_per_px, angstrom_per_px, frame_idx, inten)

    # ------------------------------------------------------------------ neighbours
    def _pairs_within(self, radius: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        keys = np.floor(self.xy / radius).astype(np.int64)
        buckets: Dict[Tuple[int, int], List[int]] = {}
        for idx, (kx, ky) in enumerate(keys):
            buckets.setdefault((int(kx), int(ky)), []).append(idx)
        bucket_arr = {k: np.array(v, dtype=np.int64) for k, v in buckets.items()}
        out_i: List[np.ndarray] = []
        out_j: List[np.ndarray] = []
        out_d: List[np.ndarray] = []
        for (kx, ky), ia in bucket_arr.items():
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    jb = bucket_arr.get((kx + dx, ky + dy))
                    if jb is None:
                        continue
                    d = np.linalg.norm(self.xy[ia][:, None, :] - self.xy[jb][None, :, :], axis=2)
                    ii, jj = np.nonzero((d <= radius) & (ia[:, None] < jb[None, :]))
                    if ii.size:
                        out_i.append(ia[ii])
                        out_j.append(jb[jj])
                        out_d.append(d[ii, jj])
        if not out_i:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty, np.zeros(0)
        return np.concatenate(out_i), np.concatenate(out_j), np.concatenate(out_d)

    def neighbours(self, idx: int, radius: float) -> List[Tuple[int, float]]:
        mask_i = (self._pairs_i == idx) & (self._pairs_d <= radius)
        mask_j = (self._pairs_j == idx) & (self._pairs_d <= radius)
        nb = list(zip(self._pairs_j[mask_i].tolist(), self._pairs_d[mask_i].tolist()))
        nb += list(zip(self._pairs_i[mask_j].tolist(), self._pairs_d[mask_j].tolist()))
        nb.sort(key=lambda t: t[1])
        return nb

    # ------------------------------------------------------------------ bonds
    def _build_bonds(self) -> None:
        self.adj: List[List[int]] = [[] for _ in range(self.n)]
        self.bond_len: Dict[Tuple[int, int], float] = {}
        for i, j, d in zip(self._pairs_i.tolist(), self._pairs_j.tolist(), self._pairs_d.tolist()):
            if d <= pair_cut(int(self.species[i]), int(self.species[j])):
                self.adj[i].append(j)
                self.adj[j].append(i)
                self.bond_len[(i, j)] = d
        self.coord = np.array([len(a) for a in self.adj], dtype=np.int64)
        self.density4 = np.zeros(self.n, dtype=np.int64)
        np.add.at(self.density4, self._pairs_i, 1)
        np.add.at(self.density4, self._pairs_j, 1)

    def bond_length(self, i: int, j: int) -> float:
        return self.bond_len.get((min(i, j), max(i, j)), float("nan"))

    # ------------------------------------------------------------------ rings
    def _shortest_path_len(self, src: int, dst: int, banned: int, limit: int) -> Optional[int]:
        if src == dst:
            return 0
        seen = {src: 0, banned: -1}
        q = deque([src])
        while q:
            u = q.popleft()
            du = seen[u]
            if du >= limit:
                continue
            for v in self.adj[u]:
                if v in seen:
                    continue
                if v == dst:
                    return du + 1
                seen[v] = du + 1
                q.append(v)
        return None

    def _build_rings(self) -> None:
        self.rings: List[List[int]] = []
        for a in range(self.n):
            sizes = set()
            nb = self.adj[a]
            for p in range(len(nb)):
                for q in range(p + 1, len(nb)):
                    plen = self._shortest_path_len(nb[p], nb[q], a, MAX_RING - 2)
                    if plen is not None:
                        sizes.add(plen + 2)
            self.rings.append(sorted(sizes))

    # ------------------------------------------------------------------ voids
    def _build_voids(self) -> None:
        g = np.arange(VOID_GRID_A / 2, self.fov_A, VOID_GRID_A)
        gx, gy = np.meshgrid(g, g, indexing="xy")
        pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
        nearest = np.full(len(pts), np.inf)
        if self.n:
            for s in range(0, len(pts), 1024):
                chunk = pts[s : s + 1024]
                d = np.linalg.norm(chunk[:, None, :] - self.xy[None, :, :], axis=2)
                nearest[s : s + 1024] = d.min(axis=1)
        void_mask = (nearest > VOID_CLEARANCE_A).reshape(gx.shape)
        h, w = void_mask.shape
        labels = -np.ones((h, w), dtype=np.int64)
        voids: List[Dict[str, Any]] = []
        for sy in range(h):
            for sx in range(w):
                if not void_mask[sy, sx] or labels[sy, sx] >= 0:
                    continue
                lab = len(voids)
                stack = [(sy, sx)]
                labels[sy, sx] = lab
                cells: List[Tuple[int, int]] = []
                while stack:
                    cy, cx = stack.pop()
                    cells.append((cy, cx))
                    for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                        if 0 <= ny < h and 0 <= nx < w and void_mask[ny, nx] and labels[ny, nx] < 0:
                            labels[ny, nx] = lab
                            stack.append((ny, nx))
                arr = np.array(cells)
                xs = g[arr[:, 1]]
                ys = g[arr[:, 0]]
                touches = bool(
                    xs.min() < EDGE_MARGIN_A
                    or ys.min() < EDGE_MARGIN_A
                    or xs.max() > self.fov_A - EDGE_MARGIN_A
                    or ys.max() > self.fov_A - EDGE_MARGIN_A
                )
                voids.append({
                    "void_id": f"V{lab}",
                    "centroid_A": [_r(xs.mean(), 2), _r(ys.mean(), 2)],
                    "area_A2": _r(len(cells) * VOID_GRID_A * VOID_GRID_A, 2),
                    "bbox_A": [_r(xs.min(), 2), _r(ys.min(), 2), _r(xs.max(), 2), _r(ys.max(), 2)],
                    "touches_frame_edge": touches,
                    "_points": np.stack([xs, ys], axis=1),
                })
        self.voids = voids
        self.atom_void_dist = np.full(self.n, np.inf)
        self.atom_void_id: List[Optional[str]] = [None] * self.n
        for v in voids:
            if v["touches_frame_edge"] or not self.n:
                continue
            d = np.linalg.norm(self.xy[:, None, :] - v["_points"][None, :, :], axis=2).min(axis=1)
            better = d < self.atom_void_dist
            self.atom_void_dist[better] = d[better]
            for idx in np.nonzero(better)[0]:
                self.atom_void_id[int(idx)] = v["void_id"]

    def void_by_id(self, vid: Optional[str]) -> Optional[Dict[str, Any]]:
        for v in self.voids:
            if v["void_id"] == vid:
                return v
        return None

    # ------------------------------------------------------------------ helpers
    def edge_distance(self, idx: int) -> float:
        x, y = self.xy[idx]
        return float(min(x, y, self.fov_A - x, self.fov_A - y))

    def indices_in_rect(self, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
        m = (self.xy[:, 0] >= x0) & (self.xy[:, 0] <= x1) & (self.xy[:, 1] >= y0) & (self.xy[:, 1] <= y1)
        return np.nonzero(m)[0]

    def relative_intensity(self, idx: int) -> Optional[float]:
        if self.intensity is None:
            return None
        ref = self.intensity[self.species == self.species[idx]]
        med = float(np.median(ref)) if ref.size else 0.0
        return _r(self.intensity[idx] / med, 3) if med > 0 else None


def _stats(values: List[float]) -> Dict[str, Any]:
    if not values:
        return {"median": None, "p10": None, "p90": None, "count": 0}
    return {
        "median": _r(np.median(values)),
        "p10": _r(np.percentile(values, 10)),
        "p90": _r(np.percentile(values, 90)),
        "count": len(values),
    }


def _int_hist(values: np.ndarray) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for v in values.tolist():
        out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


def frame_overview(geo: FrameGeometry) -> Dict[str, Any]:
    c_mask = geo.species == 0
    cc = [d for (i, j), d in geo.bond_len.items() if geo.species[i] == 0 and geo.species[j] == 0]
    sic = [d for (i, j), d in geo.bond_len.items() if geo.species[i] != geo.species[j]]
    ring_hist: Dict[str, int] = {}
    for i in range(geo.n):
        key = str(min(geo.rings[i])) if geo.rings[i] else "open"
        ring_hist[key] = ring_hist.get(key, 0) + 1
    interior = [v for v in geo.voids if not v["touches_frame_edge"]]
    far = np.array([geo.edge_distance(i) > EDGE_MARGIN_A for i in range(geo.n)], dtype=bool)
    c_interior = c_mask & far
    out: Dict[str, Any] = {
        "frame_idx": geo.frame_idx,
        "n_atoms": geo.n,
        "n_C": int(c_mask.sum()),
        "n_Si": int((~c_mask).sum()),
        "fov_A": _r(geo.fov_A, 2),
        "scale_A_per_px": _r(geo.angstrom_per_px, 5),
        "projected_CC_bond_A": _stats(cc),
        "projected_SiC_bond_A": _stats(sic),
        "C_coordination_hist": _int_hist(geo.coord[c_mask]),
        "Si_coordination_hist": _int_hist(geo.coord[~c_mask]),
        "smallest_ring_hist_all_atoms": dict(sorted(ring_hist.items())),
        "interior_C_not_3_coordinated": int(np.sum(c_interior & (geo.coord != 3))),
        "interior_C_count": int(c_interior.sum()),
        "voids": {
            "interior_count": len(interior),
            "interior_total_area_A2": _r(sum(v["area_A2"] for v in interior), 1),
            "largest_interior_area_A2": _r(max((v["area_A2"] for v in interior), default=0.0), 1),
            "edge_touching_count": len(geo.voids) - len(interior),
        },
        "bond_graph_cutoffs_2D_A": {"C-C": BOND_CUT_2D[(0, 0)], "Si-C": BOND_CUT_2D[(0, 1)], "Si-Si": BOND_CUT_2D[(1, 1)]},
        "notes": [
            "Coordinates are 2D projections of HAADF-STEM atomic columns; z is NOT observed.",
            "Projected bond lengths are shorter than 3D bond lengths when atoms are buckled out of plane.",
            f"Atoms within {EDGE_MARGIN_A} A of the frame border have truncated neighbourhoods.",
        ],
    }
    if geo.intensity is not None and geo.n:
        si_i = geo.intensity[~c_mask]
        c_i = geo.intensity[c_mask]
        ratio = None
        if si_i.size and c_i.size and float(np.median(c_i)) > 0:
            ratio = _r(np.median(si_i) / np.median(c_i), 3)
        out["haadf_intensity"] = {
            "median_Si": _r(np.median(si_i), 2) if si_i.size else None,
            "median_C": _r(np.median(c_i), 2) if c_i.size else None,
            "Si_to_C_ratio": ratio,
        }
    return out


def si_descriptors(geo: FrameGeometry) -> Dict[str, Any]:
    si_idx = np.nonzero(geo.species == 1)[0]
    c_density = geo.density4[geo.species == 0]
    med_density = float(np.median(c_density)) if c_density.size else 1.0
    sites: List[Dict[str, Any]] = []
    for i in si_idx.tolist():
        nb = geo.neighbours(i, 2.9)
        adj = set(geo.adj[i])
        bonded_d = [d for j, d in nb if j in adj]
        si_nb = [d for j, d in nb if geo.species[j] == 1]
        void = geo.void_by_id(geo.atom_void_id[i])
        entry: Dict[str, Any] = {
            "si_idx": i,
            "x_A": _r(geo.xy[i, 0], 2),
            "y_A": _r(geo.xy[i, 1], 2),
            "neighbors_within_2p9A": [
                {"idx": j, "species": "Si" if geo.species[j] == 1 else "C", "d_2D_A": _r(d)} for j, d in nb[:7]
            ],
            "n_bonded_C_2D": int(sum(1 for j in adj if geo.species[j] == 0)),
            "n_bonded_Si_2D": int(sum(1 for j in adj if geo.species[j] == 1)),
            "bonded_shell_asymmetry": _r(max(bonded_d) / min(bonded_d), 3) if len(bonded_d) >= 2 else None,
            "nearest_other_Si_A": _r(min(si_nb)) if si_nb else None,
            "smallest_rings_through_site": geo.rings[i],
            "local_density_4A_rel_to_C_median": _r(geo.density4[i] / med_density, 3) if med_density > 0 else None,
            "nearest_interior_void_A": _r(geo.atom_void_dist[i], 2) if math.isfinite(geo.atom_void_dist[i]) else None,
            "nearest_interior_void_area_A2": void["area_A2"] if void else None,
            "dist_to_frame_edge_A": _r(geo.edge_distance(i), 2),
        }
        rel = geo.relative_intensity(i)
        if rel is not None:
            entry["haadf_intensity_rel_Si_median"] = rel
        sites.append(entry)
    return {
        "frame_idx": geo.frame_idx,
        "n_Si": len(sites),
        "descriptor_notes": [
            "bonded = projected distance below the 2D bond cutoff for that pair type.",
            "smallest_rings_through_site lists the smallest closed ring (<=9 atoms) through each pair of bonded neighbours; empty means open (e.g. pore edge).",
            "No classification is provided; decide yourself which sites are ambiguous.",
        ],
        "sites": sites,
    }


def carbon_anomalies(geo: FrameGeometry, max_regions: int = 25, robust_z: float = 4.0, group_dist_A: float = 2.2) -> Dict[str, Any]:
    cc_all = np.array([d for (i, j), d in geo.bond_len.items() if geo.species[i] == 0 and geo.species[j] == 0])
    if cc_all.size:
        med = float(np.median(cc_all))
        mad = float(np.median(np.abs(cc_all - med))) * 1.4826
        cc_lo, cc_hi = med - robust_z * mad, med + robust_z * mad
    else:
        cc_lo, cc_hi = 1.28, 1.58
    flags: Dict[int, List[str]] = {}
    for i in range(geo.n):
        if geo.species[i] != 0 or geo.edge_distance(i) < EDGE_MARGIN_A:
            continue
        reasons: List[str] = []
        if geo.coord[i] != 3:
            reasons.append(f"coord={int(geo.coord[i])}")
        if not geo.rings[i]:
            reasons.append("no_closed_ring")
        elif any(s != 6 for s in geo.rings[i]):
            reasons.append("rings=" + "/".join(str(s) for s in geo.rings[i]))
        for j in geo.adj[i]:
            if geo.species[j] == 0:
                d = geo.bond_length(i, j)
                if d < cc_lo or d > cc_hi:
                    reasons.append(f"CC_2D={d:.2f}")
                    break
        if math.isfinite(geo.atom_void_dist[i]) and geo.atom_void_dist[i] < 1.6:
            reasons.append("void_rim")
        if reasons:
            flags[i] = reasons

    flagged = sorted(flags)
    parent = {i: i for i in flagged}

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    fset = set(flagged)
    for i, j, d in zip(geo._pairs_i.tolist(), geo._pairs_j.tolist(), geo._pairs_d.tolist()):
        if d <= group_dist_A and i in fset and j in fset:
            ra, rb = find(i), find(j)
            if ra != rb:
                parent[ra] = rb
    groups: Dict[int, List[int]] = {}
    for i in flagged:
        groups.setdefault(find(i), []).append(i)

    regions: List[Dict[str, Any]] = []
    for members in groups.values():
        pts = geo.xy[members]
        x0, y0 = pts.min(axis=0) - 1.5
        x1, y1 = pts.max(axis=0) + 1.5
        inside = geo.indices_in_rect(x0, y0, x1, y1)
        coord_hist: Dict[str, int] = {}
        ring_hist: Dict[str, int] = {}
        reason_counts: Dict[str, int] = {}
        for m in members:
            ck = str(int(geo.coord[m]))
            coord_hist[ck] = coord_hist.get(ck, 0) + 1
            rk = "/".join(str(s) for s in geo.rings[m]) or "open"
            ring_hist[rk] = ring_hist.get(rk, 0) + 1
            for r in flags[m]:
                k = r.split("=")[0]
                reason_counts[k] = reason_counts.get(k, 0) + 1
        void_ids = {geo.atom_void_id[m] for m in members if geo.atom_void_id[m] and geo.atom_void_dist[m] < 2.0}
        void_area = sum(geo.void_by_id(v)["area_A2"] for v in void_ids if geo.void_by_id(v))
        regions.append({
            "n_flagged_C": len(members),
            "centroid_A": [_r(pts[:, 0].mean(), 2), _r(pts[:, 1].mean(), 2)],
            "bbox_A": [_r(x0, 2), _r(y0, 2), _r(x1, 2), _r(y1, 2)],
            "atoms_in_bbox": int(inside.size),
            "Si_in_bbox": int(np.sum(geo.species[inside] == 1)),
            "flag_reason_counts": reason_counts,
            "coordination_hist": coord_hist,
            "ring_pattern_hist": ring_hist,
            "adjacent_void_area_A2": _r(void_area, 1),
            "member_indices": members[:40],
        })
    regions.sort(key=lambda r: -r["n_flagged_C"])
    for k, reg in enumerate(regions):
        reg["region_id"] = f"C{k}"
    return {
        "frame_idx": geo.frame_idx,
        "flag_definitions": {
            "coord": "number of 2D-bonded neighbours differs from 3",
            "no_closed_ring": "no ring of <=9 atoms closes through this atom",
            "rings": "smallest rings through the atom include non-hexagons",
            "CC_2D": f"a projected C-C bond outside [{cc_lo:.3f}, {cc_hi:.3f}] A (frame median +/- {robust_z} robust sigma)",
            "void_rim": "within 1.6 A of an interior void",
        },
        "grouping": f"flagged C within {group_dist_A} A are merged into one region",
        "total_flagged_C": len(flagged),
        "total_regions": len(regions),
        "regions": regions[: int(max_regions)],
    }


def inspect_region(geo: FrameGeometry, x0: float, y0: float, x1: float, y1: float, max_atoms: int = 220) -> Dict[str, Any]:
    idx = geo.indices_in_rect(x0, y0, x1, y1)
    atoms = []
    for i in idx.tolist()[:max_atoms]:
        a: Dict[str, Any] = {
            "idx": i,
            "species": "Si" if geo.species[i] == 1 else "C",
            "x_A": _r(geo.xy[i, 0], 2),
            "y_A": _r(geo.xy[i, 1], 2),
            "coord_2D": int(geo.coord[i]),
            "bonded_to": geo.adj[i],
            "smallest_rings": geo.rings[i],
        }
        rel = geo.relative_intensity(i)
        if rel is not None:
            a["haadf_rel"] = rel
        atoms.append(a)
    return {
        "bounds_A": [_r(x0, 2), _r(y0, 2), _r(x1, 2), _r(y1, 2)],
        "n_atoms": int(idx.size),
        "n_Si": int(np.sum(geo.species[idx] == 1)),
        "truncated": bool(idx.size > max_atoms),
        "atoms": atoms,
    }
