"""
graphene_lab: Full Python implementation of Challenge 2.2 — Graphene Force-Field Discovery.

Exposes the complete 50-frame HAADF-STEM analysis pipeline, optional Atomic-MCP + MACE
defect supercell engine, BYO-LLM provider client, and comparative k/N benchmarking.
"""

from __future__ import annotations

from .benchmarks import compute_comparative_benchmarks
from .bond_order import (
    ABOP_C_2005,
    ABOP_PAIR_CONSTANTS,
    ABOP_SI_2005,
    TERSOFF_C_LINDSAY_2010,
    compute_bond_order_scans,
    tersoff_cutoff,
)
from .mace_defect_engine import (
    catalog_unique_si_environments_all_frames,
    create_bounding_box_from_angstrom,
    extract_defect_supercell,
    inspect_frame_si_outliers,
    relax_patch_z_only_mlip,
    run_defect_zoom_md,
)

__all__ = [
    "ABOP_C_2005",
    "ABOP_PAIR_CONSTANTS",
    "ABOP_SI_2005",
    "TERSOFF_C_LINDSAY_2010",
    "catalog_unique_si_environments_all_frames",
    "compute_bond_order_scans",
    "compute_comparative_benchmarks",
    "create_bounding_box_from_angstrom",
    "extract_defect_supercell",
    "inspect_frame_si_outliers",
    "relax_patch_z_only_mlip",
    "run_defect_zoom_md",
    "tersoff_cutoff",
]
