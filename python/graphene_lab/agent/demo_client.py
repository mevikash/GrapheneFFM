"""
Offline scripted LLM for UI demos and smoke tests (no API key needed).

Enabled only when the agent server runs with AGENT_ALLOW_SCRIPTED=1 and the request selects
provider "scripted". It makes real tool calls (perception, ROI, build, relax, MD, cutoff,
finding) against the live session, choosing targets from the descriptors it receives, so every
number shown still comes from the simulator ledger.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

from .loop import LlmClient, ToolCall


class ScriptedDemoClient(LlmClient):
    provider = "scripted"
    model = "scripted-demo"

    def __init__(self, n_rois: int = 2) -> None:
        self.n_rois = n_rois
        self.state = "start"
        self.queue: List[Dict[str, Any]] = []
        self.k = 0
        self.last: Dict[str, Any] = {}
        self.n = 0

    def start(self, system: str, user: str, tools: List[Dict[str, Any]]) -> None:
        pass

    def nudge(self, text: str) -> None:
        pass

    def _call(self, name: str, **args: Any) -> ToolCall:
        self.n += 1
        return ToolCall(f"s{self.n}", name, args)

    def step(self, results: List[Tuple[ToolCall, str]]) -> Tuple[List[str], List[ToolCall]]:
        for c, r in results:
            self.last[c.name] = json.loads(r)
        if self.state == "start":
            self.state = "pick"
            return ["Surveying the frame geometry before choosing regions."], [
                self._call("get_frame_overview"),
                self._call("scan_si_sites"),
                self._call("scan_carbon_anomalies", max_regions=8),
            ]
        if self.state == "pick":
            sites = self.last["scan_si_sites"]["sites"]
            interior = [s for s in sites if s["dist_to_frame_edge_A"] > 10]

            def score(s: Dict[str, Any]) -> float:
                return (s["bonded_shell_asymmetry"] or 1.0) + (0.5 if not s["smallest_rings_through_site"] else 0) + (0.5 if s["n_bonded_Si_2D"] else 0)

            interior.sort(key=score, reverse=True)
            for s in interior[: self.n_rois]:
                self.queue.append({"kind": "si_site", "x": s["x_A"], "y": s["y_A"], "why": f"Si {s['si_idx']}: projected shell asymmetry {s['bonded_shell_asymmetry']}, rings {s['smallest_rings_through_site']}"})
            regions = [r for r in self.last["scan_carbon_anomalies"]["regions"] if r["atoms_in_bbox"] <= 120]
            if regions:
                r = regions[0]
                cx, cy = r["centroid_A"]
                self.queue.append({"kind": "carbon_region", "x": cx, "y": cy, "why": f"Carbon region {r['region_id']}: {r['flag_reason_counts']}"})
            self.state = "propose"
        if self.state == "propose":
            if self.k >= len(self.queue):
                self.state = "finish"
                return ["All selected regions done."], [self._call("finish_run", summary="Scripted demo: simulated the most asymmetric interior Si sites and one carbon anomaly; see ledger-cited findings per ROI.")]
            q = self.queue[self.k]
            self.state = "build"
            return [f"Proposing ROI for {q['kind']}."], [
                self._call("propose_roi", x_min_A=q["x"] - 3.0, y_min_A=q["y"] - 3.0, x_max_A=q["x"] + 3.0, y_max_A=q["y"] + 3.0, target_kind=q["kind"], priority=1, label=q["kind"], rationale=q["why"])
            ]
        if self.state == "build":
            roi = self.last["propose_roi"]
            if "error" in roi:
                self.k += 1
                self.state = "propose"
                return self.step([])
            self.cur_roi = roi["roi_id"]
            self.state = "relax"
            return ["Building structure with a 4 A buffer and Si seeded above the plane."], [
                self._call("build_structure", roi_id=self.cur_roi, buffer_width_A=4.0, z_seed_default_A=0.9, vacuum_A=16.0, core_xy_mode="fixed", buffer_mode="z_only", rationale="xy locked to observed columns; z free to resolve buckling")
            ]
        if self.state == "relax":
            self.cur_struct = self.last["build_structure"]["structure_id"]
            self.state = "md"
            return ["Relaxing z."], [self._call("run_mace_relax", structure_id=self.cur_struct, model="medium", fmax_eV_A=0.03, max_steps=150, rationale="find the out-of-plane minimum")]
        if self.state == "md":
            self.relax_id = self.last["run_mace_relax"].get("result_id")
            self.state = "cut"
            return ["Thermal sampling at 600 K."], [
                self._call("run_mace_md", structure_id=self.cur_struct, start_from_result_id=self.relax_id, model="medium", temperature_K=600, steps=200, timestep_fs=0.5, sample_every=4, rationale="bond fluctuation envelope")
            ]
        if self.state == "cut":
            self.md_id = self.last["run_mace_md"].get("result_id")
            self.state = "report"
            pair = "Si-C" if self.queue[self.k]["kind"] == "si_site" else "C-C"
            return ["Committing a ledger-derived cutoff."], [self._call("commit_cutoff", result_id=self.md_id, pair=pair, rationale="mu+3sigma envelope from MD")]
        if self.state == "report":
            ids = [i for i in (self.relax_id, self.md_id) if i]
            self.k += 1
            self.state = "propose"
            return ["Reporting."], [self._call("submit_roi_finding", roi_id=self.cur_roi, cited_result_ids=ids, interpretation="Scripted demo finding: see the cited ledger results for the simulated geometry and thermal bond envelope.", confidence="low")]
        return ["Done."], []
