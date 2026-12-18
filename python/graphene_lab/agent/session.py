"""
Agent session: tool implementations, budget enforcement, trace capture and integrity pipeline.

The LLM drives the workflow by calling the tools in ``TOOL_SPECS``. Simulation numbers flow
only from the simulation backends into the ledger; findings, cutoffs and site reviews are
assembled server-side from ledger records the LLM cites by id.
"""

from __future__ import annotations

import copy
import json
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from . import perception
from .ledger import LedgerRecord, SimulationLedger, check_claims, derive_cutoff
from .perception import FrameGeometry
from .simulation import (
    active_backend,
    describe_backend,
    mace_status,
    run_md,
    run_relax,
    validate_md_args,
    validate_relax_args,
)
from .structures import (
    PARAM_BOUNDS,
    BuiltStructure,
    ParameterRejected,
    Roi,
    build_structure,
    make_roi,
    require_choice,
    require_int,
    require_number,
    require_text,
)

EmitFn = Callable[[str, Dict[str, Any]], None]
MAX_TOOL_RESULT_CHARS = 24000


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class BudgetExceeded(RuntimeError):
    pass


class AgentSession:
    def __init__(
        self,
        frame_atoms: List[Dict[str, Any]],
        angstrom_per_px: float,
        frame_idx: int,
        max_rois: int,
        max_sims_per_roi: int = 4,
        max_atoms: int = 400,
        intensities: Optional[List[float]] = None,
        image_px: int = 512,
        objective_note: str = "",
        backend: Optional[str] = None,
        emit: Optional[EmitFn] = None,
        run_id: Optional[str] = None,
    ) -> None:
        self.run_id = run_id or f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
        self.started_at = _now()
        self.finished_at: Optional[str] = None
        self.frame_idx = int(frame_idx)
        self.angstrom_per_px = float(angstrom_per_px)
        self.frame_atoms = frame_atoms
        self.geo = FrameGeometry.from_columns(frame_atoms, angstrom_per_px, frame_idx, intensities, image_px)
        self.max_rois = int(max_rois)
        self.max_sims_per_roi = int(max_sims_per_roi)
        self.max_atoms = int(max_atoms)
        self.objective_note = objective_note.strip()
        self.backend = backend or active_backend()
        self.backend_info = describe_backend(self.backend)
        self.emit_fn = emit
        self.cancelled = threading.Event()
        self.ledger = SimulationLedger()
        self.rois: Dict[str, Roi] = {}
        self.structures: Dict[str, BuiltStructure] = {}
        self.findings: List[Dict[str, Any]] = []
        self.cutoffs: List[Dict[str, Any]] = []
        self.rejections: List[Dict[str, Any]] = []
        self.tool_log: List[Dict[str, Any]] = []
        self.turns: List[Dict[str, Any]] = []
        self.finished = False
        self.final_summary = ""
        self.final_claim_check: Optional[Dict[str, Any]] = None
        self.llm_meta: Dict[str, Any] = {}
        self.error: Optional[str] = None
        self.resumed_from: Optional[str] = None
        self._roi_seq = 0
        self._struct_seq = 0
        self.overview = perception.frame_overview(self.geo)

    # ------------------------------------------------------------------ plumbing
    def emit(self, event: str, payload: Dict[str, Any]) -> None:
        if self.emit_fn:
            try:
                self.emit_fn(event, payload)
            except Exception:  # noqa: BLE001 - a broken client must not kill the run
                self.cancelled.set()

    def rois_simulated(self) -> List[str]:
        return sorted({r.roi_id for r in self.ledger.records()})

    def budget_state(self) -> Dict[str, Any]:
        used = self.rois_simulated()
        return {
            "max_rois_simulated": self.max_rois,
            "rois_simulated": len(used),
            "rois_remaining": self.max_rois - len(used),
            "max_sims_per_roi": self.max_sims_per_roi,
            "max_atoms_per_structure": self.max_atoms,
            "simulations_run": len(self.ledger.records()),
        }

    def _check_sim_budget(self, roi_id: str) -> None:
        used = set(self.rois_simulated())
        if roi_id not in used and len(used) >= self.max_rois:
            raise BudgetExceeded(
                f"ROI budget exhausted: {len(used)}/{self.max_rois} ROIs already simulated. "
                "Submit findings for simulated ROIs and finish, or skip remaining ROIs."
            )
        n = len(self.ledger.for_roi(roi_id))
        if n >= self.max_sims_per_roi:
            raise BudgetExceeded(f"Per-ROI simulation cap reached for {roi_id} ({n}/{self.max_sims_per_roi}).")

    # ------------------------------------------------------------------ tool dispatch
    def execute(self, name: str, args: Dict[str, Any], turn: int) -> Dict[str, Any]:
        t0 = time.time()
        fn = getattr(self, f"tool_{name}", None)
        args = dict(args or {})
        status = "ok"
        try:
            if fn is None or name not in TOOL_NAMES:
                raise ParameterRejected("tool", name, f"one of {sorted(TOOL_NAMES)}")
            if self.finished and name != "get_result":
                raise BudgetExceeded("finish_run was already called; no further actions are accepted.")
            result = fn(**args)
        except ParameterRejected as rej:
            status = "rejected"
            entry = {"turn": turn, "tool": name, **rej.as_dict(), "message": str(rej), "at": _now()}
            self.rejections.append(entry)
            self.emit("rejection", entry)
            result = {
                "error": "parameter_rejected",
                "message": str(rej),
                "hint": "Nothing was executed. Choose a value inside the allowed range and call the tool again.",
            }
        except BudgetExceeded as exc:
            status = "budget"
            result = {"error": "budget", "message": str(exc), "budget": self.budget_state()}
        except KeyboardInterrupt:
            status = "cancelled"
            result = {"error": "cancelled", "message": "Run cancelled."}
        except TypeError as exc:
            status = "rejected"
            entry = {"turn": turn, "tool": name, "param": "arguments", "value": list(args.keys()), "allowed": str(exc), "message": str(exc), "at": _now()}
            self.rejections.append(entry)
            self.emit("rejection", entry)
            result = {"error": "bad_arguments", "message": str(exc)}
        except Exception as exc:  # noqa: BLE001
            status = "error"
            result = {"error": "tool_failed", "message": f"{type(exc).__name__}: {exc}"}
        dur = round(time.time() - t0, 3)
        rec = {
            "turn": turn,
            "tool": name,
            "arguments": copy.deepcopy(args),
            "status": status,
            "result": result,
            "duration_s": dur,
            "at": _now(),
        }
        self.tool_log.append(rec)
        self.emit("tool_call", {**rec, "result": _shrink(result, 4000)})
        return result

    # ------------------------------------------------------------------ perception tools
    def tool_get_frame_overview(self) -> Dict[str, Any]:
        return {
            **self.overview,
            "budget": self.budget_state(),
            "simulation_backend": self.backend_info,
            "objective_note": self.objective_note or None,
        }

    def tool_scan_si_sites(self) -> Dict[str, Any]:
        return perception.si_descriptors(self.geo)

    def tool_scan_carbon_anomalies(self, max_regions: Any = 20) -> Dict[str, Any]:
        n = require_int("max_regions", max_regions, 1, 60)
        return perception.carbon_anomalies(self.geo, n)

    def tool_inspect_region(self, x_min_A: Any, y_min_A: Any, x_max_A: Any, y_max_A: Any) -> Dict[str, Any]:
        f = self.geo.fov_A
        x0 = require_number("x_min_A", x_min_A, 0.0, f)
        y0 = require_number("y_min_A", y_min_A, 0.0, f)
        x1 = require_number("x_max_A", x_max_A, 0.0, f)
        y1 = require_number("y_max_A", y_max_A, 0.0, f)
        if x1 <= x0 or y1 <= y0 or (x1 - x0) > 40 or (y1 - y0) > 40:
            raise ParameterRejected("bounds", [x0, y0, x1, y1], "x_max>x_min, y_max>y_min, each side <= 40 A")
        return perception.inspect_region(self.geo, x0, y0, x1, y1)

    # ------------------------------------------------------------------ ROI + structure
    def tool_propose_roi(
        self,
        x_min_A: Any,
        y_min_A: Any,
        x_max_A: Any,
        y_max_A: Any,
        target_kind: Any,
        priority: Any,
        rationale: Any,
        label: Any = "",
    ) -> Dict[str, Any]:
        if len(self.rois) >= max(3 * self.max_rois, 10):
            raise BudgetExceeded("Too many ROIs proposed; simulate or skip existing ones first.")
        roi = make_roi(self.geo, f"ROI{self._roi_seq + 1:02d}", x_min_A, y_min_A, x_max_A, y_max_A, target_kind, label, rationale, priority)
        self._roi_seq += 1
        self.rois[roi.roi_id] = roi
        payload = roi.as_dict(self.geo)
        self.emit("roi", {**payload, "core_atom_indices": roi.core_indices})
        return {**payload, "budget": self.budget_state()}

    def tool_skip_roi(self, roi_id: Any, rationale: Any) -> Dict[str, Any]:
        roi = self._roi(roi_id)
        roi.status = "skipped"
        why = require_text("rationale", rationale)
        self.findings.append({
            "roi_id": roi.roi_id,
            "type": "skipped",
            "interpretation": why,
            "confidence": None,
            "cited_result_ids": [],
            "reported_values": {},
            "claim_check": check_claims(why, []),
            "at": _now(),
        })
        self.emit("roi", {**roi.as_dict(self.geo), "core_atom_indices": roi.core_indices})
        return {"roi_id": roi.roi_id, "status": "skipped"}

    def tool_build_structure(
        self,
        roi_id: Any,
        buffer_width_A: Any,
        z_seed_default_A: Any,
        vacuum_A: Any,
        core_xy_mode: Any,
        buffer_mode: Any,
        rationale: Any,
        z_seed_overrides: Any = None,
        xy_restraint_k_eV_A2: Any = None,
    ) -> Dict[str, Any]:
        roi = self._roi(roi_id)
        if roi.status == "skipped":
            raise ParameterRejected("roi_id", roi_id, "an ROI that has not been skipped")
        if z_seed_overrides is not None and not isinstance(z_seed_overrides, list):
            raise ParameterRejected("z_seed_overrides", z_seed_overrides, "a list of {atom_idx, z_A}")
        st = build_structure(
            self.geo,
            roi,
            f"S{self._struct_seq + 1:02d}",
            buffer_width_A,
            z_seed_default_A,
            z_seed_overrides,
            vacuum_A,
            core_xy_mode,
            buffer_mode,
            rationale,
            self.max_atoms,
        )
        if st.params["core_xy_mode"] == "restrained":
            k = 5.0 if xy_restraint_k_eV_A2 is None else xy_restraint_k_eV_A2
            st.params["xy_restraint_k_eV_A2"] = round(require_number("xy_restraint_k_eV_A2", k, 0.1, 100.0), 4)
        self._struct_seq += 1
        self.structures[st.structure_id] = st
        roi.status = "built"
        self.emit("structure", st.ui_payload())
        return {**st.summary(), "rationale_recorded": True}

    # ------------------------------------------------------------------ simulations
    def tool_run_mace_relax(self, structure_id: Any, rationale: Any, **kw: Any) -> Dict[str, Any]:
        st = self._struct(structure_id)
        p = validate_relax_args({**kw, "rationale": rationale})
        self._check_sim_budget(st.roi_id)
        self.emit("status", {"message": f"{self.backend.upper()} relaxation of {st.structure_id} ({st.n_atoms} atoms) for {st.roi_id}"})
        res = run_relax(st, p, self.backend, progress=lambda e: self.emit("sim_progress", {"structure_id": st.structure_id, **e}), cancel=self.cancelled.is_set)
        rec = self._record("relax", st, p, res)
        return self._sim_reply(rec)

    def tool_run_mace_md(self, structure_id: Any, rationale: Any, start_from_result_id: Any = None, **kw: Any) -> Dict[str, Any]:
        st = self._struct(structure_id)
        p = validate_md_args({**kw, "rationale": rationale})
        start_pos = None
        if start_from_result_id not in (None, ""):
            src = self.ledger.get(str(start_from_result_id))
            if src is None or src.kind != "relax" or src.structure_id != st.structure_id:
                raise ParameterRejected("start_from_result_id", start_from_result_id, f"a relax result id for structure {st.structure_id}")
            start_pos = np.array(src.arrays["positions_A"])
            p["start_from_result_id"] = src.result_id
        self._check_sim_budget(st.roi_id)
        self.emit("status", {"message": f"{self.backend.upper()} Langevin MD of {st.structure_id} at {p['temperature_K']:.0f} K for {st.roi_id}"})
        res = run_md(st, p, self.backend, start_pos, progress=lambda e: self.emit("sim_progress", {"structure_id": st.structure_id, **e}), cancel=self.cancelled.is_set)
        rec = self._record("md", st, p, res)
        return self._sim_reply(rec)

    def _record(self, kind: str, st: BuiltStructure, p: Dict[str, Any], res: Dict[str, Any]) -> LedgerRecord:
        params = {k: v for k, v in p.items() if k != "rationale"}
        params["structure_params"] = st.params
        rec = self.ledger.append(
            kind=kind,
            roi_id=st.roi_id,
            structure_id=st.structure_id,
            structure_hash=st.structure_hash,
            backend=self.backend,
            model_label=res["model_label"],
            params=params,
            outputs=res["outputs"],
            arrays=res["arrays"],
            rationale=p["rationale"],
        )
        self.rois[st.roi_id].status = "simulated"
        self.emit("ledger_record", self._ledger_ui(rec, st))
        return rec

    def _ledger_ui(self, rec: LedgerRecord, st: BuiltStructure) -> Dict[str, Any]:
        ui = rec.public()
        ui["frame_idx"] = self.frame_idx
        ui["atom_indices"] = st.indices
        if rec.kind == "relax":
            ui["relaxed_z_A"] = rec.arrays["relaxed_z_A"]
            ui["energy_trace"] = rec.arrays["energy_trace"]
        else:
            ui["temperature_trace_K"] = rec.arrays["temperature_trace_K"]
        return ui

    def _sim_reply(self, rec: LedgerRecord) -> Dict[str, Any]:
        out = rec.public()
        out.pop("prev_hash", None)
        out["note"] = (
            "These outputs are immutable ledger values. Cite them by result_id in submit_roi_finding; "
            "you cannot supply or edit output numbers."
        )
        out["budget"] = self.budget_state()
        return out

    def tool_get_result(self, result_id: Any, detail: Any = "summary") -> Dict[str, Any]:
        rec = self.ledger.get(str(result_id))
        if rec is None:
            raise ParameterRejected("result_id", result_id, f"one of {[r.result_id for r in self.ledger.records()]}")
        det = require_choice("detail", detail, ("summary", "tracked_pairs", "energy_trace"))
        out = rec.public()
        if det == "tracked_pairs":
            out["tracked_pairs"] = rec.arrays.get("tracked_pairs", [])[:200]
        elif det == "energy_trace":
            out["energy_trace"] = rec.arrays.get("energy_trace") or rec.arrays.get("temperature_trace_K")
        return out

    # ------------------------------------------------------------------ reporting tools
    def tool_submit_roi_finding(
        self,
        roi_id: Any,
        cited_result_ids: Any,
        interpretation: Any,
        confidence: Any,
        needs_followup: Any = False,
    ) -> Dict[str, Any]:
        roi = self._roi(roi_id)
        if not isinstance(cited_result_ids, list) or not cited_result_ids:
            raise ParameterRejected("cited_result_ids", cited_result_ids, "a non-empty list of ledger result ids for this ROI")
        recs: List[LedgerRecord] = []
        for rid in cited_result_ids:
            rec = self.ledger.get(str(rid))
            if rec is None or rec.roi_id != roi.roi_id:
                raise ParameterRejected("cited_result_ids", rid, f"a result id belonging to {roi.roi_id}: {[r.result_id for r in self.ledger.for_roi(roi.roi_id)]}")
            recs.append(rec)
        text = require_text("interpretation", interpretation, 20, 4000)
        conf = require_choice("confidence", confidence, ("low", "medium", "high"))
        roi_cutoffs = [c for c in self.cutoffs if c["roi_id"] == roi.roi_id]
        claim = check_claims(text, recs, roi_cutoffs)
        reported = {r.result_id: {"kind": r.kind, "backend": r.backend, "model": r.model_label, "record_hash": r.record_hash, "outputs": copy.deepcopy(r.outputs)} for r in recs}
        finding = {
            "roi_id": roi.roi_id,
            "type": "finding",
            "target_kind": roi.target_kind,
            "anchor_si_idx": roi.anchor_si_idx,
            "cited_result_ids": [r.result_id for r in recs],
            "interpretation": text,
            "confidence": conf,
            "needs_followup": bool(needs_followup),
            "reported_values": reported,
            "reported_values_source": "copied server-side from the simulation ledger",
            "claim_check": claim,
            "at": _now(),
        }
        self.findings = [f for f in self.findings if f["roi_id"] != roi.roi_id] + [finding]
        roi.status = "reported"
        self.emit("finding", finding)
        review = self._site_review(roi, recs, text)
        if review:
            self.emit("site_review", review)
        return {
            "status": "recorded",
            "roi_id": roi.roi_id,
            "claim_check": {"status": claim["status"], "unmatched": [c["text"] for c in claim["claims"] if not c["matched"]]},
            "note": "Numeric claims in your interpretation that do not match ledger values are flagged in the report." if claim["n_unmatched"] else "All numeric claims matched ledger values.",
            "budget": self.budget_state(),
        }

    def tool_commit_cutoff(self, result_id: Any, pair: Any, rationale: Any) -> Dict[str, Any]:
        rec = self.ledger.get(str(result_id))
        if rec is None:
            raise ParameterRejected("result_id", result_id, "an MD result id from the ledger")
        pr = require_choice("pair", pair, ("C-C", "Si-C", "Si-Si"))
        why = require_text("rationale", rationale)
        try:
            derived = derive_cutoff(rec, pr)
        except ValueError as exc:
            raise ParameterRejected("result_id", result_id, str(exc)) from None
        entry = {**derived, "roi_id": rec.roi_id, "rationale": why, "claim_check": check_claims(why, [rec], [derived]), "at": _now()}
        self.cutoffs.append(entry)
        self.emit("cutoff", entry)
        return {"status": "committed", **{k: v for k, v in entry.items() if k != "claim_check"}, "note": "cutoff_A was derived server-side from the MD ledger record."}

    def tool_finish_run(self, summary: Any) -> Dict[str, Any]:
        text = require_text("summary", summary, 20, 6000)
        self.final_summary = text
        self.final_claim_check = check_claims(text, self.ledger.records(), self.cutoffs)
        self.finished = True
        unreported = [r for r in self.rois_simulated() if self.rois[r].status != "reported"]
        return {
            "status": "finished",
            "claim_check": {"status": self.final_claim_check["status"], "unmatched": [c["text"] for c in self.final_claim_check["claims"] if not c["matched"]]},
            "simulated_rois_without_finding": unreported,
        }

    # ------------------------------------------------------------------ helpers
    def _roi(self, roi_id: Any) -> Roi:
        roi = self.rois.get(str(roi_id))
        if roi is None:
            raise ParameterRejected("roi_id", roi_id, f"one of {list(self.rois)}")
        return roi

    def _struct(self, structure_id: Any) -> BuiltStructure:
        st = self.structures.get(str(structure_id))
        if st is None:
            raise ParameterRejected("structure_id", structure_id, f"one of {list(self.structures)}")
        return st

    def _site_review(self, roi: Roi, recs: List[LedgerRecord], narrative: str) -> Optional[Dict[str, Any]]:
        """Benchmarks-compatible AgentSiteReview built only from ledger values."""
        if roi.anchor_si_idx is None:
            return None
        relax = next((r for r in reversed(recs) if r.kind == "relax"), None)
        if relax is None:
            return None
        site = next((s for s in relax.outputs.get("si_sites", []) if s["atom_idx"] == roi.anchor_si_idx), None)
        if site is None:
            return None
        bonds = site["bonds"]
        cov = sum(1 for b in bonds if b["bond_order_proxy"] >= 0.48)
        bridge = sum(1 for b in bonds if 0.24 <= b["bond_order_proxy"] < 0.48)
        broken = sum(1 for b in bonds if b["bond_order_proxy"] < 0.24)
        sic_cut = next((c for c in reversed(self.cutoffs) if c["roi_id"] == roi.roi_id and c["pair"] == "Si-C"), None)
        cc_cut = next((c for c in reversed(self.cutoffs) if c["roi_id"] == roi.roi_id and c["pair"] == "C-C"), None)
        sisi_cut = next((c for c in reversed(self.cutoffs) if c["roi_id"] == roi.roi_id and c["pair"] == "Si-Si"), None)
        committed = None
        if sic_cut:
            committed = {
                "siSiteClass": roi.label,
                "rCutCcA": cc_cut["cutoff_A"] if cc_cut else None,
                "rCutSicA": sic_cut["cutoff_A"],
                "rCutSisiA": sisi_cut["cutoff_A"] if sisi_cut else None,
                "switchingWidthA": None,
                "justification": sic_cut["rationale"],
            }
        return {
            "key": f"{self.frame_idx}:{roi.anchor_si_idx}",
            "frameIdx": self.frame_idx,
            "anchorSiIdx": roi.anchor_si_idx,
            "envClass": "agent_roi",
            "modelUsed": relax.model_label,
            "providerUsed": self.llm_meta.get("provider"),
            "anchorSiDzA": site["height_above_buffer_plane_A"],
            "energyGainEv": relax.outputs["energy_change_eV"],
            "recommendedSicCutA": sic_cut["cutoff_A"] if sic_cut else None,
            "covalentBonds3d": cov,
            "strainedBridges": bridge,
            "brokenPoreGaps": broken,
            "naiveAsymError": bool(bridge or broken),
            "classificationSummary": (
                f"{relax.backend.upper()} relax {relax.result_id}: Si height {site['height_above_buffer_plane_A']:+.3f} A, "
                f"{site['n_C_bonded_3D']} C bonded in 3D, mean Si-C {site['mean_SiC_bond_3D_A']} A"
            ),
            "committedCutoff": committed,
            "narrative": narrative,
            "reviewedAtIso": _now(),
            "simBackend": relax.backend,
            "ledgerResultIds": [r.result_id for r in recs],
            "roiId": roi.roi_id,
        }

    # ------------------------------------------------------------------ resume
    def restore_from_report(self, rep: Dict[str, Any]) -> None:
        """Rebuild ROIs, structures and the simulation ledger of a saved run so the agent can continue it.

        Structures are rebuilt from their saved parameters and must reproduce the saved structure_hash,
        and the ledger hash chain must verify; any mismatch raises ValueError and nothing is restored.
        """
        if self.rois or self.structures or self.ledger.records():
            raise ValueError("session already has state")
        frame = rep.get("frame") or {}
        if int(frame.get("frame_idx", -1)) != self.frame_idx:
            raise ValueError(f"saved run is on frame {frame.get('frame_idx')}, not frame {self.frame_idx}")
        saved_xy = np.asarray(frame.get("atoms_xy_A") or [], dtype=np.float64).reshape(-1, 2)
        if saved_xy.shape[0] != self.geo.n or list(frame.get("species") or []) != self.geo.species.tolist():
            raise ValueError("frameAtoms do not match the saved run's frame (atom count or species differ)")
        drift = float(np.max(np.abs(saved_xy - self.geo.xy))) if self.geo.n else 0.0
        if drift > 2e-3:
            raise ValueError(f"frameAtoms do not match the saved run's frame (positions differ by up to {drift:.4f} A)")
        try:
            rois: Dict[str, Roi] = {}
            for r in rep.get("rois") or []:
                x0, y0, x1, y1 = (float(v) for v in r["bounds_A"])
                rois[r["roi_id"]] = Roi(
                    roi_id=str(r["roi_id"]),
                    frame_idx=self.frame_idx,
                    x_min_A=x0,
                    y_min_A=y0,
                    x_max_A=x1,
                    y_max_A=y1,
                    target_kind=str(r["target_kind"]),
                    label=str(r.get("label") or r["roi_id"]),
                    rationale=str(r.get("rationale") or ""),
                    priority=int(r["priority"]),
                    anchor_si_idx=None if r.get("anchor_si_idx") is None else int(r["anchor_si_idx"]),
                    core_indices=[int(i) for i in r["core_atom_indices"]],
                    created_at=str(r.get("created_at") or _now()),
                    status=str(r.get("status") or "proposed"),
                )
            structures: Dict[str, BuiltStructure] = {}
            for sv in rep.get("structures") or []:
                roi = rois.get(sv["roi_id"])
                if roi is None:
                    raise ValueError(f"structure {sv['structure_id']} refers to unknown ROI {sv['roi_id']}")
                p = sv["params"]
                st = build_structure(
                    self.geo,
                    roi,
                    str(sv["structure_id"]),
                    p["buffer_width_A"],
                    p["z_seed_default_A"],
                    p.get("z_seed_overrides") or None,
                    p["vacuum_A"],
                    p["core_xy_mode"],
                    p["buffer_mode"],
                    sv.get("rationale") or "restored from saved run",
                    max(self.max_atoms, len(sv.get("atom_indices") or [])),
                )
                if st.structure_hash != sv["structure_hash"]:
                    raise ValueError(f"structure {st.structure_id} does not rebuild identically (hash mismatch)")
                if "xy_restraint_k_eV_A2" in p:
                    st.params["xy_restraint_k_eV_A2"] = p["xy_restraint_k_eV_A2"]
                st.created_at = str(sv.get("created_at") or st.created_at)
                structures[st.structure_id] = st
        except (KeyError, TypeError, ParameterRejected) as exc:
            raise ValueError(f"saved run cannot be restored: {exc}") from None
        self.ledger.restore(rep.get("ledger") or [])
        for rec in self.ledger.records():
            st = structures.get(rec.structure_id)
            if st is None or st.structure_hash != rec.structure_hash:
                self.ledger = SimulationLedger()
                raise ValueError(f"ledger record {rec.result_id} does not match a restored structure")
        self.rois = rois
        self.structures = structures
        self._roi_seq = max((int(k[3:]) for k in rois if k[3:].isdigit()), default=0)
        self._struct_seq = max((int(k[1:]) for k in structures if k[1:].isdigit()), default=0)
        self.findings = copy.deepcopy(rep.get("findings") or [])
        self.cutoffs = copy.deepcopy(rep.get("cutoffs") or [])
        self.rejections = copy.deepcopy(rep.get("rejections") or [])
        trace = rep.get("trace") or {}
        self.turns = copy.deepcopy(trace.get("turns") or [])
        self.tool_log = copy.deepcopy(trace.get("tool_log") or [])
        if not self.objective_note:
            self.objective_note = str(rep.get("objective_note") or "")
        self.resumed_from = str(rep.get("run_id") or "")

    def replay_events(self) -> None:
        """Emit restored state as the events a live run produces, so a client can rebuild its view."""
        for roi in self.rois.values():
            self.emit("roi", {**roi.as_dict(self.geo), "core_atom_indices": roi.core_indices})
        for st in self.structures.values():
            self.emit("structure", st.ui_payload())
        for rec in self.ledger.records():
            self.emit("ledger_record", self._ledger_ui(rec, self.structures[rec.structure_id]))
        for t in self.turns:
            self.emit("turn", t)
        for c in self.tool_log:
            self.emit("tool_call", {**c, "result": _shrink(c.get("result"), 4000)})
        for c in self.cutoffs:
            self.emit("cutoff", c)
        for f in self.findings:
            self.emit("finding", f)
            if f.get("type") == "finding" and f["roi_id"] in self.rois:
                recs = [r for r in (self.ledger.get(i) for i in f.get("cited_result_ids") or []) if r]
                review = self._site_review(self.rois[f["roi_id"]], recs, f.get("interpretation", ""))
                if review:
                    self.emit("site_review", review)

    # ------------------------------------------------------------------ report
    def report(self) -> Dict[str, Any]:
        integrity = self.ledger.verify()
        all_claims = [f["claim_check"] for f in self.findings] + [c["claim_check"] for c in self.cutoffs]
        if self.final_claim_check:
            all_claims.append(self.final_claim_check)
        unmatched = sum(c["n_unmatched"] for c in all_claims)
        sim_calls = [t for t in self.tool_log if t["tool"] in ("run_mace_relax", "run_mace_md")]
        reviews = []
        for f in self.findings:
            if f["type"] != "finding":
                continue
            roi = self.rois[f["roi_id"]]
            rv = self._site_review(roi, [self.ledger.get(r) for r in f["cited_result_ids"]], f["interpretation"])
            if rv:
                reviews.append(rv)
        return {
            "schema": "graphene-agent-report/1",
            "run_id": self.run_id,
            "resumed_from": self.resumed_from,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "status": "error" if self.error else ("complete" if self.finished else ("cancelled" if self.cancelled.is_set() else "incomplete")),
            "error": self.error,
            "llm": self.llm_meta,
            "frame": {
                "frame_idx": self.frame_idx,
                "angstrom_per_px": self.angstrom_per_px,
                "n_atoms": self.geo.n,
                "fov_A": round(self.geo.fov_A, 3),
                "atoms_xy_A": np.round(self.geo.xy, 3).tolist(),
                "species": self.geo.species.tolist(),
            },
            "objective_note": self.objective_note or None,
            "budget": self.budget_state(),
            "simulation_backend": self.backend_info,
            "mace_status": mace_status(),
            "frame_overview": self.overview,
            "rois": [
                {**r.as_dict(self.geo), "core_atom_indices": r.core_indices, "structures": [s.structure_id for s in self.structures.values() if s.roi_id == r.roi_id]}
                for r in self.rois.values()
            ],
            "structures": [{**s.ui_payload(), "rationale": s.rationale, "created_at": s.created_at} for s in self.structures.values()],
            "ledger": [r.public(include_arrays=True) for r in self.ledger.records()],
            "simulation_calls": [
                {
                    "turn": t["turn"],
                    "tool": t["tool"],
                    "arguments": t["arguments"],
                    "status": t["status"],
                    "result_id": t["result"].get("result_id") if isinstance(t["result"], dict) else None,
                    "duration_s": t["duration_s"],
                    "at": t["at"],
                }
                for t in sim_calls
            ],
            "findings": self.findings,
            "cutoffs": self.cutoffs,
            "site_reviews": reviews,
            "final_summary": self.final_summary,
            "final_claim_check": self.final_claim_check,
            "trace": {"turns": self.turns, "tool_log": self.tool_log},
            "rejections": self.rejections,
            "integrity": {
                **integrity,
                "llm_can_write_outputs": False,
                "reported_values_source": "simulation ledger (server-side copy)",
                "unmatched_numeric_claims": unmatched,
                "claim_check_status": "ok" if unmatched == 0 else "numeric_claim_mismatch",
                "rejected_parameter_calls": len(self.rejections),
            },
        }


def _shrink(obj: Any, limit: int) -> Any:
    s = json.dumps(obj, default=str)
    if len(s) <= limit:
        return obj
    return {"truncated_preview": s[:limit] + "…", "full_length": len(s)}


def tool_result_json(result: Any) -> str:
    s = json.dumps(result, default=str)
    if len(s) > MAX_TOOL_RESULT_CHARS:
        s = s[:MAX_TOOL_RESULT_CHARS] + '…"(truncated)'
    return s


_RAT = {"type": "string", "description": "Why you are making this call (recorded verbatim in the report)."}
_MODEL = {"type": "string", "enum": ["small", "medium", "large", "medium-mpa-0"], "description": "MACE-MP-0 model size."}

TOOL_SPECS: List[Dict[str, Any]] = [
    {
        "name": "get_frame_overview",
        "description": "Global statistics of the loaded HAADF-STEM frame (atom counts, projected bond-length stats, coordination and ring histograms, voids, HAADF intensity) plus your simulation budget and backend.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "scan_si_sites",
        "description": "Raw, unclassified geometric descriptors for every Si atom in the frame (2D neighbour distances, bonded counts, rings, void proximity, density, intensity). No oddity labels are given.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "scan_carbon_anomalies",
        "description": "Groups of carbon atoms that deviate from pristine graphene (coordination != 3, non-hexagonal rings, outlier projected C-C bonds, void rims), with bounding boxes. Raw flags only.",
        "parameters": {"type": "object", "properties": {"max_regions": {"type": "integer", "description": "1-60"}}},
    },
    {
        "name": "inspect_region",
        "description": "List every atom (index, species, xy, 2D bonds, rings) inside a rectangle (each side <= 40 A).",
        "parameters": {
            "type": "object",
            "properties": {k: {"type": "number"} for k in ("x_min_A", "y_min_A", "x_max_A", "y_max_A")},
            "required": ["x_min_A", "y_min_A", "x_max_A", "y_max_A"],
        },
    },
    {
        "name": "propose_roi",
        "description": "Register a region of interest (core rectangle, sides 3-40 A) that you judge ambiguous enough to need simulation. Can target a Si site, an anomalous carbon region, or both.",
        "parameters": {
            "type": "object",
            "properties": {
                "x_min_A": {"type": "number"},
                "y_min_A": {"type": "number"},
                "x_max_A": {"type": "number"},
                "y_max_A": {"type": "number"},
                "target_kind": {"type": "string", "enum": ["si_site", "carbon_region", "mixed"]},
                "priority": {"type": "integer", "description": "1 (highest) to 5"},
                "label": {"type": "string"},
                "rationale": _RAT,
            },
            "required": ["x_min_A", "y_min_A", "x_max_A", "y_max_A", "target_kind", "priority", "rationale"],
        },
    },
    {
        "name": "skip_roi",
        "description": "Mark a proposed ROI as not worth simulating, with reasoning.",
        "parameters": {"type": "object", "properties": {"roi_id": {"type": "string"}, "rationale": _RAT}, "required": ["roi_id", "rationale"]},
    },
    {
        "name": "build_structure",
        "description": (
            "Build the exact atomic structure for an ROI: all atoms inside the core rectangle expanded by buffer_width_A. "
            "You choose the buffer width, initial out-of-plane z seed for Si in the core (default and per-atom overrides), vacuum, "
            "and constraints. Out-of-range values are rejected. Atoms in the structure are exactly what the simulator receives."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "roi_id": {"type": "string"},
                "buffer_width_A": {"type": "number", "description": f"{PARAM_BOUNDS['buffer_width_A'][0]}-{PARAM_BOUNDS['buffer_width_A'][1]} A of context around the core"},
                "z_seed_default_A": {"type": "number", "description": "initial z of core Si atoms relative to the graphene plane, -2 to 2 A (C starts at 0, so a perfectly flat all-carbon structure is a stationary point: use z_seed_overrides to perturb C atoms)"},
                "z_seed_overrides": {
                    "type": "array",
                    "description": "optional per-atom initial z (frame atom indices inside the structure)",
                    "items": {"type": "object", "properties": {"atom_idx": {"type": "integer"}, "z_A": {"type": "number"}}, "required": ["atom_idx", "z_A"]},
                },
                "vacuum_A": {"type": "number", "description": "cell height, 8-30 A"},
                "core_xy_mode": {"type": "string", "enum": ["fixed", "restrained", "free"], "description": "fixed: core x,y locked to observed STEM columns, only z relaxes"},
                "xy_restraint_k_eV_A2": {"type": "number", "description": "spring constant when core_xy_mode=restrained (0.1-100)"},
                "buffer_mode": {"type": "string", "enum": ["fixed", "z_only", "free"], "description": "constraint on the buffer atoms"},
                "rationale": _RAT,
            },
            "required": ["roi_id", "buffer_width_A", "z_seed_default_A", "vacuum_A", "core_xy_mode", "buffer_mode", "rationale"],
        },
    },
    {
        "name": "run_mace_relax",
        "description": "Geometry optimisation of a built structure with the simulation backend (MACE-MP-0 via ASE). Results go into an immutable ledger and are returned with a result_id.",
        "parameters": {
            "type": "object",
            "properties": {
                "structure_id": {"type": "string"},
                "model": _MODEL,
                "fmax_eV_A": {"type": "number", "description": "0.005-0.5"},
                "max_steps": {"type": "integer", "description": "5-3000"},
                "optimizer": {"type": "string", "enum": ["FIRE", "BFGS"]},
                "rationale": _RAT,
            },
            "required": ["structure_id", "rationale"],
        },
    },
    {
        "name": "run_mace_md",
        "description": "Langevin NVT molecular dynamics of a built structure (optionally starting from a relax result). Returns thermal bond-length statistics per pair type and Si height dynamics. Results go into the immutable ledger.",
        "parameters": {
            "type": "object",
            "properties": {
                "structure_id": {"type": "string"},
                "start_from_result_id": {"type": "string"},
                "model": _MODEL,
                "temperature_K": {"type": "number", "description": "10-3000"},
                "steps": {"type": "integer", "description": "20-50000"},
                "timestep_fs": {"type": "number", "description": "0.1-2.0"},
                "friction_per_fs": {"type": "number", "description": "0.001-0.2"},
                "sample_every": {"type": "integer", "description": "1-500"},
                "seed": {"type": "integer"},
                "rationale": _RAT,
            },
            "required": ["structure_id", "temperature_K", "steps", "rationale"],
        },
    },
    {
        "name": "get_result",
        "description": "Re-read a ledger record (summary, tracked bond pairs, or energy/temperature trace).",
        "parameters": {
            "type": "object",
            "properties": {"result_id": {"type": "string"}, "detail": {"type": "string", "enum": ["summary", "tracked_pairs", "energy_trace"]}},
            "required": ["result_id"],
        },
    },
    {
        "name": "commit_cutoff",
        "description": "Commit a bond cutoff for a pair type derived SERVER-SIDE from an MD ledger record (max bonded mu+3sigma, or midpoint to the nearest non-bonded mu-3sigma). You do not supply the number.",
        "parameters": {
            "type": "object",
            "properties": {"result_id": {"type": "string"}, "pair": {"type": "string", "enum": ["C-C", "Si-C", "Si-Si"]}, "rationale": _RAT},
            "required": ["result_id", "pair", "rationale"],
        },
    },
    {
        "name": "submit_roi_finding",
        "description": "Report the outcome for an ROI by citing ledger result ids and giving your interpretation. Reported values are copied from the ledger by the server; numbers you write are checked against the ledger and mismatches are flagged.",
        "parameters": {
            "type": "object",
            "properties": {
                "roi_id": {"type": "string"},
                "cited_result_ids": {"type": "array", "items": {"type": "string"}},
                "interpretation": {"type": "string"},
                "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                "needs_followup": {"type": "boolean"},
            },
            "required": ["roi_id", "cited_result_ids", "interpretation", "confidence"],
        },
    },
    {
        "name": "finish_run",
        "description": "End the run with an overall summary. Call once, after submitting findings for every simulated ROI.",
        "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]},
    },
]
TOOL_NAMES = {t["name"] for t in TOOL_SPECS}


def system_prompt(session: AgentSession) -> str:
    b = session.budget_state()
    backend = session.backend_info["backend"]
    backend_line = (
        "Simulations use MACE-MP-0 (a universal machine-learned interatomic potential) through ASE."
        if backend == "mace"
        else "MACE is NOT available on this server; simulations use an analytical Morse SURROGATE (see get_frame_overview.simulation_backend). Say so in your findings and lower your confidence accordingly."
    )
    return (
        "You are an autonomous computational microscopist analysing one HAADF-STEM frame of Si-doped graphene. "
        "You only observe 2D projected atomic-column positions and Si/C labels (and HAADF intensity); out-of-plane z is unknown.\n\n"
        "Your responsibilities:\n"
        "1. Survey the frame (get_frame_overview, scan_si_sites, scan_carbon_anomalies, inspect_region). No site is pre-labelled; YOU decide which Si sites "
        "or carbon regions are genuinely ambiguous from 2D data alone (e.g. projected bonds inconsistent with planar geometry, unusual coordination, "
        "pore edges, Si-Si proximity, non-hexagonal rings, amorphous patches). Most Si sites are expected to be ordinary; do not simulate everything.\n"
        "2. For each ambiguous region, propose_roi with a rationale, then build_structure choosing the buffer width, initial Si z seed, vacuum and "
        "constraints yourself. Justify each choice.\n"
        "3. Run run_mace_relax and/or run_mace_md with parameters you choose (temperature, steps, fmax ...). Inspect the results and iterate if needed "
        "(e.g. re-seed z to test for a second minimum, or enlarge the buffer to check convergence).\n"
        "4. Report with submit_roi_finding citing result ids. Optionally commit_cutoff from MD results. Finish with finish_run.\n\n"
        "Integrity rules (enforced by the server):\n"
        "- Simulation outputs are immutable ledger values. You cannot supply or modify output numbers; findings and cutoffs copy values from the ledger.\n"
        "- Any number you write in interpretations is checked against the ledger; mismatches are flagged in the public report. Quote values exactly or not at all.\n"
        "- Out-of-range parameters are rejected (not clamped); read the error and retry with valid values.\n\n"
        f"{backend_line}\n"
        f"Budget: at most {b['max_rois_simulated']} ROIs may be simulated this run, at most {b['max_sims_per_roi']} simulation calls per ROI, "
        f"and at most {b['max_atoms_per_structure']} atoms per structure. MD cost scales with atoms x steps; keep structures and step counts proportionate.\n"
        "Every action tool requires a 'rationale'. Keep reasoning concise and physical."
    )


def _fmt_outputs(rec: LedgerRecord) -> str:
    o = rec.outputs
    if rec.kind == "relax":
        bits = [
            "converged" if o.get("converged") else "NOT converged",
            f"dE {o.get('energy_change_eV')} eV",
            f"final fmax {o.get('final_fmax_eV_A')} eV/A",
        ]
    else:
        bits = [f"mean T {o.get('mean_temperature_K')} K", f"{o.get('simulated_time_fs')} fs"]
    return ", ".join(bits)


def resume_user_prompt(session: AgentSession) -> str:
    """Briefing for a fresh LLM conversation that continues a restored run."""
    o = session.overview
    b = session.budget_state()
    out = [
        f"You are RESUMING run {session.resumed_from} on frame {session.frame_idx} ({o['n_atoms']} columns: {o['n_C']} C, {o['n_Si']} Si; "
        f"FOV {o['fov_A']} A). The previous conversation ended; the server restored its state from the saved report and verified it "
        "(ledger hash chain intact, every structure rebuilt identically).",
        f"Budget now: {b['rois_simulated']}/{b['max_rois_simulated']} ROIs simulated, {b['simulations_run']} simulations in the ledger, "
        f"at most {b['max_sims_per_roi']} simulation calls per ROI.",
        "",
        "ROIs:",
    ]
    for roi in session.rois.values():
        out.append(
            f"- {roi.roi_id} [{roi.status}] {roi.target_kind} P{roi.priority} bounds "
            f"[{roi.x_min_A}, {roi.y_min_A}, {roi.x_max_A}, {roi.y_max_A}] A, anchor Si {roi.anchor_si_idx}: {roi.rationale[:200]}"
        )
    if session.structures:
        out += ["", "Structures:"]
        for st in session.structures.values():
            p = st.params
            out.append(
                f"- {st.structure_id} for {st.roi_id}: {st.n_atoms} atoms, buffer {p['buffer_width_A']} A, z0 {p['z_seed_default_A']} A, "
                f"xy {p['core_xy_mode']}, buffer {p['buffer_mode']}"
            )
    if session.ledger.records():
        out += ["", "Ledger results (immutable; cite these ids):"]
        for rec in session.ledger.records():
            out.append(f"- {rec.result_id} {rec.kind} {rec.structure_id}/{rec.roi_id}: {_fmt_outputs(rec)}")
    if session.findings:
        out += ["", "Findings already submitted:"]
        for f in session.findings:
            extra = f" ({f.get('confidence')}, cites {', '.join(f.get('cited_result_ids') or [])})" if f["type"] == "finding" else ""
            out.append(f"- {f['roi_id']}: {f['type']}{extra}")
    if session.cutoffs:
        out += ["", "Committed cutoffs: " + "; ".join(f"{c.get('pair')} = {c.get('cutoff_A')} A from {c.get('source_result_id')}" for c in session.cutoffs)]
    recent = [t for t in session.turns if t.get("assistant_text")][-2:]
    if recent:
        out += ["", "Your last notes before the stop:"]
        for t in recent:
            out.append(f"- turn {t['turn']}: " + " ".join(t["assistant_text"])[:600])
    note = f" User note: {session.objective_note}" if session.objective_note else ""
    out += [
        "",
        "Continue the workflow: do not repeat simulations already in the ledger; submit findings for simulated ROIs that lack one; "
        "propose and simulate further ROIs only if warranted and within budget; then call finish_run. "
        "Use get_result for full details of any listed result." + note,
    ]
    return "\n".join(out)


def initial_user_prompt(session: AgentSession) -> str:
    o = session.overview
    note = f"\nUser note: {session.objective_note}" if session.objective_note else ""
    return (
        f"Frame {session.frame_idx} is loaded: {o['n_atoms']} atomic columns ({o['n_C']} C, {o['n_Si']} Si), "
        f"field of view {o['fov_A']} A at {o['scale_A_per_px']} A/px. Identify the regions that need simulation, run them, "
        f"and report findings backed by ledger result ids.{note}"
    )
