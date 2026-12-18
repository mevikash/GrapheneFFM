"""Tests for the agentic MACE workflow: perception, ROI/structure validation, ledger integrity,
claim checking, server-side cutoffs, and a scripted end-to-end run on the surrogate backend."""

from __future__ import annotations

import json
import math
import os
import sys
import unittest
from pathlib import Path

PYTHON_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = PYTHON_DIR.parent
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

try:
    import ase  # noqa: F401

    HAS_ASE = True
except ImportError:
    HAS_ASE = False

from graphene_lab.agent.ledger import SimulationLedger, check_claims, derive_cutoff
from graphene_lab.agent.loop import LlmClient, ToolCall, run_agent
from graphene_lab.agent.perception import FrameGeometry, si_descriptors
from graphene_lab.agent.report import render_html
from graphene_lab.agent.session import AgentSession
from graphene_lab.agent.structures import ParameterRejected, build_structure, make_roi


def _frame(idx: int = 0):
    payload = json.loads((ROOT_DIR / "public" / "data" / "stem_coords.json").read_text(encoding="utf-8"))
    s = int(payload.get("stride", 3))
    flat = payload["frames"][idx]
    return [{"row": flat[k], "col": flat[k + 1], "species": 1 if flat[k + 2] >= 0.5 else 0} for k in range(0, len(flat), s)]


APX = 0.15691


class PerceptionAndStructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.geo = FrameGeometry.from_columns(_frame(0), APX, 0)

    def test_si_descriptors_have_no_labels(self) -> None:
        d = si_descriptors(self.geo)
        self.assertEqual(d["n_Si"], int((self.geo.species == 1).sum()))
        blob = json.dumps(d)
        for banned in ("isOddity", "envClass", "pore_edge_asym", "is_oddity", "env_class"):
            self.assertNotIn(banned, blob)

    def test_out_of_range_parameters_are_rejected_not_clamped(self) -> None:
        si = int(next(i for i in range(self.geo.n) if self.geo.species[i] == 1 and self.geo.edge_distance(i) > 12))
        x, y = self.geo.xy[si]
        roi = make_roi(self.geo, "ROI01", x - 3, y - 3, x + 3, y + 3, "si_site", "t", "testing a silicon site here", 1)
        with self.assertRaises(ParameterRejected) as ctx:
            build_structure(self.geo, roi, "S1", 50.0, 0.5, None, 15.0, "fixed", "fixed", "a valid rationale text", 400)
        self.assertEqual(ctx.exception.param, "buffer_width_A")
        with self.assertRaises(ParameterRejected):
            build_structure(self.geo, roi, "S1", 4.0, 9.0, None, 15.0, "fixed", "fixed", "a valid rationale text", 400)
        with self.assertRaises(ParameterRejected):
            build_structure(self.geo, roi, "S1", 4.0, 0.5, None, 15.0, "sideways", "fixed", "a valid rationale text", 400)
        with self.assertRaises(ParameterRejected):
            make_roi(self.geo, "ROI02", x - 30, y - 30, x + 30, y + 30, "si_site", "t", "too large a box for test", 1)

    def test_structure_atoms_are_exactly_core_plus_buffer(self) -> None:
        si = int(next(i for i in range(self.geo.n) if self.geo.species[i] == 1 and self.geo.edge_distance(i) > 12))
        x, y = self.geo.xy[si]
        roi = make_roi(self.geo, "ROI01", x - 3, y - 3, x + 3, y + 3, "si_site", "t", "testing a silicon site here", 1)
        st = build_structure(self.geo, roi, "S1", 4.0, 0.7, [{"atom_idx": si, "z_A": 1.1}], 15.0, "fixed", "z_only", "a valid rationale text", 400)
        expected = set(self.geo.indices_in_rect(x - 7, y - 7, x + 7, y + 7).tolist())
        self.assertEqual(set(st.indices), expected)
        self.assertEqual(st.roles[st.indices.index(si)], "anchor_si")
        z_seed = st.ui_payload()["z_seed_A"][st.indices.index(si)]
        self.assertAlmostEqual(z_seed, 1.1, places=4)
        for k, i in enumerate(st.indices):
            if st.roles[k] == "buffer":
                self.assertAlmostEqual(st.ui_payload()["z_seed_A"][k], 0.0)


class LedgerTests(unittest.TestCase):
    def _md_record(self, ledger: SimulationLedger):
        outputs = {"pair_stats": {"Si-C": {"bonded_max_mu_plus_3sigma_A": 2.01, "nonbonded_min_mu_minus_3sigma_A": 2.41, "n_bonded_pairs": 3}}, "mean_temperature_K": 598.4}
        return ledger.append("md", "ROI01", "S01", "h" * 64, "surrogate", "m", {"temperature_K": 600.0}, outputs, {}, "why")

    def test_hash_chain_detects_tampering(self) -> None:
        ledger = SimulationLedger()
        self._md_record(ledger)
        self._md_record(ledger)
        self.assertTrue(ledger.verify()["chain_ok"])
        object.__setattr__(ledger.records()[0], "outputs", {"pair_stats": {}, "mean_temperature_K": 1.0})
        v = ledger.verify()
        self.assertFalse(v["chain_ok"])
        self.assertIn("R001", v["tampered"])

    def test_cutoff_is_derived_from_ledger(self) -> None:
        ledger = SimulationLedger()
        rec = self._md_record(ledger)
        c = derive_cutoff(rec, "Si-C")
        self.assertAlmostEqual(c["cutoff_A"], 2.21, places=4)
        self.assertEqual(c["source_result_id"], "R001")
        with self.assertRaises(ValueError):
            derive_cutoff(rec, "C-C")

    def test_claim_checker_flags_invented_numbers(self) -> None:
        ledger = SimulationLedger()
        rec = self._md_record(ledger)
        ok = check_claims("Mean temperature 598.4 K and Si-C upper bound 2.01 Å.", [rec])
        self.assertEqual(ok["status"], "ok")
        bad = check_claims("The Si sits 1.37 Å above the plane at 598 K.", [rec])
        self.assertEqual(bad["status"], "numeric_claim_mismatch")
        self.assertEqual([c["text"] for c in bad["claims"] if not c["matched"]], ["1.37 Å"])


class ScriptedClient(LlmClient):
    """Deterministic fake LLM that exercises the full tool surface, including a rejection."""

    provider = "scripted"
    model = "scripted-v1"

    def __init__(self, si_idx: int, x: float, y: float) -> None:
        self.si, self.x, self.y = si_idx, x, y
        self.step_n = 0
        self.last: dict = {}

    def start(self, system, user, tools):
        self.tools = {t["name"] for t in tools}

    def step(self, results):
        for c, r in results:
            self.last[c.name] = json.loads(r)
        self.step_n += 1
        n = self.step_n
        x, y = self.x, self.y
        if n == 1:
            return ["Surveying the frame."], [ToolCall("1", "get_frame_overview", {}), ToolCall("2", "scan_si_sites", {}), ToolCall("3", "scan_carbon_anomalies", {"max_regions": 5})]
        if n == 2:
            return ["This Si looks ambiguous."], [ToolCall("4", "propose_roi", {"x_min_A": x - 3, "y_min_A": y - 3, "x_max_A": x + 3, "y_max_A": y + 3, "target_kind": "si_site", "priority": 1, "rationale": "Projected Si-C bonds are short; buckling ambiguous."})]
        if n == 3:
            return ["Try an overly large buffer first."], [ToolCall("5", "build_structure", {"roi_id": "ROI01", "buffer_width_A": 99, "z_seed_default_A": 0.8, "vacuum_A": 16, "core_xy_mode": "fixed", "buffer_mode": "fixed", "rationale": "Large context to avoid edge effects."})]
        if n == 4:
            assert self.last["build_structure"]["error"] == "parameter_rejected"
            return ["Rejected; use 4 A."], [ToolCall("6", "build_structure", {"roi_id": "ROI01", "buffer_width_A": 4.0, "z_seed_default_A": 0.8, "vacuum_A": 16, "core_xy_mode": "fixed", "buffer_mode": "z_only", "rationale": "4 A buffer keeps the cell small; seed Si above plane."})]
        if n == 5:
            return ["Relax."], [ToolCall("7", "run_mace_relax", {"structure_id": "S01", "model": "small", "fmax_eV_A": 0.05, "max_steps": 60, "rationale": "Find the z minimum with xy locked."})]
        if n == 6:
            rid = self.last["run_mace_relax"]["result_id"]
            return ["MD from relaxed geometry."], [ToolCall("8", "run_mace_md", {"structure_id": "S01", "start_from_result_id": rid, "model": "small", "temperature_K": 300, "steps": 60, "timestep_fs": 0.5, "sample_every": 2, "rationale": "Thermal Si-C fluctuations."})]
        if n == 7:
            rid = self.last["run_mace_md"]["result_id"]
            return ["Commit Si-C cutoff."], [ToolCall("9", "commit_cutoff", {"result_id": rid, "pair": "Si-C", "rationale": "From MD statistics."})]
        if n == 8:
            relax_rid = self.last["run_mace_relax"]["result_id"]
            md_rid = self.last["run_mace_md"]["result_id"]
            h = None
            for s in self.last["run_mace_relax"]["outputs"]["si_sites"]:
                if s["atom_idx"] == self.si:
                    h = s["height_above_buffer_plane_A"]
            text = f"Si relaxed to a height of {h} Å above the plane; it sits 9.99 Å too high (invented)."
            return ["Report."], [ToolCall("10", "submit_roi_finding", {"roi_id": "ROI01", "cited_result_ids": [relax_rid, md_rid], "interpretation": text, "confidence": "medium"})]
        if n == 9:
            return ["Done."], [ToolCall("11", "finish_run", {"summary": "One ambiguous Si site simulated and reported with ledger citations."})]
        return ["bye"], []

    def nudge(self, text):
        pass


class ResumeClient(LlmClient):
    """Fake LLM for a resumed run: checks the briefing, then simulates and reports one new ROI."""

    provider = "scripted"
    model = "scripted-resume"

    def __init__(self, x: float, y: float) -> None:
        self.x, self.y = x, y
        self.step_n = 0
        self.last: dict = {}
        self.briefing = ""

    def start(self, system, user, tools):
        self.briefing = user

    def step(self, results):
        for c, r in results:
            self.last[c.name] = json.loads(r)
        self.step_n += 1
        n, x, y = self.step_n, self.x, self.y
        if n == 1:
            return ["Picking up where the previous run stopped."], [ToolCall("1", "propose_roi", {"x_min_A": x - 3, "y_min_A": y - 3, "x_max_A": x + 3, "y_max_A": y + 3, "target_kind": "si_site", "priority": 2, "rationale": "Second Si site not yet simulated."})]
        if n == 2:
            roi = self.last["propose_roi"]["roi_id"]
            return ["Build."], [ToolCall("2", "build_structure", {"roi_id": roi, "buffer_width_A": 4.0, "z_seed_default_A": 0.8, "vacuum_A": 16, "core_xy_mode": "fixed", "buffer_mode": "z_only", "rationale": "Same recipe as the first ROI."})]
        if n == 3:
            sid = self.last["build_structure"]["structure_id"]
            return ["Relax."], [ToolCall("3", "run_mace_relax", {"structure_id": sid, "model": "small", "fmax_eV_A": 0.05, "max_steps": 60, "rationale": "Find the z minimum."})]
        if n == 4:
            rec = self.last["run_mace_relax"]
            return ["Report."], [ToolCall("4", "submit_roi_finding", {"roi_id": rec["roi_id"], "cited_result_ids": [rec["result_id"]], "interpretation": "Relaxed geometry recorded for the second Si site; see the cited ledger record.", "confidence": "low"})]
        if n == 5:
            return ["Done."], [ToolCall("5", "finish_run", {"summary": "Resumed run added a second Si site with ledger citations."})]
        return ["bye"], []

    def nudge(self, text):
        pass


@unittest.skipUnless(HAS_ASE, "ASE not installed")
class EndToEndTests(unittest.TestCase):
    def test_scripted_run_on_surrogate(self) -> None:
        os.environ["GRAPHENE_SIM_BACKEND"] = "surrogate"
        frame = _frame(0)
        events = []
        sess = AgentSession(frame, APX, 0, max_rois=2, max_sims_per_roi=3, max_atoms=300, emit=lambda e, p: events.append(e), backend="surrogate")
        si = int(next(i for i in range(sess.geo.n) if sess.geo.species[i] == 1 and sess.geo.edge_distance(i) > 12))
        x, y = sess.geo.xy[si]
        rep = run_agent(sess, ScriptedClient(si, float(x), float(y)), max_turns=20)

        self.assertEqual(rep["status"], "complete", rep.get("error"))
        self.assertEqual(rep["llm"]["stop_reason"], "finished")
        self.assertEqual(rep["simulation_backend"]["backend"], "surrogate")
        self.assertIn("NOT MACE", rep["simulation_backend"]["description"])
        self.assertEqual(len(rep["ledger"]), 2)
        self.assertTrue(rep["integrity"]["chain_ok"])
        self.assertEqual(rep["integrity"]["rejected_parameter_calls"], 1)
        self.assertEqual(rep["rejections"][0]["param"], "buffer_width_A")

        finding = rep["findings"][0]
        relax_out = rep["ledger"][0]["outputs"]
        self.assertEqual(finding["reported_values"]["R001"]["outputs"], relax_out)
        unmatched = [c["text"] for c in finding["claim_check"]["claims"] if not c["matched"]]
        self.assertEqual(unmatched, ["9.99 Å"])
        self.assertGreaterEqual(rep["integrity"]["unmatched_numeric_claims"], 1)

        cut = rep["cutoffs"][0]
        self.assertEqual(cut["source_result_id"], "R002")
        md_stats = rep["ledger"][1]["outputs"]["pair_stats"]["Si-C"]
        self.assertGreaterEqual(cut["cutoff_A"], md_stats["bonded_max_mu_plus_3sigma_A"])

        self.assertEqual(len(rep["site_reviews"]), 1)
        rv = rep["site_reviews"][0]
        self.assertEqual(rv["anchorSiIdx"], si)
        self.assertEqual(rv["recommendedSicCutA"], cut["cutoff_A"])
        self.assertEqual(rv["simBackend"], "surrogate")

        for ev in ("roi", "structure", "ledger_record", "rejection", "finding", "cutoff", "site_review"):
            self.assertIn(ev, events)
        html = render_html(rep)
        self.assertIn("SURROGATE (not MACE)", html)
        self.assertIn("R002", html)
        self.assertIn("9.99", html)
        json.dumps(rep, default=str)

    def test_budget_blocks_extra_rois(self) -> None:
        frame = _frame(0)
        sess = AgentSession(frame, APX, 0, max_rois=1, max_sims_per_roi=1, max_atoms=300, backend="surrogate")
        sis = [i for i in range(sess.geo.n) if sess.geo.species[i] == 1 and sess.geo.edge_distance(i) > 12][:2]
        ids = []
        for k, si in enumerate(sis):
            x, y = sess.geo.xy[si]
            r = sess.execute("propose_roi", {"x_min_A": x - 3, "y_min_A": y - 3, "x_max_A": x + 3, "y_max_A": y + 3, "target_kind": "si_site", "priority": 1, "rationale": "budget test roi"}, 1)
            b = sess.execute("build_structure", {"roi_id": r["roi_id"], "buffer_width_A": 3.0, "z_seed_default_A": 0.5, "vacuum_A": 14, "core_xy_mode": "fixed", "buffer_mode": "fixed", "rationale": "budget test build"}, 1)
            ids.append(b["structure_id"])
        ok = sess.execute("run_mace_relax", {"structure_id": ids[0], "max_steps": 10, "rationale": "first relax within budget"}, 2)
        self.assertIn("result_id", ok)
        again = sess.execute("run_mace_relax", {"structure_id": ids[0], "max_steps": 10, "rationale": "second call on same roi"}, 3)
        self.assertEqual(again["error"], "budget")
        other = sess.execute("run_mace_relax", {"structure_id": ids[1], "max_steps": 10, "rationale": "second roi over budget"}, 3)
        self.assertEqual(other["error"], "budget")
        self.assertEqual(len(sess.ledger.records()), 1)


def _has_mace() -> bool:
    if not HAS_ASE:
        return False
    from graphene_lab.agent.simulation import mace_status

    return bool(mace_status()["mace"])


@unittest.skipUnless(_has_mace(), "mace-torch not importable")
class MaceReproducibilityTests(unittest.TestCase):
    def test_mace_md_is_reproducible(self) -> None:
        """Same structure + seed + float64 must give identical ledger outputs (wall time aside)."""
        from unittest import mock

        with mock.patch.dict(os.environ, {"MACE_DTYPE": os.environ.get("MACE_DTYPE", "float64")}):
            sess = AgentSession(_frame(0), APX, 0, max_rois=1, max_sims_per_roi=3, max_atoms=300, backend="mace")
            si = int(next(i for i in range(sess.geo.n) if sess.geo.species[i] == 1 and sess.geo.edge_distance(i) > 12))
            x, y = sess.geo.xy[si]
            r = sess.execute("propose_roi", {"x_min_A": x - 3, "y_min_A": y - 3, "x_max_A": x + 3, "y_max_A": y + 3, "target_kind": "si_site", "priority": 1, "rationale": "reproducibility test roi"}, 1)
            b = sess.execute("build_structure", {"roi_id": r["roi_id"], "buffer_width_A": 3.0, "z_seed_default_A": 0.8, "vacuum_A": 14, "core_xy_mode": "fixed", "buffer_mode": "z_only", "rationale": "reproducibility test build"}, 1)
            md = {"structure_id": b["structure_id"], "model": "small", "temperature_K": 300, "steps": 60, "timestep_fs": 0.5, "sample_every": 2, "seed": 7, "rationale": "repeat with identical seed"}
            first = sess.execute("run_mace_md", md, 2)
            second = sess.execute("run_mace_md", md, 3)

        self.assertIn("result_id", first, first)
        self.assertIn("result_id", second, second)
        recs = sess.ledger.records()
        self.assertEqual(recs[0].backend, "mace")
        a, c = (dict(rec.outputs) for rec in recs)
        a.pop("wall_time_s"), c.pop("wall_time_s")
        self.assertEqual(a, c)
        self.assertEqual(recs[0].arrays, recs[1].arrays)


@unittest.skipUnless(HAS_ASE, "ASE not installed")
class HttpServerTests(unittest.TestCase):
    def test_sse_run_and_report_downloads(self) -> None:
        import http.server
        import tempfile
        import threading
        import urllib.request
        from unittest import mock

        from graphene_lab.agent import server as srv

        frame = _frame(0)
        probe = FrameGeometry.from_columns(frame, APX, 0)
        si = int(next(i for i in range(probe.n) if probe.species[i] == 1 and probe.edge_distance(i) > 12))
        x, y = map(float, probe.xy[si])
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(srv, "RUNS_DIR", Path(tmp)), mock.patch.object(
            srv, "make_client", lambda *a, **k: ScriptedClient(si, x, y)
        ), mock.patch.dict(os.environ, {"GRAPHENE_SIM_BACKEND": "surrogate"}):
            httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), srv.AgentHandler)
            th = threading.Thread(target=httpd.serve_forever, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            try:
                health = json.loads(urllib.request.urlopen(f"{base}/api/agent/health").read())
                self.assertEqual(health["backend"], "surrogate")
                body = json.dumps({"frameAtoms": frame, "angstromPerPx": APX, "frameIdx": 0, "maxRois": 2, "llm": {"provider": "gemini"}}).encode()
                req = urllib.request.Request(f"{base}/api/agent/run-stream", data=body, headers={"Content-Type": "application/json"})
                raw = urllib.request.urlopen(req, timeout=120).read().decode()
                events = [blk.split("\n")[0][7:] for blk in raw.split("\n\n") if blk.startswith("event: ")]
                self.assertIn("run_started", events)
                self.assertIn("ledger_record", events)
                self.assertEqual(events[-1], "complete")
                done = json.loads(raw.strip().split("\n\n")[-1].split("data: ", 1)[1])
                rj = json.loads(urllib.request.urlopen(base + done["report_json_url"]).read())
                self.assertEqual(rj["run_id"], done["run_id"])
                self.assertTrue(rj["integrity"]["chain_ok"])
                rh = urllib.request.urlopen(base + done["report_html_url"]).read().decode()
                self.assertIn("<svg", rh)
                runs = json.loads(urllib.request.urlopen(f"{base}/api/agent/runs").read())["runs"]
                listed = next(r for r in runs if r["run_id"] == done["run_id"])
                self.assertEqual(listed["status"], "complete")
                self.assertEqual(listed["frame_idx"], 0)
                self.assertGreater(listed["n_rois"], 0)
                state = json.loads(urllib.request.urlopen(f"{base}/api/agent/runs/{done['run_id']}/state").read())
                self.assertEqual(state["run_id"], done["run_id"])
                self.assertEqual(len(state["ledger"]), len(rj["ledger"]))
                self.assertIn("tool_log", state["trace"])
                with self.assertRaises(urllib.error.HTTPError) as missing:
                    urllib.request.urlopen(f"{base}/api/agent/runs/run_does_not_exist/state")
                self.assertEqual(missing.exception.code, 404)
                bad = urllib.request.Request(f"{base}/api/agent/run-stream", data=b'{"frameAtoms": []}', headers={"Content-Type": "application/json"})
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(bad)
                self.assertEqual(ctx.exception.code, 400)
            finally:
                httpd.shutdown()

    def test_resume_saved_run(self) -> None:
        import http.server
        import shutil
        import tempfile
        import threading
        import urllib.error
        import urllib.request
        from unittest import mock

        from graphene_lab.agent import server as srv

        frame = _frame(0)
        probe = FrameGeometry.from_columns(frame, APX, 0)
        sis = [i for i in range(probe.n) if probe.species[i] == 1 and probe.edge_distance(i) > 12]
        x, y = map(float, probe.xy[sis[0]])
        si2 = next(i for i in sis if math.hypot(float(probe.xy[i, 0]) - x, float(probe.xy[i, 1]) - y) > 12)
        x2, y2 = map(float, probe.xy[si2])
        resume_client = ResumeClient(x2, y2)
        clients = [ScriptedClient(int(sis[0]), x, y), resume_client]

        def post(base, body):
            req = urllib.request.Request(f"{base}/api/agent/run-stream", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            raw = urllib.request.urlopen(req, timeout=120).read().decode()
            blocks = [b for b in raw.split("\n\n") if b.startswith("event: ")]
            return [(b.split("\n")[0][7:], json.loads(b.split("data: ", 1)[1])) for b in blocks]

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(srv, "RUNS_DIR", Path(tmp)), mock.patch.object(
            srv, "make_client", lambda *a, **k: clients.pop(0) if len(clients) > 1 else clients[0]
        ), mock.patch.dict(os.environ, {"GRAPHENE_SIM_BACKEND": "surrogate"}):
            httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), srv.AgentHandler)
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            try:
                body = {"frameAtoms": frame, "angstromPerPx": APX, "frameIdx": 0, "maxRois": 1, "llm": {"provider": "gemini"}}
                first = post(base, body)
                parent_id = first[-1][1]["run_id"]
                parent_file = Path(tmp) / parent_id / "report.json"
                parent_raw = parent_file.read_text(encoding="utf-8")
                parent = json.loads(parent_raw)

                # An unknown run id is a 404, not a fresh run.
                with self.assertRaises(urllib.error.HTTPError) as missing:
                    post(base, {**body, "resumeFrom": "run_missing_000"})
                self.assertEqual(missing.exception.code, 404)

                events = post(base, {**body, "maxRois": 2, "resumeFrom": parent_id})
                names = [e for e, _ in events]
                self.assertEqual(names[0], "run_started")
                self.assertEqual(events[0][1]["resumed_from"], parent_id)
                # Restored state is replayed before the agent acts.
                first_turn = names.index("turn")
                self.assertIn("roi", names[:first_turn])
                self.assertIn("ledger_record", names[:first_turn])
                self.assertEqual(names[-1], "complete")
                self.assertIn(f"RESUMING run {parent_id}", resume_client.briefing)
                self.assertIn("Ledger results", resume_client.briefing)
                child_id = events[-1][1]["run_id"]
                self.assertNotEqual(child_id, parent_id)
                child = json.loads((Path(tmp) / child_id / "report.json").read_text(encoding="utf-8"))
                self.assertEqual(child["resumed_from"], parent_id)
                self.assertTrue(child["integrity"]["chain_ok"])
                self.assertEqual(child["budget"]["rois_simulated"], 2)
                n_parent = len(parent["ledger"])
                self.assertEqual([r["record_hash"] for r in child["ledger"][:n_parent]], [r["record_hash"] for r in parent["ledger"]])
                self.assertEqual(child["ledger"][n_parent]["prev_hash"], parent["ledger"][-1]["record_hash"])
                self.assertEqual(child["ledger"][n_parent]["result_id"], f"R{n_parent + 1:03d}")
                self.assertGreater(child["trace"]["turns"][-1]["turn"], parent["trace"]["turns"][-1]["turn"])
                self.assertEqual(parent_file.read_text(encoding="utf-8"), parent_raw, "parent report must stay immutable")
                listed = {r["run_id"]: r for r in json.loads(urllib.request.urlopen(f"{base}/api/agent/runs").read())["runs"]}
                self.assertEqual(listed[child_id]["resumed_from"], parent_id)

                # A tampered ledger in the saved report is refused.
                bad_id = "run_tampered_000001"
                shutil.copytree(Path(tmp) / parent_id, Path(tmp) / bad_id)
                tampered = json.loads(parent_raw)
                tampered["ledger"][0]["outputs"]["energy_change_eV"] = -999.0
                (Path(tmp) / bad_id / "report.json").write_text(json.dumps(tampered), encoding="utf-8")
                with self.assertRaises(urllib.error.HTTPError) as tam:
                    post(base, {**body, "maxRois": 2, "resumeFrom": bad_id})
                self.assertEqual(tam.exception.code, 400)
                self.assertIn("hash", json.loads(tam.exception.read())["error"])

                # Atoms from a different frame are refused.
                with self.assertRaises(urllib.error.HTTPError) as wrong:
                    post(base, {**body, "frameAtoms": _frame(1), "maxRois": 2, "resumeFrom": parent_id})
                self.assertEqual(wrong.exception.code, 400)

                # An active run cannot be resumed.
                with mock.patch.dict(srv.ACTIVE, {parent_id: object()}):
                    with self.assertRaises(urllib.error.HTTPError) as busy:
                        post(base, {**body, "maxRois": 2, "resumeFrom": parent_id})
                self.assertEqual(busy.exception.code, 409)
            finally:
                httpd.shutdown()


if __name__ == "__main__":
    unittest.main()
