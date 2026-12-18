"""Self-contained HTML rendering of an agent run report (printable to PDF from the browser)."""

from __future__ import annotations

import html
import json
from typing import Any, Dict, List


def _e(v: Any) -> str:
    return html.escape("" if v is None else str(v))


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, (dict, list)):
        return _e(json.dumps(v, default=str))
    return _e(v)


def _kv_table(d: Dict[str, Any], skip: tuple = ()) -> str:
    rows = "".join(f"<tr><th>{_e(k)}</th><td>{_fmt(v)}</td></tr>" for k, v in d.items() if k not in skip and not isinstance(v, (list, dict)))
    return f"<table class='kv'>{rows}</table>"


def _frame_svg(rep: Dict[str, Any]) -> str:
    fr = rep["frame"]
    fov = fr["fov_A"] or 1.0
    size = 640
    s = size / fov
    dots: List[str] = []
    for (x, y), sp in zip(fr["atoms_xy_A"], fr["species"]):
        if sp == 1:
            dots.append(f"<circle cx='{x*s:.1f}' cy='{y*s:.1f}' r='3.4' fill='#f59e0b' stroke='#92400e' stroke-width='0.8'/>")
        else:
            dots.append(f"<circle cx='{x*s:.1f}' cy='{y*s:.1f}' r='1.1' fill='#94a3b8'/>")
    boxes: List[str] = []
    struct_by_id = {st["structure_id"]: st for st in rep["structures"]}
    for roi in rep["rois"]:
        x0, y0, x1, y1 = roi["bounds_A"]
        colour = {"reported": "#10b981", "simulated": "#3b82f6", "built": "#6366f1", "skipped": "#9ca3af"}.get(roi["status"], "#f43f5e")
        for sid in roi.get("structures", []):
            st = struct_by_id.get(sid)
            if st:
                ox0, oy0, ox1, oy1 = st["outer_bounds_A"]
                boxes.append(f"<rect x='{ox0*s:.1f}' y='{oy0*s:.1f}' width='{(ox1-ox0)*s:.1f}' height='{(oy1-oy0)*s:.1f}' fill='none' stroke='{colour}' stroke-width='1' stroke-dasharray='4 3' opacity='0.8'/>")
        boxes.append(
            f"<rect x='{x0*s:.1f}' y='{y0*s:.1f}' width='{(x1-x0)*s:.1f}' height='{(y1-y0)*s:.1f}' fill='{colour}' fill-opacity='0.12' stroke='{colour}' stroke-width='1.8'/>"
            f"<text x='{x0*s+2:.1f}' y='{max(10, y0*s-3):.1f}' font-size='11' font-family='monospace' fill='{colour}'>{_e(roi['roi_id'])}</text>"
        )
    return (
        f"<svg viewBox='0 0 {size} {size}' width='{size}' height='{size}' style='background:#0b1220;max-width:100%'>"
        + "".join(dots)
        + "".join(boxes)
        + "</svg>"
    )


def _claims_html(cc: Dict[str, Any] | None) -> str:
    if not cc or not cc.get("claims"):
        return "<span class='muted'>no numeric claims</span>"
    items = []
    for c in cc["claims"]:
        cls = "ok" if c["matched"] else "bad"
        where = _e(c.get("matched_path") or "no matching ledger value")
        items.append(f"<li class='{cls}'><code>{_e(c['text'])}</code> &rarr; {where}</li>")
    return "<ul class='claims'>" + "".join(items) + "</ul>"


def render_html(rep: Dict[str, Any]) -> str:
    be = rep["simulation_backend"]
    integ = rep["integrity"]
    banner_cls = "banner-mace" if be["backend"] == "mace" else "banner-surr"
    ledger_by_roi: Dict[str, List[Dict[str, Any]]] = {}
    for rec in rep["ledger"]:
        ledger_by_roi.setdefault(rec["roi_id"], []).append(rec)
    findings_by_roi = {f["roi_id"]: f for f in rep["findings"]}
    cut_by_roi: Dict[str, List[Dict[str, Any]]] = {}
    for c in rep["cutoffs"]:
        cut_by_roi.setdefault(c["roi_id"], []).append(c)
    struct_by_roi: Dict[str, List[Dict[str, Any]]] = {}
    for st in rep["structures"]:
        struct_by_roi.setdefault(st["roi_id"], []).append(st)

    roi_sections: List[str] = []
    for roi in rep["rois"]:
        rid = roi["roi_id"]
        parts = [
            f"<section class='roi'><h3>{_e(rid)} &middot; {_e(roi['label'])} <span class='tag'>{_e(roi['target_kind'])}</span> <span class='tag'>{_e(roi['status'])}</span></h3>",
            f"<p><b>Bounds (Å):</b> {_e(roi['bounds_A'])} &nbsp; <b>Priority:</b> {_e(roi['priority'])} &nbsp; <b>Anchor Si:</b> {_e(roi['anchor_si_idx'])} &nbsp; <b>Core atoms:</b> {_e(roi['core_atom_count'])}</p>",
            f"<p class='why'><b>Why this ROI (LLM):</b> {_e(roi['rationale'])}</p>",
        ]
        for st in struct_by_roi.get(rid, []):
            parts.append(
                f"<div class='struct'><b>Structure {_e(st['structure_id'])}</b> &mdash; {st['n_atoms']} atoms ({st['n_Si']} Si, {st['n_C']} C), roles {_fmt(st['role_counts'])}, "
                f"outer bounds {_e(st['outer_bounds_A'])} Å, hash <code>{_e(st['structure_hash'][:16])}…</code><br>"
                f"Parameters chosen by the LLM: <code>{_fmt(st['params'])}</code>"
                f"<p class='why'><b>Why these parameters:</b> {_e(st['rationale'])}</p></div>"
            )
        for rec in ledger_by_roi.get(rid, []):
            outs = {k: v for k, v in rec["outputs"].items() if not isinstance(v, (dict, list))}
            extra = ""
            if rec["kind"] == "md" and rec["outputs"].get("pair_stats"):
                rows = "".join(
                    f"<tr><td>{_e(k)}</td><td>{_fmt(v.get('n_bonded_pairs'))}</td><td>{_fmt(v.get('bonded_mean_r_A'))}</td><td>{_fmt(v.get('bonded_max_mu_plus_3sigma_A'))}</td><td>{_fmt(v.get('nonbonded_min_mu_minus_3sigma_A'))}</td></tr>"
                    for k, v in rec["outputs"]["pair_stats"].items()
                )
                extra += f"<table class='grid'><tr><th>pair</th><th>bonded pairs</th><th>bonded mean r (Å)</th><th>max μ+3σ (Å)</th><th>non-bonded min μ−3σ (Å)</th></tr>{rows}</table>"
            sites = rec["outputs"].get("si_sites") or rec["outputs"].get("si_dynamics") or []
            if sites:
                keys = [k for k in sites[0].keys() if k != "bonds"]
                head = "".join(f"<th>{_e(k)}</th>" for k in keys)
                body = "".join("<tr>" + "".join(f"<td>{_fmt(s.get(k))}</td>" for k in keys) + "</tr>" for s in sites)
                extra += f"<table class='grid'><tr>{head}</tr>{body}</table>"
            parts.append(
                f"<div class='sim {_e(rec['backend'])}'><h4>{_e(rec['result_id'])} &middot; {_e(rec['kind'].upper())} &middot; {_e(rec['model_label'])}</h4>"
                f"<p class='why'><b>Why this call (LLM):</b> {_e(rec['rationale'])}</p>"
                f"<p><b>Parameters:</b> <code>{_fmt({k: v for k, v in rec['params'].items() if k != 'structure_params'})}</code></p>"
                f"<p><b>Simulator outputs (immutable):</b></p>{_kv_table(outs)}{extra}"
                f"<p class='hash'>record hash <code>{_e(rec['record_hash'])}</code></p></div>"
            )
        for c in cut_by_roi.get(rid, []):
            parts.append(
                f"<div class='cut'><b>Committed {_e(c['pair'])} cutoff = {_fmt(c['cutoff_A'])} Å</b> (derived server-side from {_e(c['source_result_id'])}: {_e(c['rule'])})"
                f"<p class='why'><b>LLM rationale:</b> {_e(c['rationale'])}</p>{_claims_html(c.get('claim_check'))}</div>"
            )
        f = findings_by_roi.get(rid)
        if f:
            parts.append(
                f"<div class='finding'><b>LLM interpretation</b> (confidence: {_e(f.get('confidence'))}; cites {_e(', '.join(f.get('cited_result_ids', [])))})"
                f"<blockquote>{_e(f['interpretation'])}</blockquote><b>Numeric claim check:</b> {_claims_html(f.get('claim_check'))}</div>"
            )
        parts.append("</section>")
        roi_sections.append("".join(parts))

    turns_html = []
    log_by_turn: Dict[int, List[Dict[str, Any]]] = {}
    for t in rep["trace"]["tool_log"]:
        log_by_turn.setdefault(t["turn"], []).append(t)
    for t in rep["trace"]["turns"]:
        calls = "".join(
            f"<li><code>{_e(c['tool'])}</code> <span class='st-{_e(c['status'])}'>{_e(c['status'])}</span> <details><summary>args</summary><pre>{_e(json.dumps(c['arguments'], indent=1, default=str))}</pre></details></li>"
            for c in log_by_turn.get(t["turn"], [])
        )
        text = "".join(f"<p>{_e(x)}</p>" for x in t.get("assistant_text", []))
        turns_html.append(f"<div class='turn'><h4>Turn {t['turn']}</h4>{text}<ul>{calls}</ul></div>")

    rej = "".join(f"<tr><td>{_e(r['turn'])}</td><td>{_e(r['tool'])}</td><td>{_e(r['param'])}</td><td>{_fmt(r['value'])}</td><td>{_e(r['allowed'])}</td></tr>" for r in rep["rejections"])
    ledger_rows = "".join(
        f"<tr><td>{_e(r['result_id'])}</td><td>{_e(r['kind'])}</td><td>{_e(r['roi_id'])}</td><td>{_e(r['backend'])}</td><td><code>{_e(r['structure_hash'][:12])}</code></td><td><code>{_e(r['record_hash'][:16])}</code></td></tr>"
        for r in rep["ledger"]
    )
    llm = rep.get("llm") or {}
    css = """
    body{font-family:Georgia,'Times New Roman',serif;max-width:1000px;margin:24px auto;padding:0 16px;color:#0f172a;line-height:1.45}
    h1{font-size:24px;margin-bottom:4px} h2{border-top:2px solid #0f172a;padding-top:8px;margin-top:28px;font-size:18px}
    h3{font-size:16px;margin:0 0 6px} h4{margin:4px 0;font-size:13px;font-family:ui-monospace,monospace}
    code,pre{font-family:ui-monospace,Menlo,monospace;font-size:11px;word-break:break-all;white-space:pre-wrap}
    table{border-collapse:collapse;font-size:12px;margin:6px 0} th,td{border:1px solid #cbd5e1;padding:2px 6px;text-align:left;vertical-align:top}
    table.kv th{background:#f1f5f9;font-weight:600} .grid th{background:#f8fafc}
    .banner-mace{background:#ecfdf5;border:1px solid #10b981;padding:8px 12px} .banner-surr{background:#fff7ed;border:2px solid #f97316;padding:8px 12px}
    .roi{border:1px solid #cbd5e1;padding:10px 12px;margin:14px 0;page-break-inside:avoid}
    .sim{border-left:3px solid #3b82f6;padding-left:10px;margin:8px 0} .sim.surrogate{border-left-color:#f97316}
    .struct{border-left:3px solid #6366f1;padding-left:10px;margin:8px 0;font-size:13px} .cut{border-left:3px solid #a855f7;padding-left:10px;margin:8px 0}
    .finding{border-left:3px solid #10b981;padding-left:10px;margin:8px 0} blockquote{margin:4px 0 4px 8px;font-style:italic}
    .why{font-size:13px;color:#334155} .tag{font-size:11px;border:1px solid #94a3b8;padding:0 4px;font-family:monospace;font-weight:normal}
    .muted{color:#64748b} .hash{font-size:10px;color:#64748b} .ok{color:#047857} .bad{color:#b91c1c;font-weight:600}
    .claims{margin:2px 0;padding-left:18px;font-size:12px} .turn{border-bottom:1px dashed #cbd5e1;padding:4px 0;font-size:13px}
    .st-ok{color:#047857} .st-rejected,.st-error,.st-budget{color:#b91c1c} details{display:inline} summary{cursor:pointer;color:#475569;font-size:11px}
    @media print{details{display:block} .turn{page-break-inside:avoid}}
    """
    surrogate_note = "" if be["backend"] == "mace" else f"<p><b>Backend: SURROGATE (not MACE).</b> {_e(be['description'])}</p><p class='muted'>Reason MACE was not used: {_e(be.get('fallback_reason'))}</p>"
    mace_note = f"<p><b>Backend: MACE-MP-0</b> on {_e(be.get('device'))} {_e(be.get('gpu') or '')}. {_e(be['description'])}</p>" if be["backend"] == "mace" else ""
    return f"""<!doctype html><html><head><meta charset='utf-8'><title>Agent report {_e(rep['run_id'])}</title><style>{css}</style></head><body>
<h1>Agentic MACE Defect Analysis &mdash; Frame {_e(rep['frame']['frame_idx'])}</h1>
<p class='muted'>Run {_e(rep['run_id'])} &middot; started {_e(rep['started_at'])} &middot; finished {_e(rep['finished_at'])} &middot; status <b>{_e(rep['status'])}</b>
&middot; LLM {_e(llm.get('provider'))}/{_e(llm.get('model'))} &middot; stop reason {_e(llm.get('stop_reason'))}</p>
<div class='{banner_cls}'>{mace_note}{surrogate_note}</div>
{f"<p class='bad'>Run error: {_e(rep['error'])}</p>" if rep.get('error') else ''}

<h2>Integrity</h2>
<table class='kv'>
<tr><th>Ledger records</th><td>{integ['records']}</td></tr>
<tr><th>Hash chain verified</th><td class='{'ok' if integ['chain_ok'] else 'bad'}'>{integ['chain_ok']}</td></tr>
<tr><th>Ledger head hash</th><td><code>{_e(integ['head_hash'])}</code></td></tr>
<tr><th>LLM can write simulation outputs</th><td>No &mdash; reported values are copied server-side from the ledger</td></tr>
<tr><th>Unmatched numeric claims in LLM text</th><td class='{'ok' if integ['unmatched_numeric_claims']==0 else 'bad'}'>{integ['unmatched_numeric_claims']}</td></tr>
<tr><th>Rejected parameter calls</th><td>{integ['rejected_parameter_calls']}</td></tr>
</table>

<h2>Frame and agent-selected regions</h2>
<p class='muted'>Solid boxes: ROI cores chosen by the LLM. Dashed boxes: full structures (core + buffer) sent to the simulator. Amber: Si; grey: C.</p>
{_frame_svg(rep)}
<h3>Budget</h3>{_kv_table(rep['budget'])}
<h3>Frame overview given to the agent</h3>{_kv_table(rep['frame_overview'])}

<h2>Overall summary (LLM)</h2>
<blockquote>{_e(rep.get('final_summary') or '(no finish_run summary)')}</blockquote>
<b>Numeric claim check:</b> {_claims_html(rep.get('final_claim_check'))}

<h2>Regions of interest, structures and simulator calls</h2>
{''.join(roi_sections) or "<p class='muted'>No ROIs proposed.</p>"}

<h2>Simulation ledger</h2>
<table class='grid'><tr><th>result</th><th>kind</th><th>ROI</th><th>backend</th><th>structure hash</th><th>record hash</th></tr>{ledger_rows}</table>

<h2>Rejected parameters</h2>
{f"<table class='grid'><tr><th>turn</th><th>tool</th><th>param</th><th>value</th><th>allowed</th></tr>{rej}</table>" if rej else "<p class='muted'>None.</p>"}

<h2>Full agent trace</h2>
{''.join(turns_html)}
</body></html>"""
