// Module-level store for the agentic MACE run. It lives outside React so the SSE stream and the
// accumulated trace survive the panel being unmounted when the user switches tabs.
import { useSyncExternalStore } from 'react';
import type {
  AgentBackendInfo,
  AgentCutoff,
  AgentFinding,
  AgentLedgerRecord,
  AgentRejection,
  AgentRoi,
  AgentRunRecord,
  AgentSiteReview,
  AgentStructure,
  AgentToolLogEntry,
  AgenticRunState,
  LlmProviderId,
} from './types';

export type AgentProviderChoice = LlmProviderId | 'scripted';

export interface AgenticRunForm {
  provider: AgentProviderChoice;
  model: string;
  baseUrl: string;
  maxRois: number;
  maxSimsPerRoi: number;
  maxAtoms: number;
  note: string;
}

export interface AgenticStoreState {
  run: AgenticRunState;
  form: AgenticRunForm;
  selectedRoi: string | null;
  appliedCutoffs: boolean;
  /** Provider/model/settings the current run was started with (form is editable afterwards). */
  runMeta: {
    provider: AgentProviderChoice;
    model: string;
    settings: Omit<AgenticRunForm, 'provider' | 'model'>;
    startedAtIso: string;
    /** Set when this run continues a saved run. */
    resumedFrom?: string;
  } | null;
  /** Runs known to the agent server (persisted reports plus active sessions). */
  savedRuns: AgentRunSummary[];
  savedRunsError: string | null;
  /** True while `run` is a server-side run being followed by polling rather than our own stream. */
  following: boolean;
}

export interface AgentRunSummary {
  run_id: string;
  /** 'unknown' when the agent server predates run summaries and only lists ids. */
  status: 'complete' | 'error' | 'cancelled' | 'incomplete' | 'running' | 'unknown';
  started_at?: string;
  finished_at?: string | null;
  frame_idx?: number;
  provider?: string;
  model?: string;
  backend?: string;
  n_rois?: number;
  n_findings?: number;
  simulations_run?: number;
  resumed_from?: string | null;
}

/** Callbacks into App state. App never unmounts, so these stay valid while the panel is off-screen. */
export interface AgenticRunSideEffects {
  upsertRoiBox: (runId: string, roi: AgentRoi, st?: AgentStructure) => void;
  onRecordSiteReview: (review: AgentSiteReview) => void;
  onUpsertRun: (run: AgentRunRecord) => void;
  onFinished?: () => void;
}

export const EMPTY_RUN_STATE = (frameIdx: number): AgenticRunState => ({
  runId: null,
  frameIdx,
  status: 'idle',
  statusMessage: '',
  rois: {},
  structures: {},
  ledger: [],
  findings: [],
  cutoffs: [],
  rejections: [],
  turns: [],
  toolLog: [],
});

function fmt(v: unknown, d = 3): string {
  if (typeof v === 'number' && Number.isFinite(v)) return Number(v.toFixed(d)).toString();
  if (v === null || v === undefined) return '—';
  return String(v);
}

let state: AgenticStoreState = {
  run: EMPTY_RUN_STATE(0),
  form: { provider: 'anthropic', model: 'claude-sonnet-4-20250514', baseUrl: '', maxRois: 0, maxSimsPerRoi: 4, maxAtoms: 400, note: '' },
  selectedRoi: null,
  appliedCutoffs: false,
  runMeta: null,
  savedRuns: [],
  savedRunsError: null,
  following: false,
};
const listeners = new Set<() => void>();
let abortCtrl: AbortController | null = null;
let live: { runId: string | null; rois: Record<string, AgentRoi> } = { runId: null, rois: {} };
// Bumped whenever a new run is started or loaded, so a stale poll loop stops itself.
let followToken = 0;
const FOLLOW_INTERVAL_MS = 5000;

function subscribe(fn: () => void): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function getAgenticState(): AgenticStoreState {
  return state;
}

export function setAgenticState(updater: (s: AgenticStoreState) => AgenticStoreState): void {
  state = updater(state);
  for (const fn of listeners) fn();
}

const setRun = (updater: (r: AgenticRunState) => AgenticRunState) => setAgenticState((s) => ({ ...s, run: updater(s.run) }));

export function updateAgenticForm(partial: Partial<AgenticRunForm>): void {
  setAgenticState((s) => ({ ...s, form: { ...s.form, ...partial } }));
}

export function useAgenticRunStore(): AgenticStoreState {
  return useSyncExternalStore(subscribe, getAgenticState);
}

function reduceEvent(prev: AgenticRunState, event: string, p: Record<string, unknown>): AgenticRunState {
  const s: AgenticRunState = { ...prev };
  switch (event) {
    case 'run_started':
      s.runId = String(p.run_id);
      s.backend = p.simulation_backend as AgentBackendInfo;
      s.budget = p.budget as AgenticRunState['budget'];
      s.statusMessage = p.resumed_from ? `Run ${s.runId} resumed from ${String(p.resumed_from)}` : `Run ${s.runId} started`;
      break;
    case 'status':
      s.statusMessage = String(p.message ?? '');
      if (p.budget) s.budget = p.budget as AgenticRunState['budget'];
      break;
    case 'turn':
      s.turns = [...s.turns, p as unknown as AgenticRunState['turns'][number]];
      break;
    case 'tool_call': {
      const entry = p as unknown as AgentToolLogEntry;
      s.toolLog = [...s.toolLog, entry];
      const res = entry.result as Record<string, unknown> | undefined;
      if (res && typeof res === 'object' && res.budget) s.budget = res.budget as AgenticRunState['budget'];
      break;
    }
    case 'roi': {
      const roi = p as unknown as AgentRoi;
      s.rois = { ...s.rois, [roi.roi_id]: roi };
      break;
    }
    case 'structure': {
      const st = p as unknown as AgentStructure;
      s.structures = { ...s.structures, [st.structure_id]: st };
      const roi = s.rois[st.roi_id];
      if (roi) s.rois = { ...s.rois, [st.roi_id]: { ...roi, status: 'built' } };
      break;
    }
    case 'sim_progress': {
      const ph = String(p.phase ?? '');
      s.simProgress =
        ph === 'relax'
          ? `${String(p.structure_id)} relax step ${String(p.step)} · fmax ${fmt(p.fmax_eV_A, 3)} eV/Å`
          : `${String(p.structure_id)} MD step ${String(p.step)} · T ${fmt(p.temperature_K, 0)} K`;
      break;
    }
    case 'ledger_record': {
      const rec = p as unknown as AgentLedgerRecord;
      s.ledger = [...s.ledger, rec];
      s.simProgress = undefined;
      const roi = s.rois[rec.roi_id];
      if (roi && roi.status !== 'reported') s.rois = { ...s.rois, [rec.roi_id]: { ...roi, status: 'simulated' } };
      break;
    }
    case 'rejection':
      s.rejections = [...s.rejections, p as unknown as AgentRejection];
      break;
    case 'finding': {
      const f = p as unknown as AgentFinding;
      s.findings = [...s.findings.filter((x) => x.roi_id !== f.roi_id), f];
      const roi = s.rois[f.roi_id];
      if (roi) s.rois = { ...s.rois, [f.roi_id]: { ...roi, status: f.type === 'skipped' ? 'skipped' : 'reported' } };
      break;
    }
    case 'cutoff':
      s.cutoffs = [...s.cutoffs, p as unknown as AgentCutoff];
      break;
    case 'complete':
      s.status = (String(p.status) === 'complete' ? 'complete' : String(p.status) === 'error' ? 'error' : 'cancelled') as AgenticRunState['status'];
      s.integrity = p.integrity as AgenticRunState['integrity'];
      s.finalSummary = String(p.final_summary ?? '');
      s.reportJsonUrl = String(p.report_json_url ?? '');
      s.reportHtmlUrl = String(p.report_html_url ?? '');
      s.statusMessage = `Run finished (${String((p.llm as Record<string, unknown>)?.stop_reason ?? s.status)})`;
      break;
    case 'error':
      s.status = 'error';
      s.error = String(p.error ?? 'Agent run failed');
      if (p.run_id) {
        s.reportJsonUrl = `/api/agent/runs/${String(p.run_id)}/report.json`;
        s.reportHtmlUrl = `/api/agent/runs/${String(p.run_id)}/report.html`;
      }
      break;
    default:
      break;
  }
  return s;
}

function syncRunRecord(fx: AgenticRunSideEffects): void {
  const { run: s, runMeta } = state;
  if (!s.runId || !runMeta) return;
  const status: AgentRunRecord['status'] = s.status === 'running' || s.status === 'idle' ? 'running' : s.status === 'complete' ? 'complete' : 'error';
  const turns = s.turns.map((t) => ({
    turn: t.turn,
    thoughts: t.assistant_text,
    calls: s.toolLog
      .filter((c) => c.turn === t.turn)
      .map((c) => ({ tool: c.tool, arguments: c.arguments, result: c.result, timestampIso: new Date().toISOString() })),
  }));
  fx.onUpsertRun({
    runId: s.runId,
    frameIdx: s.frameIdx,
    anchorSiIdx: -1,
    provider: runMeta.provider,
    model: runMeta.model,
    startedAtIso: runMeta.startedAtIso,
    completedAtIso: status === 'running' ? undefined : new Date().toISOString(),
    status,
    errorMessage: s.error,
    turns,
    committedCutoffs: [],
    finalNarrative: s.finalSummary ?? '',
  });
}

function handleEvent(event: string, p: Record<string, unknown>, fx: AgenticRunSideEffects): void {
  // Side effects on App state run outside the reducer; `live` gives synchronous access to run id
  // and ROIs even when several events arrive in one stream chunk.
  if (event === 'run_started') {
    live = { runId: String(p.run_id), rois: {} };
  } else if (event === 'roi' && live.runId) {
    const roi = p as unknown as AgentRoi;
    live.rois[roi.roi_id] = roi;
    fx.upsertRoiBox(live.runId, roi);
  } else if (event === 'structure' && live.runId) {
    const st = p as unknown as AgentStructure;
    const roi = live.rois[st.roi_id];
    if (roi) fx.upsertRoiBox(live.runId, roi, st);
  } else if (event === 'site_review') {
    const r = p as Record<string, unknown>;
    fx.onRecordSiteReview({
      ...r,
      recommendedSicCutA: typeof r.recommendedSicCutA === 'number' ? r.recommendedSicCutA : Number.NaN,
      origin: 'session',
    } as unknown as AgentSiteReview);
  }
  setRun((prev) => reduceEvent(prev, event, p));
  if (event === 'run_started' || event === 'turn' || event === 'tool_call' || event === 'complete' || event === 'error') syncRunRecord(fx);
}

export async function startAgenticRun(frameIdx: number, body: Record<string, unknown>, fx: AgenticRunSideEffects): Promise<void> {
  if (abortCtrl) return;
  followToken++;
  const ctrl = new AbortController();
  abortCtrl = ctrl;
  live = { runId: null, rois: {} };
  const { provider, model, ...settings } = state.form;
  const llm = body.llm as { model?: string } | undefined;
  const resumedFrom = typeof body.resumeFrom === 'string' ? body.resumeFrom : undefined;
  setAgenticState((s) => ({
    ...s,
    selectedRoi: null,
    appliedCutoffs: false,
    following: false,
    runMeta: { provider, model: llm?.model ?? model, settings, startedAtIso: new Date().toISOString(), resumedFrom },
    run: { ...EMPTY_RUN_STATE(frameIdx), status: 'running', statusMessage: 'Connecting to agent server…' },
  }));
  try {
    const resp = await fetch('/api/agent/run-stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: ctrl.signal,
      body: JSON.stringify(body),
    });
    if (!resp.ok || !resp.body) {
      const j = await resp.json().catch(() => ({}));
      throw new Error(String((j as { error?: string }).error ?? `HTTP ${resp.status}`));
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    const flush = (block: string) => {
      let ev = 'message';
      const data: string[] = [];
      for (const ln of block.split(/\r?\n/)) {
        if (ln.startsWith('event:')) ev = ln.slice(6).trim();
        else if (ln.startsWith('data:')) data.push(ln.slice(5).trim());
      }
      if (!data.length) return;
      let payload: Record<string, unknown>;
      try {
        payload = JSON.parse(data.join('\n')) as Record<string, unknown>;
      } catch {
        return; // ignore malformed event
      }
      handleEvent(ev, payload, fx);
    };
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const parts = buf.split('\n\n');
      buf = parts.pop() ?? '';
      for (const part of parts) if (part.trim()) flush(part);
    }
    if (buf.trim()) flush(buf);
    setRun((s) => (s.status === 'running' ? { ...s, status: 'error', error: s.error ?? 'Stream ended unexpectedly.' } : s));
  } catch (err) {
    if (ctrl.signal.aborted) {
      setRun((s) => ({ ...s, status: 'cancelled', statusMessage: 'Cancelled by user.' }));
    } else {
      setRun((s) => ({ ...s, status: 'error', error: err instanceof Error ? err.message : String(err) }));
    }
  } finally {
    abortCtrl = null;
    syncRunRecord(fx);
    fx.onFinished?.();
    void refreshAgenticRuns();
  }
}

export async function refreshAgenticRuns(): Promise<void> {
  try {
    const r = await fetch('/api/agent/runs');
    const j = (await r.json().catch(() => ({}))) as { runs?: unknown[]; error?: string };
    if (!r.ok) throw new Error(String(j.error ?? `HTTP ${r.status}`));
    // Older agent servers return bare run ids; newer ones return summaries.
    const runs = (Array.isArray(j.runs) ? j.runs : [])
      .map((x): AgentRunSummary | null => {
        if (typeof x === 'string') return { run_id: x, status: 'unknown' };
        if (x && typeof x === 'object' && typeof (x as AgentRunSummary).run_id === 'string') {
          const o = x as AgentRunSummary;
          return { ...o, status: o.status ?? 'unknown' };
        }
        return null;
      })
      .filter((x): x is AgentRunSummary => x !== null);
    setAgenticState((s) => ({ ...s, savedRuns: runs, savedRunsError: null }));
  } catch (e) {
    setAgenticState((s) => ({ ...s, savedRunsError: e instanceof Error ? e.message : String(e) }));
  }
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type RawReport = Record<string, any>;

/** Map a server report (report.json / live snapshot) onto the panel's run state. */
function reportToRunState(rep: RawReport): AgenticRunState {
  const runId = String(rep.run_id);
  const frameIdx = Number(rep.frame?.frame_idx ?? 0);
  const raw = String(rep.status);
  const status: AgenticRunState['status'] =
    raw === 'running' ? 'running' : raw === 'complete' ? 'complete' : raw === 'error' ? 'error' : 'cancelled';
  const structures: Record<string, AgentStructure> = {};
  for (const st of (rep.structures ?? []) as AgentStructure[]) structures[st.structure_id] = st;
  const rois: Record<string, AgentRoi> = {};
  for (const r of (rep.rois ?? []) as RawReport[]) {
    const { structures: _ids, ...roi } = r;
    rois[String(roi.roi_id)] = roi as AgentRoi;
  }
  // Persisted ledger records keep heavy arrays under `arrays`; the UI wants the streamed shape.
  const ledger = ((rep.ledger ?? []) as RawReport[]).map((rec) => {
    const { arrays, ...rest } = rec;
    return {
      ...rest,
      frame_idx: frameIdx,
      atom_indices: structures[rec.structure_id]?.atom_indices ?? [],
      relaxed_z_A: arrays?.relaxed_z_A,
      energy_trace: arrays?.energy_trace,
      temperature_trace_K: arrays?.temperature_trace_K,
    } as AgentLedgerRecord;
  });
  const finished = status !== 'running';
  return {
    runId,
    frameIdx,
    status,
    statusMessage:
      status === 'running'
        ? `Following server run ${runId} (refreshes every ${FOLLOW_INTERVAL_MS / 1000}s)`
        : `Loaded ${runId} (${raw === 'incomplete' ? 'incomplete — server stopped before it finished' : raw})`,
    error: rep.error ?? undefined,
    backend: rep.simulation_backend as AgentBackendInfo,
    budget: rep.budget as AgenticRunState['budget'],
    rois,
    structures,
    ledger,
    findings: (rep.findings ?? []) as AgentFinding[],
    cutoffs: (rep.cutoffs ?? []) as AgentCutoff[],
    rejections: (rep.rejections ?? []) as AgentRejection[],
    turns: (rep.trace?.turns ?? []) as AgenticRunState['turns'],
    toolLog: (rep.trace?.tool_log ?? []) as AgentToolLogEntry[],
    integrity: finished ? (rep.integrity as AgenticRunState['integrity']) : undefined,
    finalSummary: rep.final_summary || undefined,
    reportJsonUrl: finished ? `/api/agent/runs/${runId}/report.json` : undefined,
    reportHtmlUrl: finished ? `/api/agent/runs/${runId}/report.html` : undefined,
  };
}

async function fetchRunReport(runId: string): Promise<RawReport> {
  const id = encodeURIComponent(runId);
  let r = await fetch(`/api/agent/runs/${id}/state`);
  // Older agent servers have no /state endpoint; finished runs are still available as report.json.
  if (r.status === 404) r = await fetch(`/api/agent/runs/${id}/report.json`);
  const j = (await r.json().catch(() => ({}))) as RawReport;
  if (!r.ok) throw new Error(String(j.error ?? `HTTP ${r.status}`));
  return j;
}

function applyReport(rep: RawReport, fx: AgenticRunSideEffects, seen: Set<string>): AgenticRunState {
  const next = reportToRunState(rep);
  const runId = next.runId as string;
  live = { runId, rois: { ...next.rois } };
  // Push ROI boxes / site reviews into App state, once per ROI+structure.
  for (const roi of Object.values(next.rois)) {
    const structs = Object.values(next.structures).filter((st) => st.roi_id === roi.roi_id);
    const st = structs[structs.length - 1];
    const key = `${roi.roi_id}/${st?.structure_id ?? ''}`;
    if (seen.has(key)) continue;
    seen.add(key);
    fx.upsertRoiBox(runId, roi, st);
  }
  for (const review of (rep.site_reviews ?? []) as RawReport[]) {
    const key = `review:${String(review.key)}`;
    if (seen.has(key)) continue;
    seen.add(key);
    fx.onRecordSiteReview({
      ...review,
      recommendedSicCutA: typeof review.recommendedSicCutA === 'number' ? review.recommendedSicCutA : Number.NaN,
      origin: 'session',
    } as unknown as AgentSiteReview);
  }
  const budget = (rep.budget ?? {}) as RawReport;
  setAgenticState((s) => ({
    ...s,
    run: next,
    following: next.status === 'running',
    runMeta: {
      provider: (rep.llm?.provider ?? 'scripted') as AgentProviderChoice,
      model: String(rep.llm?.model ?? ''),
      settings: {
        baseUrl: '',
        maxRois: Number(budget.max_rois_simulated ?? s.form.maxRois),
        maxSimsPerRoi: Number(budget.max_sims_per_roi ?? s.form.maxSimsPerRoi),
        maxAtoms: Number(budget.max_atoms_per_structure ?? s.form.maxAtoms),
        note: String(rep.objective_note ?? ''),
      },
      startedAtIso: String(rep.started_at ?? new Date().toISOString()),
      resumedFrom: rep.resumed_from ? String(rep.resumed_from) : undefined,
    },
  }));
  syncRunRecord(fx);
  return next;
}

/**
 * Load a run from the agent server into the panel. Finished runs load once; a run that is still
 * active on the server is followed by polling until it ends (e.g. after a page reload).
 * Resolves to the run's frame index.
 */
export async function loadAgenticRun(runId: string, fx: AgenticRunSideEffects): Promise<number> {
  if (abortCtrl) throw new Error('A run is streaming in this tab; stop it before loading another.');
  const token = ++followToken;
  const seen = new Set<string>();
  const first = applyReport(await fetchRunReport(runId), fx, seen);
  setAgenticState((s) => ({ ...s, selectedRoi: null, appliedCutoffs: false }));
  if (first.status === 'running') {
    void (async () => {
      let failures = 0;
      while (token === followToken) {
        await new Promise((res) => setTimeout(res, FOLLOW_INTERVAL_MS));
        if (token !== followToken) return;
        try {
          const next = applyReport(await fetchRunReport(runId), fx, seen);
          failures = 0;
          if (next.status !== 'running') break;
        } catch (e) {
          // Transient (server busy / restarting): keep polling for about a minute, then give up.
          if (++failures >= 12) {
            setRun((r) => ({ ...r, status: 'error', error: `Lost contact with agent server: ${e instanceof Error ? e.message : String(e)}` }));
            break;
          }
        }
      }
      if (token === followToken) {
        setAgenticState((s) => ({ ...s, following: false }));
        fx.onFinished?.();
        void refreshAgenticRuns();
      }
    })();
  }
  return first.frameIdx;
}

export async function stopAgenticRun(): Promise<void> {
  const id = live.runId ?? state.run.runId;
  if (id) await fetch(`/api/agent/runs/${id}/cancel`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' }).catch(() => {});
  abortCtrl?.abort();
}

/** Full client-side trace of the current run (works mid-run, before the server report exists). */
export function buildAgenticRunExportJson(): string {
  const { run, runMeta } = state;
  return JSON.stringify(
    {
      exportedAtIso: new Date().toISOString(),
      provider: runMeta?.provider,
      model: runMeta?.model,
      startedAtIso: runMeta?.startedAtIso,
      resumedFrom: runMeta?.resumedFrom,
      settings: runMeta?.settings,
      ...run,
    },
    null,
    2
  );
}
