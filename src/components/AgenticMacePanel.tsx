import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, Bot, Check, CheckCircle2, Download, FolderOpen, Info, Play, RefreshCw, ShieldCheck, Square, StepForward } from 'lucide-react';
import type {
  AgentBackendInfo,
  AgentCutoff,
  AgentFinding,
  AgentLedgerRecord,
  AgentRoi,
  AgentRunRecord,
  AgentSiteReview,
  AgentStructure,
  AnalysisConfig,
  DefectBoundingBox,
  LlmProviderId,
  RawAtom,
} from '../physics/types';
import {
  buildAgenticRunExportJson,
  getAgenticState,
  loadAgenticRun,
  loadDemoRun,
  refreshAgenticRuns,
  replayDemoRun,
  setAgenticState,
  startAgenticRun,
  stopAgenticRun,
  stopDemoReplay,
  updateAgenticForm,
  useAgenticRunStore,
  type AgentProviderChoice,
  type AgentRunSummary,
} from '../physics/agenticRunStore';
import { DEMO_MODE } from '../physics/demoMode';

const README_GETTING_STARTED = 'https://github.com/mevikash/GrapheneFFM#getting-started';

interface AgenticMacePanelProps {
  frameIdx: number;
  rawFrames: RawAtom[][];
  angstromPerPx: number;
  stemPixels: Uint8Array | null;
  imageSize: number;
  config: AnalysisConfig;
  onUpdateConfig: (partial: Partial<AnalysisConfig>) => void;
  onUpsertBox: (box: DefectBoundingBox) => void;
  onRemoveBox: (boxId: string) => void;
  onRecordSiteReview: (review: AgentSiteReview) => void;
  onUpsertRun: (run: AgentRunRecord) => void;
  onDownloadTextFile: (filename: string, content: string, mime: string) => void;
  /** Jump the view to a loaded run's frame. */
  onChangeFrameIdx?: (frameIdx: number) => void;
}

interface AgentHealth {
  ok: boolean;
  backend: 'mace' | 'surrogate' | 'unavailable';
  backendInfo: AgentBackendInfo & { error?: string };
  mace: { mace: boolean; cuda: boolean; device: string; gpu?: string; error?: string | null; torch?: string | null };
  providers: Record<LlmProviderId, boolean>;
  scriptedDemo?: boolean;
  defaultProvider: string;
  defaultModel: string;
}

const PROVIDERS: Record<LlmProviderId, { label: string; model: string; baseUrl: string }> = {
  anthropic: { label: 'Anthropic Claude', model: 'claude-sonnet-4-20250514', baseUrl: '' },
  openai_compatible: { label: 'OpenAI-compatible', model: 'gpt-4o', baseUrl: '' },
  gemini: { label: 'Google Gemini', model: 'gemini-2.5-pro', baseUrl: '' },
  ollama: { label: 'Ollama / vLLM (local)', model: 'qwen2.5:14b', baseUrl: 'http://localhost:11434/v1' },
};

const ROLE_COLOURS: Record<string, string> = {
  anchor_si: '#FDE047',
  core: '#22D3EE',
  buffer: '#A78BFA',
};

const STATUS_COLOURS: Record<AgentRoi['status'], string> = {
  proposed: '#F43F5E',
  built: '#818CF8',
  simulated: '#3B82F6',
  reported: '#10B981',
  skipped: '#94A3B8',
};

function fmt(v: unknown, d = 3): string {
  if (typeof v === 'number' && Number.isFinite(v)) return Number(v.toFixed(d)).toString();
  if (v === null || v === undefined) return '—';
  return String(v);
}

function describeSavedRun(r: AgentRunSummary): string {
  // An older agent server lists bare ids only; show the id rather than invented details.
  if (r.status === 'unknown') return r.run_id;
  const when = r.started_at ? new Date(r.started_at).toLocaleString() : r.run_id;
  const parts = [
    when,
    `Fr ${(r.frame_idx ?? 0) + 1}`,
    String(r.status).toUpperCase(),
    `${r.n_rois ?? 0} ROIs`,
    `${r.simulations_run ?? 0} sims`,
    r.n_findings ? `${r.n_findings} findings` : '',
    [r.provider, r.model].filter(Boolean).join('/'),
    r.backend ?? '',
    r.resumed_from ? `↳ resumed from ${r.resumed_from}` : '',
  ];
  return parts.filter(Boolean).join(' · ');
}

function zColour(z: number): string {
  const t = Math.max(-1, Math.min(1, z / 1.2));
  if (t >= 0) return `rgb(${Math.round(250)},${Math.round(204 - t * 120)},${Math.round(21 + (1 - t) * 40)})`;
  const u = -t;
  return `rgb(${Math.round(56 - u * 20)},${Math.round(189 - u * 60)},${Math.round(248)})`;
}

export function AgenticMacePanel({
  frameIdx,
  rawFrames,
  angstromPerPx,
  stemPixels,
  imageSize,
  config,
  onUpdateConfig,
  onUpsertBox,
  onRemoveBox,
  onRecordSiteReview,
  onUpsertRun,
  onDownloadTextFile,
  onChangeFrameIdx,
}: AgenticMacePanelProps) {
  const maxSiPerFrame = useMemo(
    () => rawFrames.reduce((m, f) => Math.max(m, f.filter((a) => a.species === 1).length), 0),
    [rawFrames]
  );
  const [health, setHealth] = useState<AgentHealth | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [showSurrogateDesc, setShowSurrogateDesc] = useState(false);
  // Run, trace and form live in a module-level store so they survive tab switches (unmounts).
  const { run, form, selectedRoi, appliedCutoffs, savedRuns, savedRunsError, following, replaying, runMeta } = useAgenticRunStore();
  const [loadRunId, setLoadRunId] = useState('');
  const [loadingRun, setLoadingRun] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const { provider, model, baseUrl, maxRois, maxSimsPerRoi, maxAtoms, note } = form;
  const setProvider = (v: AgentProviderChoice) => updateAgenticForm({ provider: v });
  const setModel = (v: string) => updateAgenticForm({ model: v });
  const setBaseUrl = (v: string) => updateAgenticForm({ baseUrl: v });
  const setMaxRois = (v: number) => updateAgenticForm({ maxRois: v });
  const setMaxSimsPerRoi = (v: number) => updateAgenticForm({ maxSimsPerRoi: v });
  const setMaxAtoms = (v: number) => updateAgenticForm({ maxAtoms: v });
  const setNote = (v: string) => updateAgenticForm({ note: v });
  const setSelectedRoi = (v: string | null) => setAgenticState((s) => ({ ...s, selectedRoi: v }));
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (maxRois === 0 && maxSiPerFrame > 0) setMaxRois(maxSiPerFrame);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [maxSiPerFrame, maxRois]);

  const refreshHealth = useCallback(() => {
    if (DEMO_MODE) return; // static build: there is no agent server to ask
    fetch('/api/agent/health')
      .then(async (r) => {
        const j = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(String((j as { error?: string }).error ?? `HTTP ${r.status}`));
        return j as AgentHealth;
      })
      .then((h) => {
        setHealth(h);
        setHealthError(null);
        const cur = getAgenticState();
        if (h.defaultProvider && h.defaultProvider in PROVIDERS && h.defaultProvider !== cur.form.provider && !cur.run.runId) {
          const p = h.defaultProvider as LlmProviderId;
          setProvider(p);
          setModel(h.defaultModel || PROVIDERS[p].model);
        }
      })
      .catch((e: unknown) => {
        setHealth(null);
        setHealthError(e instanceof Error ? e.message : String(e));
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (DEMO_MODE) return;
    refreshHealth();
    void refreshAgenticRuns();
  }, [refreshHealth]);

  const frameAtoms = rawFrames[frameIdx] ?? [];
  const showingRun = run.runId !== null && run.frameIdx === frameIdx;

  const roiList = useMemo(() => Object.values(run.rois), [run.rois]);
  const structuresByRoi = useMemo(() => {
    const m: Record<string, AgentStructure[]> = {};
    for (const s of Object.values(run.structures)) (m[s.roi_id] ??= []).push(s);
    return m;
  }, [run.structures]);
  const ledgerByRoi = useMemo(() => {
    const m: Record<string, AgentLedgerRecord[]> = {};
    for (const r of run.ledger) (m[r.roi_id] ??= []).push(r);
    return m;
  }, [run.ledger]);
  const findingByRoi = useMemo(() => {
    const m: Record<string, AgentFinding> = {};
    for (const f of run.findings) m[f.roi_id] = f;
    return m;
  }, [run.findings]);

  const activeRoi = selectedRoi ? run.rois[selectedRoi] : roiList[roiList.length - 1];
  const activeStruct = activeRoi ? (structuresByRoi[activeRoi.roi_id] ?? []).slice(-1)[0] : undefined;
  const activeRelax = activeStruct
    ? [...run.ledger].reverse().find((r) => r.structure_id === activeStruct.structure_id && r.kind === 'relax')
    : undefined;

  // Frame canvas: ROI cores (solid), exact simulator structures (dashed outline + per-atom rings)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const W = 512;
    ctx.fillStyle = '#070B14';
    ctx.fillRect(0, 0, W, W);
    if (stemPixels && stemPixels.length >= (frameIdx + 1) * imageSize * imageSize) {
      const off = document.createElement('canvas');
      off.width = imageSize;
      off.height = imageSize;
      const octx = off.getContext('2d');
      if (octx) {
        const img = octx.createImageData(imageSize, imageSize);
        const start = frameIdx * imageSize * imageSize;
        for (let i = 0; i < imageSize * imageSize; i++) {
          const v = stemPixels[start + i];
          img.data[i * 4] = v;
          img.data[i * 4 + 1] = v;
          img.data[i * 4 + 2] = v;
          img.data[i * 4 + 3] = 255;
        }
        octx.putImageData(img, 0, 0);
        ctx.drawImage(off, 0, 0, W, W);
        ctx.fillStyle = 'rgba(7, 11, 20, 0.55)';
        ctx.fillRect(0, 0, W, W);
      }
    }
    for (const a of frameAtoms) {
      ctx.fillStyle = a.species === 1 ? '#F59E0B' : 'rgba(148,163,184,0.5)';
      ctx.beginPath();
      ctx.arc(a.col, a.row, a.species === 1 ? 3.6 : 1.6, 0, Math.PI * 2);
      ctx.fill();
    }
    if (!showingRun) return;
    const toPx = (vA: number) => vA / angstromPerPx;
    for (const roi of roiList) {
      const colour = STATUS_COLOURS[roi.status];
      const [x0, y0, x1, y1] = roi.bounds_A;
      for (const st of structuresByRoi[roi.roi_id] ?? []) {
        const [ox0, oy0, ox1, oy1] = st.outer_bounds_A;
        ctx.save();
        ctx.strokeStyle = colour;
        ctx.setLineDash([5, 4]);
        ctx.lineWidth = 1.2;
        ctx.strokeRect(toPx(ox0), toPx(oy0), toPx(ox1 - ox0), toPx(oy1 - oy0));
        ctx.restore();
      }
      ctx.save();
      ctx.strokeStyle = colour;
      ctx.fillStyle = `${colour}22`;
      ctx.lineWidth = roi.roi_id === activeRoi?.roi_id ? 2.6 : 1.8;
      ctx.fillRect(toPx(x0), toPx(y0), toPx(x1 - x0), toPx(y1 - y0));
      ctx.strokeRect(toPx(x0), toPx(y0), toPx(x1 - x0), toPx(y1 - y0));
      ctx.font = '600 10px "IBM Plex Mono", monospace';
      ctx.fillStyle = colour;
      ctx.fillText(roi.roi_id, toPx(x0) + 2, Math.max(10, toPx(y0) - 3));
      ctx.restore();
    }
    if (activeStruct) {
      const zs = activeRelax?.relaxed_z_A;
      activeStruct.atom_indices.forEach((gi, k) => {
        const a = frameAtoms[gi];
        if (!a) return;
        const role = activeStruct.roles[k];
        ctx.beginPath();
        ctx.arc(a.col, a.row, role === 'anchor_si' ? 7 : 4.2, 0, Math.PI * 2);
        if (zs && role !== 'buffer') {
          ctx.fillStyle = zColour(zs[k]);
          ctx.fill();
        }
        ctx.strokeStyle = ROLE_COLOURS[role] ?? '#fff';
        ctx.lineWidth = role === 'anchor_si' ? 2 : 1;
        ctx.stroke();
      });
    }
  }, [stemPixels, imageSize, frameIdx, frameAtoms, angstromPerPx, showingRun, roiList, structuresByRoi, activeRoi, activeStruct, activeRelax]);

  const upsertRoiBox = useCallback(
    (runId: string, roi: AgentRoi, st?: AgentStructure) => {
      const id = `agent_${runId}_${roi.roi_id}`;
      const bounds = st ? st.outer_bounds_A : roi.bounds_A;
      const atomIdx = st ? st.atom_indices : roi.core_atom_indices;
      const atoms = rawFrames[roi.frame_idx] ?? [];
      const siIndices = atomIdx.filter((i) => atoms[i]?.species === 1);
      onRemoveBox(id);
      onUpsertBox({
        id,
        frameIdx: roi.frame_idx,
        source: 'agent',
        label: st ? `${roi.roi_id}/${st.structure_id} MACE input (${st.n_atoms} atoms)` : `${roi.roi_id} proposed core`,
        category: 'custom',
        xMinA: bounds[0],
        yMinA: bounds[1],
        xMaxA: bounds[2],
        yMaxA: bounds[3],
        anchorSiIdx: roi.anchor_si_idx ?? undefined,
        cCount: atomIdx.length - siIndices.length,
        siCount: siIndices.length,
        siIndices,
        rationale: roi.rationale,
        createdAtIso: new Date().toISOString(),
      });
    },
    [onRemoveBox, onUpsertBox, rawFrames]
  );

  const runFx = { upsertRoiBox, onRecordSiteReview, onUpsertRun, onFinished: refreshHealth };

  const handleDemo = async (mode: 'replay' | 'final') => {
    setLoadingRun(true);
    setLoadError(null);
    try {
      const fi = await (mode === 'replay' ? replayDemoRun(runFx) : loadDemoRun(runFx));
      onChangeFrameIdx?.(fi);
    } catch (e) {
      setLoadError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoadingRun(false);
    }
  };

  // Static build: show the recorded run on first visit so the tab is never empty.
  useEffect(() => {
    if (DEMO_MODE && !getAgenticState().run.runId) void handleDemo('final');
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const runBody = (fi: number, extra: Record<string, unknown> = {}) => ({
    frameIdx: fi,
    angstromPerPx,
    frameAtoms: rawFrames[fi] ?? [],
    imagePx: 512,
    maxRois,
    maxSimsPerRoi,
    maxAtoms,
    objectiveNote: note.trim() || undefined,
    llm: {
      provider,
      model: model.trim() || (provider === 'scripted' ? 'scripted-demo' : PROVIDERS[provider].model),
      baseUrl: baseUrl.trim() || undefined,
    },
    ...extra,
  });

  const handleRun = () => {
    void startAgenticRun(frameIdx, runBody(frameIdx), { upsertRoiBox, onRecordSiteReview, onUpsertRun, onFinished: refreshHealth });
  };

  // Continue the shown saved run: the server restores its ROIs, structures and ledger, then a fresh
  // LLM conversation picks up from a briefing of that state.
  const handleResume = () => {
    if (!run.runId) return;
    const fi = run.frameIdx;
    const done = run.budget?.rois_simulated ?? 0;
    if (maxRois < done) setMaxRois(done);
    onChangeFrameIdx?.(fi);
    void startAgenticRun(fi, runBody(fi, { maxRois: Math.max(maxRois, done), resumeFrom: run.runId }), {
      upsertRoiBox,
      onRecordSiteReview,
      onUpsertRun,
      onFinished: refreshHealth,
    });
  };

  const handleLoadRun = async (runId: string) => {
    if (!runId) return;
    setLoadingRun(true);
    setLoadError(null);
    try {
      const runFrame = await loadAgenticRun(runId, { upsertRoiBox, onRecordSiteReview, onUpsertRun, onFinished: refreshHealth });
      onChangeFrameIdx?.(runFrame);
    } catch (e) {
      setLoadError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoadingRun(false);
    }
  };

  const handleStop = () => {
    void stopAgenticRun();
  };

  const handleExportTrace = () => {
    if (run.runId) onDownloadTextFile(`agentic_run_${run.runId}.json`, buildAgenticRunExportJson(), 'application/json');
  };

  const latestCut = (pair: AgentCutoff['pair']) => [...run.cutoffs].reverse().find((c) => c.pair === pair);
  const handleApplyCutoffs = () => {
    const cc = latestCut('C-C');
    const sic = latestCut('Si-C');
    const sisi = latestCut('Si-Si');
    onUpdateConfig({
      cutoffStrategy: 'custom',
      rCutCcA: cc?.cutoff_A ?? config.rCutCcA,
      rCutSicA: sic?.cutoff_A ?? config.rCutSicA,
      rCutSisiA: sisi?.cutoff_A ?? config.rCutSisiA,
    });
    setAgenticState((s) => ({ ...s, appliedCutoffs: true }));
  };

  const running = run.status === 'running';
  const activeServerRun = savedRuns.find((r) => r.status === 'running');
  const savedEntry = savedRuns.find((r) => r.run_id === run.runId);
  const resumable = Boolean(savedEntry && savedEntry.status !== 'unknown' && savedEntry.status !== 'running');
  const backendBadge = health
    ? health.backend === 'mace'
      ? { cls: 'border-emerald-300 bg-emerald-50 text-emerald-800', text: `MACE-MP-0 · ${health.mace.device}${health.mace.gpu ? ` · ${health.mace.gpu}` : ''}` }
      : health.backend === 'surrogate'
        ? { cls: 'border-orange-300 bg-orange-50 text-orange-800', text: 'SURROGATE backend (MACE unavailable)' }
        : { cls: 'border-rose-300 bg-rose-50 text-rose-800', text: 'Backend unavailable' }
    : { cls: 'border-rose-300 bg-rose-50 text-rose-800', text: 'Agent server unreachable' };
  const keyOk = provider === 'ollama' || provider === 'scripted' || Boolean(health?.providers?.[provider]);

  return (
    <section className="border-t border-slate-900" data-testid="agentic-mace-panel">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 py-2.5">
        <div className="flex items-center gap-2">
          <Bot className="h-4 w-4 text-blue-600" aria-hidden="true" />
          <div>
            <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">Agentic MACE Workflow</h2>
            <p className="mt-0.5 text-[11px] text-slate-500">
              The LLM surveys raw frame geometry, chooses ambiguous Si / carbon regions, builds the exact structures and simulation
              parameters, and reports values copied from an immutable simulation ledger.
            </p>
          </div>
        </div>
        {DEMO_MODE ? (
          <span className="border border-blue-300 bg-blue-50 px-2 py-0.5 font-mono text-[10.5px] text-blue-800">
            Recorded run{run.backend ? ` · ${run.backend.backend === 'mace' ? 'MACE-MP-0' : run.backend.backend}${run.backend.device ? ` · ${run.backend.device}` : ''}${run.backend.gpu ? ` · ${run.backend.gpu}` : ''}` : ''}
          </span>
        ) : (
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setShowSurrogateDesc((v) => !v)}
            className={`border px-2 py-0.5 font-mono text-[10.5px] ${backendBadge.cls}`}
            title="Simulation backend on the agent server"
          >
            {backendBadge.text}
          </button>
          <span className={`border px-2 py-0.5 font-mono text-[10.5px] ${keyOk ? 'border-emerald-200 bg-emerald-50 text-emerald-800' : 'border-amber-200 bg-amber-50 text-amber-800'}`}>
            {keyOk ? `${provider} key on agent server` : `set ${provider} key on agent server`}
          </span>
        </div>
        )}
      </div>

      {DEMO_MODE && (
        <>
          <div className="mt-2 flex items-start gap-2 border border-blue-200 bg-blue-50/70 px-3 py-2 text-[11px] text-blue-950">
            <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-blue-700" />
            <div>
              <div className="font-semibold">Live demo: a recorded agent run</div>
              <div className="mt-0.5">
                This static site has no agent server, so it shows a real run recorded earlier
                {runMeta ? ` (${runMeta.provider} ${runMeta.model}` : ''}
                {runMeta && run.backend ? `, ${run.backend.backend === 'mace' ? 'MACE-MP-0' : run.backend.backend} on ${run.backend.gpu ?? run.backend.device ?? 'CPU'}` : ''}
                {runMeta ? ')' : ''}
                {runMeta?.resumedFrom ? ', stopped once and resumed' : ''}. Every number comes from that run&apos;s simulation ledger.
                To start new runs on your own frames and LLM,{' '}
                <a href={README_GETTING_STARTED} target="_blank" rel="noreferrer" className="font-semibold underline">
                  run the app locally
                </a>
                .
              </div>
            </div>
          </div>
          <div className="mt-2 flex flex-wrap items-center gap-2">
            {replaying ? (
              <button type="button" onClick={stopDemoReplay} className="inline-flex h-9 items-center gap-1 border border-rose-600 bg-rose-600 px-3 text-xs font-medium text-white">
                <Square className="h-3 w-3" />
                <span>Stop replay</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={() => void handleDemo('replay')}
                disabled={loadingRun}
                className="inline-flex h-9 items-center gap-1.5 border border-blue-600 bg-blue-600 px-3.5 text-xs font-medium text-white hover:bg-blue-700 disabled:opacity-50"
              >
                <Play className="h-3.5 w-3.5" />
                <span>Replay recorded run</span>
              </button>
            )}
            <button
              type="button"
              onClick={() => void handleDemo('final')}
              disabled={loadingRun}
              className="inline-flex h-9 items-center gap-1.5 border border-slate-900 bg-slate-900 px-3.5 text-xs font-medium text-white disabled:opacity-50"
            >
              <FolderOpen className="h-3.5 w-3.5" />
              <span>{replaying ? 'Skip to final result' : 'Show final result'}</span>
            </button>
          </div>
          {loadError && (
            <div role="alert" className="mt-1 text-[11px] text-rose-700">
              {loadError}
            </div>
          )}
        </>
      )}

      {!DEMO_MODE && (
      <>

      {(showSurrogateDesc || health?.backend === 'surrogate') && health && (
        <div className={`mt-2 border px-3 py-2 text-[11px] ${health.backend === 'mace' ? 'border-emerald-200 bg-emerald-50/60 text-emerald-900' : 'border-orange-300 bg-orange-50 text-orange-900'}`}>
          <div className="font-semibold">{health.backend === 'mace' ? 'Backend: MACE-MP-0' : 'Backend: SURROGATE — results are NOT MACE'}</div>
          <div className="mt-0.5">{health.backendInfo.description}</div>
          {health.backend !== 'mace' && health.mace.error && <div className="mt-0.5 font-mono text-[10px]">MACE import error: {health.mace.error}</div>}
        </div>
      )}
      {healthError && (
        <div role="alert" className="mt-2 flex items-start gap-2 border border-rose-300 bg-rose-50 px-3 py-2 text-[11px] text-rose-900">
          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          <div>
            <div className="font-semibold">Python agent server not reachable</div>
            <div>{healthError}</div>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 gap-2.5 py-3 md:grid-cols-3">
        <label className="text-[10.5px] font-medium text-slate-600">
          LLM provider
          <select
            value={provider}
            disabled={running}
            onChange={(e) => {
              if (e.target.value === 'scripted') {
                setProvider('scripted');
                setModel('scripted-demo');
                setBaseUrl('');
                return;
              }
              const p = e.target.value as LlmProviderId;
              setProvider(p);
              setModel(PROVIDERS[p].model);
              setBaseUrl(PROVIDERS[p].baseUrl);
            }}
            className="mt-1 h-9 w-full border border-slate-300 bg-white px-2 text-xs text-slate-900"
          >
            {(Object.keys(PROVIDERS) as LlmProviderId[]).map((p) => (
              <option key={p} value={p}>
                {PROVIDERS[p].label}
              </option>
            ))}
            {health?.scriptedDemo && <option value="scripted">Scripted demo (offline, no LLM)</option>}
          </select>
        </label>
        <label className="text-[10.5px] font-medium text-slate-600">
          Model ID
          <input value={model} disabled={running} onChange={(e) => setModel(e.target.value)} className="mt-1 h-9 w-full border border-slate-300 bg-white px-2 font-mono text-xs" />
        </label>
        <label className="text-[10.5px] font-medium text-slate-600">
          Base URL (optional)
          <input value={baseUrl} disabled={running} onChange={(e) => setBaseUrl(e.target.value)} placeholder="provider default" className="mt-1 h-9 w-full border border-slate-300 bg-white px-2 font-mono text-xs" />
        </label>
        <label className="text-[10.5px] font-medium text-slate-600">
          Max ROIs simulated (budget)
          <input
            type="number"
            min={1}
            max={500}
            value={maxRois}
            disabled={running}
            onChange={(e) => setMaxRois(Math.max(1, Math.min(500, Number(e.target.value) || 1)))}
            className="mt-1 h-9 w-full border border-slate-300 bg-white px-2 font-mono text-xs"
          />
          <span className="text-[10px] font-normal text-slate-500">default = max Si in any frame ({maxSiPerFrame}); set to your compute</span>
        </label>
        <label className="text-[10.5px] font-medium text-slate-600">
          Max simulations per ROI
          <input type="number" min={1} max={20} value={maxSimsPerRoi} disabled={running} onChange={(e) => setMaxSimsPerRoi(Math.max(1, Math.min(20, Number(e.target.value) || 1)))} className="mt-1 h-9 w-full border border-slate-300 bg-white px-2 font-mono text-xs" />
        </label>
        <label className="text-[10.5px] font-medium text-slate-600">
          Max atoms per structure
          <input type="number" min={20} max={2000} value={maxAtoms} disabled={running} onChange={(e) => setMaxAtoms(Math.max(20, Math.min(2000, Number(e.target.value) || 20)))} className="mt-1 h-9 w-full border border-slate-300 bg-white px-2 font-mono text-xs" />
        </label>
      </div>
      <div className="flex flex-col gap-2 lg:flex-row lg:items-center">
        <input
          value={note}
          disabled={running}
          onChange={(e) => setNote(e.target.value)}
          placeholder="Optional note to the agent (the sample context is inferred from the frame itself)"
          className="h-9 flex-1 border border-slate-300 bg-white px-3 text-xs"
        />
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={handleRun}
            disabled={running || !health || health.backend === 'unavailable' || frameAtoms.length === 0}
            className="inline-flex h-9 items-center gap-1.5 border border-blue-600 bg-blue-600 px-3.5 text-xs font-medium text-white hover:bg-blue-700 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            <span>Run agent on Frame {frameIdx + 1}</span>
          </button>
          {run.runId && !running && (
            <button
              type="button"
              onClick={handleResume}
              disabled={!resumable || !health || health.backend === 'unavailable'}
              title={
                resumable
                  ? `Continue ${run.runId}: its ROIs, structures and ledger are restored and verified on the server, then the agent carries on`
                  : 'Resume needs the run saved on an up-to-date agent server (restart it if the run list shows ids only)'
              }
              className="inline-flex h-9 items-center gap-1.5 border border-blue-600 bg-white px-3.5 text-xs font-medium text-blue-700 hover:bg-blue-50 disabled:opacity-50"
            >
              <StepForward className="h-3.5 w-3.5" />
              <span>Resume agent</span>
            </button>
          )}
          {running && (
            <button type="button" onClick={handleStop} className="inline-flex h-9 items-center gap-1 border border-rose-600 bg-rose-600 px-3 text-xs font-medium text-white">
              <Square className="h-3 w-3" />
              <span>Stop</span>
            </button>
          )}
        </div>
      </div>

      <div className="mt-2 flex flex-col gap-2 lg:flex-row lg:items-center">
        <span className="text-[10.5px] font-medium text-slate-600">Saved runs</span>
        <select
          value={loadRunId}
          disabled={(running && !following) || loadingRun}
          onChange={(e) => setLoadRunId(e.target.value)}
          className="h-8 flex-1 border border-slate-300 bg-white px-2 font-mono text-[11px] text-slate-900"
          data-testid="agent-saved-runs"
        >
          <option value="">{savedRuns.length ? `Choose one of ${savedRuns.length} runs on the agent server…` : 'No runs on the agent server yet'}</option>
          {savedRuns.map((r) => (
            <option key={r.run_id} value={r.run_id}>
              {describeSavedRun(r)}
            </option>
          ))}
        </select>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => void handleLoadRun(loadRunId)}
            disabled={!loadRunId || (running && !following) || loadingRun}
            className="inline-flex h-8 items-center gap-1 border border-slate-900 bg-slate-900 px-3 text-[11px] font-medium text-white disabled:opacity-50"
          >
            <FolderOpen className="h-3.5 w-3.5" />
            <span>{loadingRun ? 'Loading…' : 'Load run'}</span>
          </button>
          <button
            type="button"
            onClick={() => void refreshAgenticRuns()}
            title="Refresh the run list"
            className="inline-flex h-8 items-center border border-slate-300 px-2 text-slate-700"
          >
            <RefreshCw className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
      {(loadError || savedRunsError) && (
        <div role="alert" className="mt-1 text-[11px] text-rose-700">
          {loadError ?? `Could not list runs: ${savedRunsError}`}
        </div>
      )}
      {savedRuns.some((r) => r.status === 'unknown') && (
        <div className="mt-1 text-[11px] text-slate-500">
          The agent server is running older code (run list shows ids only). Restart it for run summaries and live follow.
        </div>
      )}
      {!running && activeServerRun && activeServerRun.run_id !== run.runId && (
        <div className="mt-2 flex flex-wrap items-center gap-2 border border-amber-300 bg-amber-50 px-3 py-1.5 text-[11px] text-amber-900">
          <span>
            Run {activeServerRun.run_id} is still going on the agent server (frame {(activeServerRun.frame_idx ?? 0) + 1}).
          </span>
          <button type="button" onClick={() => void handleLoadRun(activeServerRun.run_id)} className="font-semibold underline">
            Follow it
          </button>
        </div>
      )}
      </>
      )}

      {(running || run.statusMessage) && (
        <div className="mt-2 border border-blue-200 bg-blue-50/70 px-3 py-1.5 font-mono text-[11px] text-blue-900">
          {run.statusMessage}
          {run.simProgress ? ` · ${run.simProgress}` : ''}
          {run.budget && ` · ROIs simulated ${run.budget.rois_simulated}/${run.budget.max_rois_simulated} · sims ${run.budget.simulations_run}`}
        </div>
      )}
      {run.error && (
        <div role="alert" className="mt-2 border border-rose-300 bg-rose-50 px-3 py-1.5 text-[11px] text-rose-900">
          {run.error}
        </div>
      )}
      {run.runId && run.frameIdx !== frameIdx && (
        <div className="mt-2 text-[11px] text-slate-500">Showing frame {frameIdx + 1}; the last agent run was on frame {run.frameIdx + 1}.</div>
      )}

      <div className="grid grid-cols-1 gap-4 py-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <div className="flex flex-col gap-2">
          <div className="border border-slate-800 bg-[#070B14]">
            <canvas ref={canvasRef} width={512} height={512} className="block aspect-square max-h-[420px] w-full object-contain" data-testid="agent-roi-canvas" />
          </div>
          <div className="flex flex-wrap gap-x-3 gap-y-1 font-mono text-[10px] text-slate-600">
            <span>solid = ROI core</span>
            <span>dashed = exact structure sent to simulator</span>
            <span style={{ color: '#CA8A04' }}>● anchor Si</span>
            <span style={{ color: '#0891B2' }}>○ core</span>
            <span style={{ color: '#7C3AED' }}>○ buffer</span>
            <span>fill = relaxed z (blue below · amber above)</span>
          </div>
          {run.integrity && (
            <div className="border border-slate-300 bg-white px-3 py-2 text-[11px]">
              <div className="flex items-center gap-1.5 font-semibold text-slate-900">
                <ShieldCheck className="h-3.5 w-3.5 text-emerald-600" /> Integrity
              </div>
              <div className="mt-1 grid grid-cols-2 gap-x-3 font-mono text-[10.5px] tabular-nums">
                <span>ledger records</span>
                <span>{run.integrity.records}</span>
                <span>hash chain</span>
                <span className={run.integrity.chain_ok ? 'text-emerald-700' : 'text-rose-700'}>{run.integrity.chain_ok ? 'verified' : 'BROKEN'}</span>
                <span>unmatched numeric claims</span>
                <span className={run.integrity.unmatched_numeric_claims ? 'text-rose-700' : 'text-emerald-700'}>{run.integrity.unmatched_numeric_claims}</span>
                <span>rejected parameters</span>
                <span>{run.integrity.rejected_parameter_calls}</span>
              </div>
            </div>
          )}
          {run.runId && (
            <div className="flex flex-wrap gap-2">
              <button type="button" onClick={handleExportTrace} className="inline-flex items-center gap-1 border border-slate-300 px-2.5 py-1 text-[11px] font-medium text-slate-700">
                <Download className="h-3 w-3" /> {running ? 'Export live trace so far (JSON)' : 'Export trace (JSON)'}
              </button>
              {run.reportHtmlUrl && (
                <a href={run.reportHtmlUrl} download className="inline-flex items-center gap-1 border border-slate-900 bg-slate-900 px-2.5 py-1 text-[11px] font-medium text-white">
                  <Download className="h-3 w-3" /> Report (HTML / print to PDF)
                </a>
              )}
              {run.reportJsonUrl && (
                <a href={run.reportJsonUrl} download className="inline-flex items-center gap-1 border border-slate-300 px-2.5 py-1 text-[11px] font-medium text-slate-700">
                  <Download className="h-3 w-3" /> Report JSON (server ledger)
                </a>
              )}
              {run.cutoffs.length > 0 && (
                <button type="button" onClick={handleApplyCutoffs} className="inline-flex items-center gap-1 border border-emerald-700 bg-emerald-700 px-2.5 py-1 text-[11px] font-medium text-white">
                  <Check className="h-3 w-3" /> {appliedCutoffs ? 'Ledger cutoffs applied' : 'Apply ledger-derived cutoffs to pipeline'}
                </button>
              )}
            </div>
          )}
          {run.finalSummary && (
            <div className="border-l-2 border-emerald-500 pl-2.5 text-[11.5px] text-slate-800">
              <div className="font-semibold">Agent summary</div>
              <p className="mt-0.5 whitespace-pre-wrap">{run.finalSummary}</p>
            </div>
          )}
        </div>

        <div className="flex max-h-[680px] flex-col gap-2 overflow-y-auto pr-1">
          {roiList.length === 0 && (
            <div className="border border-dashed border-slate-300 bg-slate-50 p-4 text-center text-xs text-slate-600">
              No ROIs yet. The agent decides which regions need simulation; nothing is pre-selected.
            </div>
          )}
          {roiList.map((roi) => {
            const structs = structuresByRoi[roi.roi_id] ?? [];
            const recs = ledgerByRoi[roi.roi_id] ?? [];
            const f = findingByRoi[roi.roi_id];
            const cuts = run.cutoffs.filter((c) => c.roi_id === roi.roi_id);
            return (
              <button
                type="button"
                key={roi.roi_id}
                onClick={() => setSelectedRoi(roi.roi_id)}
                className={`border-l-2 py-1.5 pl-2.5 pr-2 text-left text-[11px] ${roi.roi_id === activeRoi?.roi_id ? 'bg-blue-50/60' : 'hover:bg-slate-50'}`}
                style={{ borderLeftColor: STATUS_COLOURS[roi.status] }}
              >
                <div className="flex flex-wrap items-center justify-between gap-1 font-mono">
                  <span className="font-semibold text-slate-900">
                    {roi.roi_id} · {roi.label}
                  </span>
                  <span className="text-[10px] text-slate-500">
                    {roi.target_kind} · P{roi.priority} · {roi.status}
                  </span>
                </div>
                <p className="mt-0.5 italic text-slate-600">{roi.rationale}</p>
                {structs.map((st) => (
                  <div key={st.structure_id} className="mt-1 font-mono text-[10px] text-indigo-800">
                    {st.structure_id}: {st.n_atoms} atoms ({st.n_Si} Si) · buffer {fmt(st.params.buffer_width_A, 2)} Å · z₀ {fmt(st.params.z_seed_default_A, 2)} Å · xy {String(st.params.core_xy_mode)} · buffer {String(st.params.buffer_mode)}
                  </div>
                ))}
                {recs.map((r) => {
                  const o = r.outputs as Record<string, unknown>;
                  const sites = (o.si_sites as { atom_idx: number; height_above_buffer_plane_A: number; mean_SiC_bond_3D_A: number | null }[] | undefined) ?? [];
                  const anchor = sites.find((x) => x.atom_idx === roi.anchor_si_idx);
                  const ps = o.pair_stats as Record<string, { bonded_mean_r_A: number | null; bonded_max_mu_plus_3sigma_A: number | null }> | undefined;
                  return (
                    <div key={r.result_id} className={`mt-1 border-l pl-2 font-mono text-[10px] ${r.backend === 'mace' ? 'border-blue-400 text-slate-800' : 'border-orange-400 text-orange-900'}`}>
                      <span className="font-semibold">
                        {r.result_id} {r.kind.toUpperCase()} [{r.backend}]
                      </span>{' '}
                      {r.kind === 'relax'
                        ? `ΔE ${fmt(o.energy_change_eV, 3)} eV · fmax ${fmt(o.final_fmax_eV_A, 3)} · ${o.converged ? 'converged' : 'not converged'}${anchor ? ` · Si h ${fmt(anchor.height_above_buffer_plane_A, 3)} Å · ⟨Si–C⟩ ${fmt(anchor.mean_SiC_bond_3D_A, 3)} Å` : ''}`
                        : `T ${fmt(o.mean_temperature_K, 0)} K · ${fmt(o.simulated_time_fs, 0)} fs${ps ? Object.entries(ps).map(([k, v]) => ` · ${k} μ ${fmt(v.bonded_mean_r_A, 3)} / max μ+3σ ${fmt(v.bonded_max_mu_plus_3sigma_A, 3)} Å`).join('') : ''}`}
                      <div className="font-sans italic text-slate-500">{r.rationale}</div>
                    </div>
                  );
                })}
                {cuts.map((c, i) => (
                  <div key={i} className="mt-1 font-mono text-[10px] text-purple-800">
                    cutoff {c.pair} = {fmt(c.cutoff_A, 4)} Å (server-derived from {c.source_result_id})
                  </div>
                ))}
                {f && f.type === 'finding' && (
                  <div className="mt-1 border-l-2 border-emerald-400 pl-2 text-slate-800">
                    <span className="font-semibold">Finding ({f.confidence}):</span> {f.interpretation}
                    {f.claim_check.n_unmatched > 0 && (
                      <div className="mt-0.5 font-mono text-[10px] text-rose-700">
                        ⚠ unmatched numeric claims: {f.claim_check.claims.filter((c) => !c.matched).map((c) => c.text).join(', ')}
                      </div>
                    )}
                  </div>
                )}
              </button>
            );
          })}

          {run.rejections.length > 0 && (
            <div className="border border-amber-200 bg-amber-50/60 px-2.5 py-1.5 text-[10.5px] text-amber-900">
              <div className="font-semibold">Rejected parameters ({run.rejections.length})</div>
              {run.rejections.map((r, i) => (
                <div key={i} className="font-mono text-[10px]">
                  turn {r.turn} · {r.tool}: {r.param}={JSON.stringify(r.value)} → allowed {r.allowed}
                </div>
              ))}
            </div>
          )}

          {run.turns.length > 0 && (
            <details className="border-t border-slate-200 pt-1.5 text-[11px]">
              <summary className="cursor-pointer font-semibold text-slate-700">Live agent trace ({run.turns.length} turns, {run.toolLog.length} tool calls)</summary>
              {run.turns.map((t) => (
                <div key={t.turn} className="mt-1.5 border-t border-slate-100 pt-1">
                  <div className="font-mono text-[10px] font-semibold text-slate-600">TURN {t.turn}</div>
                  {t.assistant_text.map((x, i) => (
                    <p key={i} className="border-l-2 border-blue-300 pl-2 italic text-slate-600 whitespace-pre-wrap">
                      {x}
                    </p>
                  ))}
                  {run.toolLog
                    .filter((c) => c.turn === t.turn)
                    .map((c, i) => (
                      <div key={i} className="font-mono text-[10px]">
                        <span className={c.status === 'ok' ? 'text-blue-700' : 'text-rose-700'}>{c.tool}</span> [{c.status}, {c.duration_s}s]
                      </div>
                    ))}
                </div>
              ))}
            </details>
          )}
          {run.status === 'complete' && (
            <div className="flex items-center gap-1.5 text-[11px] text-emerald-700">
              <CheckCircle2 className="h-3.5 w-3.5" /> Run complete
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
