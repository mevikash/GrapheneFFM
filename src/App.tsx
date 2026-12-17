import { useCallback, useEffect, useMemo, useState } from 'react';
import { BenchmarksView } from './components/BenchmarksView';
import { DefectMaceView } from './components/DefectMaceView';
import { MdValidationView } from './components/MdValidationView';
import { PotentialsView } from './components/PotentialsView';
import { SiDynamicsView } from './components/SiDynamicsView';
import { StemLatticeView } from './components/StemLatticeView';
import { TopBar, type LabTab } from './components/TopBar';
import { computeComparativeBenchmarks } from './physics/benchmarks';
import { unpackStemFrames } from './physics/calibration';
import { buildComprehensiveBundleJson, buildJsonReport } from './physics/exportCode';
import { catalogUniqueSiEnvironmentsAllFrames } from './physics/maceDefectEngine';
import type {
  AgentRunRecord,
  AgentSiteReview,
  AnalysisConfig,
  DefectBoundingBox,
  RawAtom,
  StemCoordsPayload,
} from './physics/types';
import { DEFAULT_ANALYSIS_CONFIG, runFullAnalysis } from './physics/validation';

export default function App() {
  const [activeTab, setActiveTab] = useState<LabTab>('stem');
  const [rawFrames, setRawFrames] = useState<RawAtom[][] | null>(null);
  const [stemPixels, setStemPixels] = useState<Uint8Array | null>(null);
  const [imageSize, setImageSize] = useState(256);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [config, setConfig] = useState<AnalysisConfig>(DEFAULT_ANALYSIS_CONFIG);

  // Optional MACE-MCP + BYO-LLM shared state: strictly empty / nothing preconfigured on startup
  const [boundingBoxes, setBoundingBoxes] = useState<DefectBoundingBox[]>([]);
  const [reviewedSites, setReviewedSites] = useState<Record<string, AgentSiteReview>>({});
  const [agentRuns, setAgentRuns] = useState<AgentRunRecord[]>([]);
  const [selectedSiKeys, setSelectedSiKeys] = useState<string[]>([]);
  const [optionalMaceOverlay, setOptionalMaceOverlay] = useState<boolean>(false);

  // Load real 50-frame HAADF-STEM coordinate & grayscale datasets
  useEffect(() => {
    let cancelled = false;

    async function loadDataset() {
      try {
        const [coordRes, imgRes] = await Promise.all([
          fetch('./data/stem_coords.json'),
          fetch('./data/stem_frames_256.bin'),
        ]);

        if (!coordRes.ok) {
          throw new Error(`Failed to load atomic coordinates (${coordRes.status})`);
        }
        const payload = (await coordRes.json()) as StemCoordsPayload;
        const frames = unpackStemFrames(payload);

        let pixels: Uint8Array | null = null;
        if (imgRes.ok) {
          const buf = await imgRes.arrayBuffer();
          pixels = new Uint8Array(buf);
        }

        if (!cancelled) {
          setImageSize(payload.imageSize || 256);
          setRawFrames(frames);
          setStemPixels(pixels);
        }
      } catch (err) {
        if (!cancelled) {
          setLoadError(err instanceof Error ? err.message : 'Unable to load STEM dataset.');
        }
      }
    }

    loadDataset();
    return () => {
      cancelled = true;
    };
  }, []);

  const analysis = useMemo(() => {
    if (!rawFrames || rawFrames.length === 0) return null;
    return runFullAnalysis(rawFrames, config);
  }, [rawFrames, config]);

  const siCatalog = useMemo(() => {
    if (!rawFrames || !analysis) return null;
    return catalogUniqueSiEnvironmentsAllFrames(rawFrames, analysis.calibration.angstromPerPx);
  }, [rawFrames, analysis]);

  const benchmarks = useMemo(() => {
    if (!analysis || !siCatalog) return null;
    return computeComparativeBenchmarks(analysis, siCatalog, reviewedSites);
  }, [analysis, siCatalog, reviewedSites]);

  const handleUpdateConfig = useCallback((partial: Partial<AnalysisConfig>) => {
    setConfig((prev) => ({ ...prev, ...partial }));
  }, []);

  const handleAddBoundingBox = useCallback((box: DefectBoundingBox) => {
    setBoundingBoxes((prev) => {
      if (prev.some((b) => b.id === box.id)) return prev;
      return [box, ...prev];
    });
  }, []);

  const handleRemoveBoundingBox = useCallback((boxId: string) => {
    setBoundingBoxes((prev) => prev.filter((b) => b.id !== boxId));
  }, []);

  const handleUpsertRun = useCallback((run: AgentRunRecord) => {
    setAgentRuns((prev) => {
      const idx = prev.findIndex((r) => r.runId === run.runId);
      if (idx === -1) return [run, ...prev];
      const next = [...prev];
      next[idx] = run;
      return next;
    });
  }, []);

  const handleRecordSiteReview = useCallback((review: AgentSiteReview) => {
    setOptionalMaceOverlay(true);
    setReviewedSites((prev) => ({
      ...prev,
      [review.key]: review,
    }));
  }, []);

  const handleResetAgentWorkflow = useCallback(() => {
    setAgentRuns([]);
    setReviewedSites({});
    setBoundingBoxes([]);
    setSelectedSiKeys([]);
    setOptionalMaceOverlay(false);
  }, []);

  const handleDownloadTextFile = useCallback((filename: string, content: string, mime: string) => {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  }, []);

  const handleExportReport = useCallback(() => {
    if (!analysis) return;
    if (siCatalog && benchmarks) {
      handleDownloadTextFile(
        'graphene_force_field_bundle.json',
        buildComprehensiveBundleJson({
          analysis,
          catalog: siCatalog,
          boundingBoxes,
          reviewedSites,
          agentRuns,
          benchmarks,
        }),
        'application/json'
      );
      return;
    }
    handleDownloadTextFile(
      'graphene_force_field_report.json',
      buildJsonReport(analysis),
      'application/json'
    );
  }, [analysis, siCatalog, benchmarks, boundingBoxes, reviewedSites, agentRuns, handleDownloadTextFile]);

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-[#0F172A]">
      <TopBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        onExportJson={handleExportReport}
        fovNm={analysis?.calibration.fovNm}
        frameCount={analysis?.summaryCounts.frames}
      />

      <main className="mx-auto max-w-[1440px] px-4 py-4 sm:px-6">
        {loadError && (
          <div
            role="alert"
            className="border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800"
          >
            <strong className="font-semibold">Dataset Loading Error:</strong> {loadError}
          </div>
        )}

        {!loadError && !analysis && (
          <div className="flex min-h-[420px] flex-col items-center justify-center border border-slate-200 bg-white p-8 text-center">
            <div className="h-6 w-6 animate-spin rounded-full border-2 border-slate-300 border-t-blue-600" />
            <p className="mt-3 text-sm font-medium text-slate-800">
              Calibrating 50-Frame HAADF-STEM Stack &amp; Fitting Interatomic Potentials
            </p>
            <p className="mt-1 font-mono text-xs text-slate-500">
              3DStack13-1 · Valleti, Ziatdinov, Kalinin (Science Advances 2021)
            </p>
          </div>
        )}

        {analysis && siCatalog && benchmarks && (
          <>
            {/* Compact Scientific Context Banner with C & Si Counts */}
            <div className="mb-4 flex flex-wrap items-center justify-between gap-x-6 gap-y-2 border border-slate-200 bg-white px-4 py-2.5 text-xs">
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
                <span className="font-semibold text-slate-900">
                  Challenge 2.2 · Si-Doped Graphene Force-Field Discovery
                </span>
                <span className="font-mono text-[11px] font-semibold text-blue-700 tabular-nums">
                  C: {analysis.summaryCounts.totalC.toLocaleString()} ({analysis.summaryCounts.meanCPerFrame.toFixed(0)}/fr)
                </span>
                <span className="font-mono text-[11px] font-semibold text-amber-700 tabular-nums">
                  Si: {analysis.summaryCounts.totalSi.toLocaleString()} ({analysis.summaryCounts.meanSiPerFrame.toFixed(1)}/fr)
                </span>
                <span className="font-mono text-[11px] text-slate-500 tabular-nums">
                  C–C r₀ = {analysis.ccPmf.morse.r0.toFixed(3)} Å · Si@C3 r₀ ={' '}
                  {analysis.sic3Pmf.morse.r0.toFixed(3)} Å · Si@C4 r₀ ={' '}
                  {analysis.sic4Pmf.morse.r0.toFixed(3)} Å · Si–Si r₀ ={' '}
                  {analysis.sisiPmf.morse.r0.toFixed(3)} Å
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] text-slate-500 tabular-nums">
                <span>
                  MACE-MCP Reviews: {Object.keys(reviewedSites).length}/{siCatalog.totalSiSites}
                </span>
                <span>
                  k_B T_eff = {analysis.kbtEffEv.toFixed(3)} eV ({Math.round(analysis.tEffK)} K) ·{' '}
                  {analysis.validation.checks.filter((c) => c.status === 'pass').length}/
                  {analysis.validation.checks.length} checks pass
                </span>
              </div>
            </div>

            {activeTab === 'stem' && (
              <StemLatticeView
                analysis={analysis}
                stemPixels={stemPixels}
                imageSize={imageSize}
                config={config}
                onUpdateConfig={handleUpdateConfig}
                boundingBoxes={boundingBoxes}
                reviewedSites={reviewedSites}
              />
            )}

            {activeTab === 'mace' && (
              <DefectMaceView
                analysis={analysis}
                rawFrames={rawFrames!}
                stemPixels={stemPixels}
                imageSize={imageSize}
                siCatalog={siCatalog}
                config={config}
                onUpdateConfig={handleUpdateConfig}
                boundingBoxes={boundingBoxes}
                onAddBoundingBox={handleAddBoundingBox}
                onRemoveBoundingBox={handleRemoveBoundingBox}
                reviewedSites={reviewedSites}
                onRecordSiteReview={handleRecordSiteReview}
                agentRuns={agentRuns}
                onUpsertRun={handleUpsertRun}
                selectedSiKeys={selectedSiKeys}
                onChangeSelectedSiKeys={setSelectedSiKeys}
                optionalMaceOverlay={optionalMaceOverlay}
                onToggleOptionalOverlay={setOptionalMaceOverlay}
                onResetWorkflow={handleResetAgentWorkflow}
                onDownloadTextFile={handleDownloadTextFile}
              />
            )}

            {activeTab === 'potentials' && (
              <PotentialsView
                analysis={analysis}
                config={config}
                onUpdateConfig={handleUpdateConfig}
              />
            )}

            {activeTab === 'md' && <MdValidationView analysis={analysis} />}

            {activeTab === 'dynamics' && <SiDynamicsView analysis={analysis} />}

            {activeTab === 'benchmarks' && (
              <BenchmarksView
                analysis={analysis}
                siCatalog={siCatalog}
                boundingBoxes={boundingBoxes}
                reviewedSites={reviewedSites}
                agentRuns={agentRuns}
                benchmarks={benchmarks}
                onDownloadTextFile={handleDownloadTextFile}
              />
            )}
          </>
        )}
      </main>
    </div>
  );
}
