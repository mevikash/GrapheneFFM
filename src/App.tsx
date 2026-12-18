import { useCallback, useEffect, useMemo, useState } from 'react';
import { BenchmarksView } from './components/BenchmarksView';
import { DefectMaceView } from './components/DefectMaceView';
import { MdValidationView } from './components/MdValidationView';
import { PotentialsView } from './components/PotentialsView';
import { ReferenceView } from './components/ReferenceView';
import { SavedStatePanel, summariseImport, type ImportReport } from './components/SavedStatePanel';
import { DevelopmentStatusPanel } from './components/DevelopmentStatusPanel';
import { ErrorBoundary } from './components/ErrorBoundary';
import {
  loadSavedAgentState,
  mergeAgentState,
  parseImportFile,
  saveAgentState,
  type ImportResult,
} from './physics/savedState';
import { SiDynamicsView } from './components/SiDynamicsView';
import { StemLatticeView } from './components/StemLatticeView';
import { TABS, TopBar, type LabTab } from './components/TopBar';
import { computeReferenceComparison } from './physics/benchmarks';
import { REFERENCE_DATA } from './physics/referenceData';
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

const SECTION_ABSTRACTS: Record<LabTab, string> = {
  stem:
    'Fifty HAADF-STEM frames are calibrated from the C–C pair spectrum, atoms are classified by Z-contrast and coordination, and smooth Tersoff cutoffs are placed in the empirical g(r) shell valleys.',
  mace:
    'An optional bring-your-own-LLM agent reviews individual Si environments, relaxes them out of plane with a Morse surrogate fitted to the MACE-MP-0 reference law (or real MACE through the Python MCP server), and classifies each Si–C bond.',
  potentials:
    'Boltzmann-inverted potentials of mean force are fitted with Morse forms and compared against a Behler–Parrinello neural network, denoising score matching, and the Lindsay–Broido and Erhart–Albe bond-order potentials.',
  md:
    'Each force field is propagated with a BAOAB Langevin integrator; simulated pair and angle distributions, diffusion, velocity autocorrelation, and vibrational density of states are checked against the experiment.',
  dynamics:
    'Si dopants are tracked across frames to resolve beam-driven hops, coordination changes, and residual stage drift through the irradiation sequence.',
  reference:
    'The MACE-MP-0 interaction law from separate reference runs, its literature grounding and its full validation table, with this lab’s fitted curves drawn on the same axes.',
  benchmarks:
    'Every quantity this lab derives is compared with DFT, the MACE-MP-0 law or the measured STEM interval under a stated tolerance, followed by internal checks and the reproducible Python and JSON exports.',
};

export default function App() {
  const [activeTab, setActiveTab] = useState<LabTab>('stem');
  const [rawFrames, setRawFrames] = useState<RawAtom[][] | null>(null);
  const [stemPixels, setStemPixels] = useState<Uint8Array | null>(null);
  const [imageSize, setImageSize] = useState(256);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [config, setConfig] = useState<AnalysisConfig>(DEFAULT_ANALYSIS_CONFIG);

  // Defect-agent state: restored from this browser if a previous session saved any.
  const [initialSaved] = useState(() => loadSavedAgentState());
  const [boundingBoxes, setBoundingBoxes] = useState<DefectBoundingBox[]>(initialSaved.boundingBoxes);
  const [reviewedSites, setReviewedSites] = useState<Record<string, AgentSiteReview>>(initialSaved.reviewedSites);
  const [agentRuns, setAgentRuns] = useState<AgentRunRecord[]>(initialSaved.agentRuns);
  const [selectedSiKeys, setSelectedSiKeys] = useState<string[]>([]);
  // Lifted so the Defect/MACE tab returns to the same frame (e.g. the one an agent run is on).
  const [maceFrameIdx, setMaceFrameIdx] = useState(0);
  const [optionalMaceOverlay, setOptionalMaceOverlay] = useState<boolean>(
    Object.keys(initialSaved.reviewedSites).length > 0
  );
  const [persisted, setPersisted] = useState(true);

  useEffect(() => {
    setPersisted(saveAgentState({ reviewedSites, boundingBoxes, agentRuns }));
  }, [reviewedSites, boundingBoxes, agentRuns]);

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
    if (!analysis) return null;
    return computeReferenceComparison(analysis, reviewedSites);
  }, [analysis, reviewedSites]);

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

  const handleImportFiles = useCallback(
    (files: { name: string; text: string }[]): ImportReport => {
      const knownKeys = new Set(siCatalog?.allSites.map((s) => s.key) ?? []);
      const frameCount = rawFrames?.length ?? 0;
      const results: ImportResult[] = [];
      const errors: string[] = [];
      for (const f of files) {
        try {
          results.push(parseImportFile(f.name, f.text, knownKeys, frameCount));
        } catch (err) {
          errors.push(err instanceof Error ? err.message : `${f.name}: could not be read.`);
        }
      }
      const summary = mergeAgentState({ reviewedSites, boundingBoxes, agentRuns }, results);
      setReviewedSites(summary.state.reviewedSites);
      setBoundingBoxes(summary.state.boundingBoxes);
      setAgentRuns(summary.state.agentRuns);
      if (summary.added.reviews > 0) setOptionalMaceOverlay(true);
      return { files: summariseImport(results), errors, added: summary.added, merged: summary.merged };
    },
    [siCatalog, rawFrames, reviewedSites, boundingBoxes, agentRuns]
  );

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
    <div className="flex min-h-screen flex-col bg-[#FAF9F6] text-[#1A1A1A]">
      <TopBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        onExportJson={handleExportReport}
        fovNm={analysis?.calibration.fovNm}
        frameCount={analysis?.summaryCounts.frames}
      />

      <main className="mx-auto w-full max-w-[1360px] flex-1 px-5 pb-8 sm:px-8">
        {loadError && (
          <div role="alert" className="mx-auto my-20 max-w-xl">
            <div className="border-t-2 border-[#1A1A1A] pt-5">
              <div className="kicker">Ingest Error</div>
              <h1 className="mt-1.5 font-serif text-2xl font-medium text-[#1A1A1A]">Dataset Loading Error</h1>
              <p className="mt-2 font-serif text-[15px] leading-relaxed text-[#525252]">{loadError}</p>
            </div>
          </div>
        )}

        {!loadError && !analysis && (
          <div className="mx-auto my-24 max-w-lg">
            <div className="border-t border-[#1A1A1A] pt-5">
              <div className="kicker">Preparing Analysis</div>
              <h1 className="mt-1 font-serif text-2xl font-medium text-[#1A1A1A]">
                Calibrating the 50-frame HAADF-STEM stack and fitting interatomic potentials
              </h1>
              <p className="mt-2 font-mono text-xs text-[#525252]">
                3DStack13-1 · {REFERENCE_DATA.dataset.authors} ({REFERENCE_DATA.dataset.journal} {REFERENCE_DATA.dataset.year})
              </p>
              <div className="mt-4 h-[2px] w-full overflow-hidden bg-[#E5E5E5]">
                <div className="h-full w-1/3 animate-pulse bg-[#1E3A5F]" />
              </div>
            </div>
          </div>
        )}

        {analysis && siCatalog && benchmarks && (
          <>
            {/* Article front matter */}
            <header className="grid grid-cols-1 gap-x-12 gap-y-6 border-b border-[#E5E5E5] pb-8 pt-10 lg:grid-cols-[minmax(0,1fr)_340px]">
              <div>
                <p className="kicker">Challenge 2.2 · Si-Doped Graphene</p>
                <h1 className="mt-2 max-w-[24ch] font-serif text-[2rem] font-medium leading-[1.12] tracking-[-0.015em] text-[#1A1A1A] sm:text-[2.5rem]">
                  Force-field discovery from atomic-resolution electron microscopy
                </h1>
                <p className="prose-measure mt-4 font-serif text-[17px] leading-[1.6] text-[#3D3D3D]">
                  Interatomic potentials U(r) and forces F(r) for C–C, Si–C and Si–Si bonds are recovered
                  directly from {analysis.summaryCounts.frames} HAADF-STEM frames of Si-doped graphene, then
                  validated by forward molecular dynamics at an effective beam temperature of{' '}
                  <span className="font-mono text-[15px] tabular-nums">
                    k<sub>B</sub>T<sub>eff</sub> = {analysis.kbtEffEv.toFixed(3)} eV
                  </span>{' '}
                  ({Math.round(analysis.tEffK)} K).
                </p>
                <p className="mt-3 font-mono text-[11px] text-[#6E6E6E]">
                  Dataset 3DStack13-1 · {REFERENCE_DATA.dataset.authors}, <em className="font-serif text-[12px]">{REFERENCE_DATA.dataset.journal}</em> ({REFERENCE_DATA.dataset.year}) · reference law {REFERENCE_DATA.modelLabel}
                </p>
              </div>

              <aside aria-label="Key quantities" className="self-end">
                <table className="booktabs">
                  <caption className="mb-1.5 text-left kicker">Key quantities</caption>
                  <tbody>
                    <tr>
                      <td className="py-1 pl-1">Carbon atoms</td>
                      <td className="py-1 pr-1 text-right font-mono tabular-nums">
                        {analysis.summaryCounts.totalC.toLocaleString()}
                        <span className="ml-1 text-[#6E6E6E]">({analysis.summaryCounts.meanCPerFrame.toFixed(0)}/fr)</span>
                      </td>
                    </tr>
                    <tr>
                      <td className="py-1 pl-1">Silicon atoms</td>
                      <td className="py-1 pr-1 text-right font-mono tabular-nums">
                        {analysis.summaryCounts.totalSi.toLocaleString()}
                        <span className="ml-1 text-[#6E6E6E]">({analysis.summaryCounts.meanSiPerFrame.toFixed(1)}/fr)</span>
                      </td>
                    </tr>
                    <tr>
                      <td className="py-1 pl-1">r₀ C–C · Si–Si</td>
                      <td className="py-1 pr-1 text-right font-mono tabular-nums">
                        {analysis.ccPmf.morse.r0.toFixed(3)} · {analysis.sisiPmf.morse.r0.toFixed(3)} Å
                      </td>
                    </tr>
                    <tr>
                      <td className="py-1 pl-1">r₀ Si@C3 · Si@C4</td>
                      <td className="py-1 pr-1 text-right font-mono tabular-nums">
                        {analysis.sic3Pmf.morse.r0.toFixed(3)} · {analysis.sic4Pmf.morse.r0.toFixed(3)} Å
                      </td>
                    </tr>
                    <tr>
                      <td className="py-1 pl-1">Reference r₀ Si‑C₃ (MACE · DFT)</td>
                      <td className="py-1 pr-1 text-right font-mono tabular-nums">
                        {REFERENCE_DATA.mace.SiC.r0.toFixed(3)} · {REFERENCE_DATA.dft.sic3R0.toFixed(3)} Å
                      </td>
                    </tr>
                    <tr>
                      <td className="py-1 pl-1">Within reference tolerance</td>
                      <td className="py-1 pr-1 text-right font-mono tabular-nums">
                        {benchmarks.passCount}/{benchmarks.testedCount}
                      </td>
                    </tr>
                    <tr>
                      <td className="py-1 pl-1">Defect-agent reviews</td>
                      <td className="py-1 pr-1 text-right font-mono tabular-nums">
                        {Object.keys(reviewedSites).length}/{siCatalog.totalSiSites}
                      </td>
                    </tr>
                  </tbody>
                </table>
              </aside>
            </header>

            {/* Section header for the active analysis */}
            {(() => {
              const tab = TABS.find((t) => t.id === activeTab)!;
              return (
                <div className="flex flex-wrap items-baseline gap-x-6 gap-y-2 pb-6 pt-8">
                  <h2 className="font-serif text-[1.625rem] font-medium leading-tight tracking-[-0.01em] text-[#1A1A1A]">
                    <span className="mr-3 font-serif italic text-[#9E9B93]">§{tab.numeral}</span>
                    {tab.label}
                  </h2>
                  <p className="prose-measure basis-full font-serif text-[15px] leading-relaxed text-[#525252]">
                    {SECTION_ABSTRACTS[activeTab]}
                  </p>
                </div>
              );
            })()}

            <div key={activeTab} className="sci-section">
            <ErrorBoundary label={`${TABS.find((t) => t.id === activeTab)?.label ?? activeTab} view`}>
            {activeTab === 'stem' && (
              <SavedStatePanel
                counts={{
                  reviews: Object.keys(reviewedSites).length,
                  boxes: boundingBoxes.length,
                  runs: agentRuns.length,
                }}
                persisted={persisted}
                onImport={handleImportFiles}
                onClear={handleResetAgentWorkflow}
              />
            )}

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
                frameIdx={maceFrameIdx}
                onChangeFrameIdx={setMaceFrameIdx}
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

            {activeTab === 'stem' && <DevelopmentStatusPanel analysis={analysis} comparison={benchmarks} />}

            {activeTab === 'reference' && <ReferenceView analysis={analysis} />}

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
            </ErrorBoundary>
            </div>
          </>
        )}
      </main>

      <footer className="mt-12 border-t border-[#E5E5E5]">
        <div className="mx-auto flex max-w-[1360px] flex-wrap items-baseline justify-between gap-4 px-5 py-6 text-xs text-[#525252] sm:px-8">
          <span className="font-serif text-[13px] italic">
            Graphene Force-Field Lab — Si–C and C–C interatomic potentials from HAADF-STEM
          </span>
          <span className="font-mono text-[11px] text-[#6E6E6E]">
            Client-side analysis · PMF Morse · score matching · BP-NNP · bond-order · Langevin MD · validated against MACE-MP-0 reference runs
          </span>
        </div>
      </footer>
    </div>
  );
}
