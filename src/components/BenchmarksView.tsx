import { useMemo, useState } from 'react';
import { Check, Copy, Download } from 'lucide-react';
import pyAgenticLoop from '../../python/agentic_mace_loop.py?raw';
import pyAtomicMcp from '../../python/atomic_mcp_server.py?raw';
import pyBenchmarks from '../../python/graphene_lab/benchmarks.py?raw';
import pyBondOrder from '../../python/graphene_lab/bond_order.py?raw';
import pyCalibration from '../../python/graphene_lab/calibration.py?raw';
import pyFfDiscovery from '../../python/graphene_ff_discovery.py?raw';
import pyInit from '../../python/graphene_lab/__init__.py?raw';
import pyLangevinMd from '../../python/graphene_lab/langevin_md.py?raw';
import pyLlmProvider from '../../python/graphene_lab/llm_provider.py?raw';
import pyMaceEngine from '../../python/graphene_lab/mace_defect_engine.py?raw';
import pyNeuralPotential from '../../python/graphene_lab/neural_potential.py?raw';
import pyPmfMorse from '../../python/graphene_lab/pmf_morse.py?raw';
import pyPyproject from '../../python/pyproject.toml?raw';
import pyReadme from '../../python/README.md?raw';
import pyRequirements from '../../python/requirements.txt?raw';
import pyScoreMatching from '../../python/graphene_lab/score_matching.py?raw';
import pyServer from '../../python/graphene_lab/server.py?raw';
import pySiDynamics from '../../python/graphene_lab/si_dynamics.py?raw';
import pyTests from '../../python/tests/test_python_repo.py?raw';
import {
  buildBenchmarksCsv,
  buildBoundingBoxesCsv,
  buildComprehensiveBundleJson,
  buildJsonReport,
  buildPythonPipelineScript,
  buildSiObjectsCsv,
  buildTracesJson,
} from '../physics/exportCode';
import type { MultiFrameOddityCatalog } from '../physics/maceDefectEngine';
import type {
  AgentRunRecord,
  AgentSiteReview,
  BenchmarkComparisonResult,
  DefectBoundingBox,
  FullAnalysisResult,
} from '../physics/types';

interface BenchmarksViewProps {
  analysis: FullAnalysisResult;
  siCatalog: MultiFrameOddityCatalog;
  boundingBoxes: DefectBoundingBox[];
  reviewedSites: Record<string, AgentSiteReview>;
  agentRuns: AgentRunRecord[];
  benchmarks: BenchmarkComparisonResult;
  onDownloadTextFile: (filename: string, content: string, mime: string) => void;
}

interface RepoFileEntry {
  id: string;
  label: string;
  downloadName: string;
  mime: string;
  content: string;
}

const STATIC_PYTHON_REPO_FILES: RepoFileEntry[] = [
  { id: 'atomic_mcp_server.py', label: 'python/atomic_mcp_server.py', downloadName: 'atomic_mcp_server.py', mime: 'text/x-python', content: pyAtomicMcp },
  { id: 'agentic_mace_loop.py', label: 'python/agentic_mace_loop.py', downloadName: 'agentic_mace_loop.py', mime: 'text/x-python', content: pyAgenticLoop },
  { id: 'graphene_lab/mace_defect_engine.py', label: 'graphene_lab/mace_defect_engine.py', downloadName: 'mace_defect_engine.py', mime: 'text/x-python', content: pyMaceEngine },
  { id: 'graphene_lab/llm_provider.py', label: 'graphene_lab/llm_provider.py', downloadName: 'llm_provider.py', mime: 'text/x-python', content: pyLlmProvider },
  { id: 'graphene_lab/benchmarks.py', label: 'graphene_lab/benchmarks.py', downloadName: 'benchmarks.py', mime: 'text/x-python', content: pyBenchmarks },
  { id: 'graphene_lab/calibration.py', label: 'graphene_lab/calibration.py', downloadName: 'calibration.py', mime: 'text/x-python', content: pyCalibration },
  { id: 'graphene_lab/pmf_morse.py', label: 'graphene_lab/pmf_morse.py', downloadName: 'pmf_morse.py', mime: 'text/x-python', content: pyPmfMorse },
  { id: 'graphene_lab/bond_order.py', label: 'graphene_lab/bond_order.py', downloadName: 'bond_order.py', mime: 'text/x-python', content: pyBondOrder },
  { id: 'graphene_lab/score_matching.py', label: 'graphene_lab/score_matching.py', downloadName: 'score_matching.py', mime: 'text/x-python', content: pyScoreMatching },
  { id: 'graphene_lab/neural_potential.py', label: 'graphene_lab/neural_potential.py', downloadName: 'neural_potential.py', mime: 'text/x-python', content: pyNeuralPotential },
  { id: 'graphene_lab/langevin_md.py', label: 'graphene_lab/langevin_md.py', downloadName: 'langevin_md.py', mime: 'text/x-python', content: pyLangevinMd },
  { id: 'graphene_lab/si_dynamics.py', label: 'graphene_lab/si_dynamics.py', downloadName: 'si_dynamics.py', mime: 'text/x-python', content: pySiDynamics },
  { id: 'graphene_lab/server.py', label: 'graphene_lab/server.py', downloadName: 'server.py', mime: 'text/x-python', content: pyServer },
  { id: 'graphene_lab/__init__.py', label: 'graphene_lab/__init__.py', downloadName: '__init__.py', mime: 'text/x-python', content: pyInit },
  { id: 'graphene_ff_discovery.py', label: 'python/graphene_ff_discovery.py', downloadName: 'graphene_ff_discovery.py', mime: 'text/x-python', content: pyFfDiscovery },
  { id: 'tests/test_python_repo.py', label: 'python/tests/test_python_repo.py', downloadName: 'test_python_repo.py', mime: 'text/x-python', content: pyTests },
  { id: 'pyproject.toml', label: 'python/pyproject.toml', downloadName: 'pyproject.toml', mime: 'text/plain', content: pyPyproject },
  { id: 'requirements.txt', label: 'python/requirements.txt', downloadName: 'requirements.txt', mime: 'text/plain', content: pyRequirements },
  { id: 'README.md', label: 'python/README.md', downloadName: 'README.md', mime: 'text/markdown', content: pyReadme },
];

export function BenchmarksView({
  analysis,
  siCatalog,
  boundingBoxes,
  reviewedSites,
  agentRuns,
  benchmarks,
  onDownloadTextFile,
}: BenchmarksViewProps) {
  const [selectedFileId, setSelectedFileId] = useState<string>('summary_script.py');
  const [scoreMetricMode, setScoreMetricMode] = useState<'global' | 'oddity'>('global');
  const [copied, setCopied] = useState(false);

  const { validation } = analysis;
  const { frameSplit, checks, literatureRows } = validation;

  const summaryScript = useMemo(() => buildPythonPipelineScript(analysis), [analysis]);
  const jsonContent = useMemo(() => buildJsonReport(analysis), [analysis]);

  const fileEntries = useMemo<RepoFileEntry[]>(
    () => [
      {
        id: 'summary_script.py',
        label: 'summary_pipeline.py (live metrics)',
        downloadName: 'summary_pipeline.py',
        mime: 'text/x-python',
        content: summaryScript,
      },
      {
        id: 'force_field_report.json',
        label: 'force_field_report.json',
        downloadName: 'force_field_report.json',
        mime: 'application/json',
        content: jsonContent,
      },
      ...STATIC_PYTHON_REPO_FILES,
    ],
    [summaryScript, jsonContent]
  );

  const activeFile = useMemo(
    () => fileEntries.find((f) => f.id === selectedFileId) ?? fileEntries[0],
    [fileEntries, selectedFileId]
  );

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(activeFile.content);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard fallback ignored gracefully in restricted iframe contexts
    }
  };

  const passCount = checks.filter((c) => c.status === 'pass').length;
  const maxBinCount = Math.max(
    1,
    ...benchmarks.scoreDistributionBins.map((b) => Math.max(b.isolatedCount, b.supplementedCount))
  );

  return (
    <div className="flex flex-col gap-10">
      {/* Comparative Benchmark Histogram: Isolated Analytical Tools vs. Partial k/N LLM+MACE Supplement */}
      <section className="border-t border-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 py-3">
          <div>
            <div className="flex items-center gap-2">
              <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
                Comparative Benchmark Histogram · Isolated Tools vs. LLM + MACE-MCP Supplement
              </h2>
            </div>
            <p className="mt-0.5 text-[11px] text-slate-600">
              {benchmarks.hasAgentSupplement ? (
                <>
                  Partial MACE-MCP supplement active on{' '}
                  <strong className="font-mono text-sky-700">
                    {benchmarks.reviewedCount} / {benchmarks.totalSiSites}
                  </strong>{' '}
                  total Si sites ({benchmarks.coveragePct.toFixed(1)}% ·{' '}
                  {benchmarks.reviewedOddityCount}/{benchmarks.totalOdditySites} oddities). Unreviewed
                  sites remain strictly on isolated analytical scoring.
                </>
              ) : (
                <>
                  <strong className="text-slate-900">
                    Isolated Baseline Only (0 / {benchmarks.totalSiSites} Si sites reviewed):
                  </strong>{' '}
                  No MACE-MCP supplement has been run yet, so both series represent pure isolated
                  analytical tool scores.
                </>
              )}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="flex border border-slate-300 text-[11px]">
              <button
                type="button"
                onClick={() => setScoreMetricMode('global')}
                className={`px-2.5 py-1 font-medium ${
                  scoreMetricMode === 'global'
                    ? 'bg-blue-600 text-white'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                All {benchmarks.totalSiSites} Si Sites
              </button>
              <button
                type="button"
                onClick={() => setScoreMetricMode('oddity')}
                className={`px-2.5 py-1 font-medium ${
                  scoreMetricMode === 'oddity'
                    ? 'bg-blue-600 text-white'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Oddity Subset ({benchmarks.totalOdditySites})
              </button>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-4 py-4 lg:grid-cols-2">
          {/* Histogram 1: Per-Tool Comparative Score Bars */}
          <figure className="sci-figure m-0">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px]">
              <span className="kicker">
                Analytical Tool Accuracy Comparison (0–100%)
              </span>
              <div className="flex items-center gap-3 text-[10.5px]">
                <span className="inline-flex items-center gap-1 text-slate-700">
                  <span className="inline-block h-2.5 w-2.5 bg-slate-600" />
                  Isolated Tool
                </span>
                <span className="inline-flex items-center gap-1 text-sky-800">
                  <span className="inline-block h-2.5 w-2.5 bg-sky-600" />
                  + LLM MACE-MCP ({benchmarks.reviewedCount}/{benchmarks.totalSiSites})
                </span>
              </div>
            </div>

            <svg
              viewBox="0 0 560 245"
              className="w-full"
              role="img"
              aria-label="Comparative bar histogram of all 5 analytical tools isolated vs LLM MACE-MCP supplemented"
            >
              {[0, 25, 50, 75, 100].map((tick) => {
                const y = 190 - (tick / 100) * 160;
                return (
                  <g key={tick}>
                    <line x1={42} y1={y} x2={546} y2={y} stroke="#E5E5E5" strokeWidth={1} />
                    <text
                      x={36}
                      y={y + 3}
                      textAnchor="end"
                      className="fill-slate-400 font-mono text-[9.5px]"
                    >
                      {tick}%
                    </text>
                  </g>
                );
              })}

              {benchmarks.toolScores.map((tool, idx) => {
                const isoVal =
                  scoreMetricMode === 'global'
                    ? tool.isolatedGlobalScore
                    : tool.isolatedOddityScore;
                const suppVal =
                  scoreMetricMode === 'global'
                    ? tool.supplementedGlobalScore
                    : tool.supplementedOddityScore;

                const groupX = 56 + idx * 98;
                const barW = 28;
                const isoH = (isoVal / 100) * 160;
                const suppH = (suppVal / 100) * 160;
                const isoY = 190 - isoH;
                const suppY = 190 - suppH;
                const shortName =
                  tool.toolId === 'pmf_morse'
                    ? 'PMF Morse'
                    : tool.toolId === 'score_matching'
                      ? 'Score Match'
                      : tool.toolId === 'bp_nnp'
                        ? 'BP-NNP'
                        : tool.toolId === 'bond_order'
                          ? 'LB10 / ABOP'
                          : 'Langevin MD';

                return (
                  <g key={tool.toolId}>
                    <rect x={groupX} y={isoY} width={barW} height={isoH} fill="#525252" />
                    <text
                      x={groupX + barW / 2}
                      y={isoY - 4}
                      textAnchor="middle"
                      className="fill-slate-700 font-mono text-[9px] font-semibold"
                    >
                      {isoVal.toFixed(1)}
                    </text>

                    {benchmarks.hasAgentSupplement ? (
                      <>
                        <rect
                          x={groupX + barW + 5}
                          y={suppY}
                          width={barW}
                          height={suppH}
                          fill="#3B6E8C"
                         
                        />
                        <text
                          x={groupX + barW + 5 + barW / 2}
                          y={suppY - 4}
                          textAnchor="middle"
                          className="fill-sky-700 font-mono text-[9px] font-semibold"
                        >
                          {suppVal.toFixed(1)}
                        </text>
                      </>
                    ) : (
                      <rect
                        x={groupX + barW + 5}
                        y={suppY}
                        width={barW}
                        height={suppH}
                        fill="#D4D0C8"
                        stroke="#9E9B93"
                        strokeDasharray="3 2"
                       
                      />
                    )}

                    <text
                      x={groupX + barW + 2.5}
                      y={212}
                      textAnchor="middle"
                      className="fill-slate-700 text-[10px] font-medium"
                    >
                      {shortName}
                    </text>
                  </g>
                );
              })}

              <text x={294} y={233} textAnchor="middle" className="fill-slate-500 text-[10px]">
                {benchmarks.hasAgentSupplement
                  ? `Weighted by partial review coverage k/N = ${benchmarks.reviewedCount}/${benchmarks.totalSiSites} (${benchmarks.coveragePct.toFixed(1)}%)`
                  : 'Run MACE & MCP Agent on selected oddities or ROI boxes to compare supplemented lift'}
              </text>
            </svg>
            <figcaption className="fig-caption text-[13px]">
              <span className="fig-num" />
              <span className="fig-title">Analytical tool accuracy, 0–100 %.</span> Each tool scored in
              isolation and with the LLM MACE-MCP supplement ({benchmarks.reviewedCount}/{benchmarks.totalSiSites} sites reviewed).
            </figcaption>
          </figure>

          {/* Histogram 2: Per-Site Bond-Confidence Distribution across ALL N Si Sites */}
          <figure className="sci-figure m-0">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[11px]">
              <span className="kicker">
                Per-Site Classification Confidence Histogram ({benchmarks.totalSiSites} Total Si Sites)
              </span>
              <span className="font-mono text-[10.5px] text-slate-500 tabular-nums">
                {benchmarks.reviewedCount} upgraded by MACE z-relaxation
              </span>
            </div>

            <svg
              viewBox="0 0 560 245"
              className="w-full"
              role="img"
              aria-label="Histogram of Si site bond confidence distribution across 50 frames"
            >
              {[0, 0.25, 0.5, 0.75, 1.0].map((frac) => {
                const y = 190 - frac * 155;
                const val = Math.round(frac * maxBinCount);
                return (
                  <g key={frac}>
                    <line x1={46} y1={y} x2={546} y2={y} stroke="#E5E5E5" strokeWidth={1} />
                    <text
                      x={40}
                      y={y + 3}
                      textAnchor="end"
                      className="fill-slate-400 font-mono text-[9.5px]"
                    >
                      {val}
                    </text>
                  </g>
                );
              })}

              {benchmarks.scoreDistributionBins.map((bin, idx) => {
                const groupX = 62 + idx * 96;
                const barW = 28;
                const isoH = (bin.isolatedCount / maxBinCount) * 155;
                const suppH = (bin.supplementedCount / maxBinCount) * 155;
                const isoY = 190 - isoH;
                const suppY = 190 - suppH;

                return (
                  <g key={bin.label}>
                    <rect x={groupX} y={isoY} width={barW} height={isoH} fill="#525252" />
                    <text
                      x={groupX + barW / 2}
                      y={isoY - 4}
                      textAnchor="middle"
                      className="fill-slate-700 font-mono text-[9px] font-semibold"
                    >
                      {bin.isolatedCount}
                    </text>

                    <rect
                      x={groupX + barW + 5}
                      y={suppY}
                      width={barW}
                      height={suppH}
                      fill={benchmarks.hasAgentSupplement ? '#2C4C3B' : '#D4D0C8'}
                     
                    />
                    <text
                      x={groupX + barW + 5 + barW / 2}
                      y={suppY - 4}
                      textAnchor="middle"
                      className={`font-mono text-[9px] font-semibold ${
                        benchmarks.hasAgentSupplement ? 'fill-emerald-700' : 'fill-slate-500'
                      }`}
                    >
                      {bin.supplementedCount}
                    </text>

                    <text
                      x={groupX + barW + 2.5}
                      y={212}
                      textAnchor="middle"
                      className="fill-slate-700 font-mono text-[10px]"
                    >
                      {bin.label}
                    </text>
                  </g>
                );
              })}

              <text x={296} y={233} textAnchor="middle" className="fill-slate-500 text-[10px]">
                Bond Confidence Bin across All 50 Frames (Dark: Isolated · Green: With {benchmarks.reviewedCount} Reviewed Sites)
              </text>
            </svg>
            <figcaption className="fig-caption text-[13px]">
              <span className="fig-num" />
              <span className="fig-title">Per-site classification confidence across all {benchmarks.totalSiSites} Si sites.</span>{' '}
              {benchmarks.reviewedCount} sites upgraded by MACE z-relaxation.
            </figcaption>
          </figure>
        </div>

        {/* Detailed Per-Tool Score Comparison Table */}
        <div className="overflow-x-auto border-t border-slate-200">
          <table className="booktabs">
            <thead>
              <tr className="border-b border-slate-200 text-[10.5px] uppercase tracking-wider text-slate-500">
                <th className="px-4 py-2 font-medium">Analytical Tool</th>
                <th className="px-3 py-2 font-medium">Method Family</th>
                <th className="px-3 py-2 text-right font-medium">Isolated (All Si)</th>
                <th className="px-3 py-2 text-right font-medium">
                  + MACE-MCP ({benchmarks.reviewedCount}/{benchmarks.totalSiSites})
                </th>
                <th className="px-3 py-2 text-right font-medium">Isolated Oddities</th>
                <th className="px-3 py-2 text-right font-medium">+ MACE Oddities</th>
                <th className="px-3 py-2 text-right font-medium">Net Δ</th>
              </tr>
            </thead>
            <tbody className="">
              {benchmarks.toolScores.map((tool) => (
                <tr key={tool.toolId} className="hover:bg-slate-50">
                  <td className="px-4 py-2.5 font-semibold text-slate-900">
                    <div>{tool.toolName}</div>
                    <div className="mt-0.5 text-[10.5px] font-normal text-slate-500">
                      {tool.details}
                    </div>
                  </td>
                  <td className="px-3 py-2.5 text-slate-600">{tool.methodFamily}</td>
                  <td className="px-3 py-2.5 text-right font-mono text-slate-900 tabular-nums">
                    {tool.isolatedGlobalScore.toFixed(1)}%
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono font-semibold text-sky-700 tabular-nums">
                    {tool.supplementedGlobalScore.toFixed(1)}%
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono text-slate-700 tabular-nums">
                    {tool.isolatedOddityScore.toFixed(1)}%
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono font-semibold text-emerald-700 tabular-nums">
                    {tool.supplementedOddityScore.toFixed(1)}%
                  </td>
                  <td className="px-3 py-2.5 text-right font-mono font-semibold tabular-nums">
                    {tool.deltaGlobalPct > 0 ? (
                      <span className="text-emerald-700">+{tool.deltaGlobalPct.toFixed(1)}%</span>
                    ) : (
                      <span className="text-slate-400">0.0%</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* 5-Check Validation Matrix */}
      <section className="border-t border-slate-900">
        <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-slate-200 py-3">
          <div>
            <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
              Independent Validation &amp; Multi-Model Sanity Checks
            </h2>
            <p className="mt-0.5 text-[11px] text-slate-500">
              Quantitative verification across Langevin MD, BP-NNP force-matching, Score Matching,
              Lindsay–Broido (2010) / Erhart–Albe (2005) / DFT-PBE, and held-out future STEM frames
            </p>
          </div>
          <span className="font-mono text-xs font-semibold text-slate-800 tabular-nums">
            {passCount} / {checks.length} Checks Passing
          </span>
        </div>

        <div className="grid grid-cols-1 divide-y divide-slate-200 md:grid-cols-2 md:divide-x md:divide-y-0">
          {checks.map((check, idx) => {
            const statusTone =
              check.status === 'pass'
                ? 'text-emerald-700'
                : check.status === 'caution'
                  ? 'text-amber-700'
                  : 'text-rose-700';
            const statusLabel =
              check.status === 'pass'
                ? '● Pass'
                : check.status === 'caution'
                  ? '▲ Caution'
                  : '✖ Fail';

            return (
              <div
                key={check.id}
                className={`p-4 ${idx >= 2 ? 'md:border-t md:border-slate-200' : ''} ${
                  idx === checks.length - 1 && checks.length % 2 === 1 ? 'md:col-span-2' : ''
                }`}
              >
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <div className="text-[10px] font-medium uppercase tracking-wider text-slate-400">
                      {check.category}
                    </div>
                    <h3 className="mt-0.5 text-sm font-semibold text-slate-900">{check.title}</h3>
                  </div>
                  <span className={`shrink-0 font-mono text-xs font-semibold ${statusTone}`}>
                    {statusLabel}
                  </span>
                </div>

                <div className="mt-3 grid grid-cols-1 gap-1.5 border-l px-3 py-2 font-mono text-[11px] sm:grid-cols-2 tabular-nums border-slate-300">
                  <div>
                    <span className="block font-sans text-[10px] uppercase text-slate-400">
                      Observed ({check.metricLabel})
                    </span>
                    <span className="font-semibold text-slate-900">{check.observed}</span>
                  </div>
                  <div>
                    <span className="block font-sans text-[10px] uppercase text-slate-400">
                      Physical Benchmark
                    </span>
                    <span className="text-slate-600">{check.reference}</span>
                  </div>
                </div>

                <p className="mt-2.5 text-xs leading-relaxed text-slate-600">{check.detail}</p>
              </div>
            );
          })}
        </div>
      </section>

      {/* Split Generalization + Published Potential Benchmarks */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-[360px_minmax(0,1fr)]">
        <section className="border-t border-slate-900">
          <div className="border-b border-slate-200 py-2.5">
            <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
              Temporal Frame-Split Generalization
            </h2>
            <p className="mt-0.5 text-[11px] text-slate-500">
              Fit on early frames ({frameSplit.trainFrames}) vs. held-out frames ({frameSplit.testFrames})
            </p>
          </div>

          <div className="py-4">
            <table className="booktabs">
              <thead>
                <tr className="border-b border-slate-200 text-[10.5px] uppercase tracking-wider text-slate-500">
                  <th className="py-1.5 text-left font-medium">Quantity</th>
                  <th className="py-1.5 text-right font-medium">Train ({frameSplit.trainFrames})</th>
                  <th className="py-1.5 text-right font-medium">Test ({frameSplit.testFrames})</th>
                </tr>
              </thead>
              <tbody className=" font-mono tabular-nums">
                <tr>
                  <td className="py-2 font-sans text-slate-700">C–C r₀ (Å)</td>
                  <td className="py-2 text-right text-slate-900">
                    {frameSplit.trainCcR0.toFixed(3)}
                  </td>
                  <td className="py-2 text-right text-slate-900">
                    {frameSplit.testCcR0.toFixed(3)}
                  </td>
                </tr>
                <tr>
                  <td className="py-2 font-sans text-slate-700">Si–C r₀ (Å)</td>
                  <td className="py-2 text-right font-semibold text-amber-700">
                    {frameSplit.trainSicR0.toFixed(3)}
                  </td>
                  <td className="py-2 text-right font-semibold text-amber-700">
                    {frameSplit.testSicR0.toFixed(3)}
                  </td>
                </tr>
                <tr>
                  <td className="py-2 font-sans text-slate-700">Si–C k (eV/Å²)</td>
                  <td className="py-2 text-right text-slate-900">
                    {frameSplit.trainSicK.toFixed(1)}
                  </td>
                  <td className="py-2 text-right text-slate-900">
                    {frameSplit.testSicK.toFixed(1)}
                  </td>
                </tr>
              </tbody>
            </table>

            <div className="mt-3 grid grid-cols-2 gap-2 border-t border-slate-200 pt-3 font-mono tabular-nums">
              <div className="border-l pl-2.5 py-0.5 border-slate-300">
                <div className="font-sans text-[10px] uppercase text-slate-500">Drift |Δr₀|</div>
                <div className="mt-0.5 text-sm font-semibold text-emerald-700">
                  {frameSplit.deltaR0A.toFixed(3)} Å
                </div>
              </div>
              <div className="border-l pl-2.5 py-0.5 border-slate-300">
                <div className="font-sans text-[10px] uppercase text-slate-500">Held-Out g(r) R²</div>
                <div className="mt-0.5 text-sm font-semibold text-blue-700">
                  {frameSplit.grCorrelationR2.toFixed(3)}
                </div>
              </div>
            </div>

            <div className="mt-3 border-l pl-3 py-0.5 text-[11px] leading-relaxed text-slate-600 border-slate-300">
              <strong className="text-slate-800">Static Pages &amp; Python Package:</strong> Built{' '}
              <code className="font-mono text-[10.5px]">index.html</code> works directly on GitHub
              Pages, while the entire codebase is mirrored in pure Python under{' '}
              <code className="font-mono text-[10.5px]">python/graphene_lab/</code>.
            </div>
          </div>
        </section>

        <section className="border-t border-slate-900">
          <div className="border-b border-slate-200 py-2.5">
            <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
              DFT-PBE, Bond-Order &amp; Neural Potential Benchmarks
            </h2>
          </div>

          <div className="overflow-x-auto">
            <table className="booktabs">
              <thead>
                <tr className="border-b border-slate-200 text-[10.5px] uppercase tracking-wider text-slate-500">
                  <th className="px-4 py-2 font-medium">Reference / Model</th>
                  <th className="px-3 py-2 font-medium">Method</th>
                  <th className="whitespace-nowrap px-3 py-2 font-medium">r₀(C–C)</th>
                  <th className="whitespace-nowrap px-3 py-2 font-medium">r₀(Si@C3)</th>
                  <th className="whitespace-nowrap px-3 py-2 font-medium">r₀(Si@C4)</th>
                  <th className="whitespace-nowrap px-3 py-2 font-medium">k_SiC / k_CC</th>
                </tr>
              </thead>
              <tbody className="">
                {literatureRows.map((row, idx) => (
                  <tr
                    key={row.source}
                    className={idx < 3 ? 'bg-blue-50/40 font-medium' : 'hover:bg-slate-50'}
                  >
                    <td className="px-4 py-2.5 text-slate-900">
                      <div>{row.source}</div>
                      <div className="mt-0.5 text-[10.5px] font-normal text-slate-500">
                        {row.notes}
                      </div>
                    </td>
                    <td className="px-3 py-2.5 text-slate-600">{row.method}</td>
                    <td className="whitespace-nowrap px-3 py-2.5 font-mono text-slate-900 tabular-nums">
                      {row.ccR0}
                    </td>
                    <td className="whitespace-nowrap px-3 py-2.5 font-mono text-amber-800 tabular-nums">
                      {row.sic3R0}
                    </td>
                    <td className="whitespace-nowrap px-3 py-2.5 font-mono text-teal-800 tabular-nums">
                      {row.sic4R0}
                    </td>
                    <td className="whitespace-nowrap px-3 py-2.5 font-mono text-slate-800 tabular-nums">
                      {row.stiffnessRatio}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {/* Comprehensive Exports & Full Python Repository Code Browser */}
      <section className="border-t border-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 py-2.5">
          <div>
            <div className="flex items-center gap-2">
              <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
                Full Converted Python Repository &amp; Quantitative Exports
              </h2>
            </div>
            <p className="mt-0.5 text-[11px] text-slate-500">
              Download the complete bundle, Si object catalog CSV, ROI boxes CSV, live traces, or inspect every Python module.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
            <button
              type="button"
              onClick={() =>
                onDownloadTextFile(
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
                )
              }
              className="inline-flex items-center gap-1 border border-slate-900 bg-slate-900 px-2.5 py-1 font-medium text-white hover:bg-slate-800"
            >
              <Download className="h-3 w-3" />
              Full Bundle .json
            </button>
            <button
              type="button"
              onClick={() =>
                onDownloadTextFile(
                  'agent_mcp_traces.json',
                  buildTracesJson(agentRuns, boundingBoxes, reviewedSites),
                  'application/json'
                )
              }
              className="inline-flex items-center gap-1 border border-slate-300 bg-transparent px-2.5 py-1 font-medium text-slate-800 hover:border-slate-900"
            >
              <Download className="h-3 w-3" />
              Traces ({agentRuns.length}) .json
            </button>
            <button
              type="button"
              onClick={() =>
                onDownloadTextFile(
                  'si_unique_objects_50frames.csv',
                  buildSiObjectsCsv(siCatalog.allSites, reviewedSites),
                  'text/csv'
                )
              }
              className="inline-flex items-center gap-1 border border-slate-300 bg-transparent px-2.5 py-1 font-medium text-slate-800 hover:border-slate-900"
            >
              <Download className="h-3 w-3" />
              All {siCatalog.totalSiSites} Si Sites .csv
            </button>
            <button
              type="button"
              onClick={() =>
                onDownloadTextFile(
                  'roi_bounding_boxes.csv',
                  buildBoundingBoxesCsv(boundingBoxes),
                  'text/csv'
                )
              }
              className="inline-flex items-center gap-1 border border-slate-300 bg-transparent px-2.5 py-1 font-medium text-slate-800 hover:border-slate-900"
            >
              <Download className="h-3 w-3" />
              ROI Boxes ({boundingBoxes.length}) .csv
            </button>
            <button
              type="button"
              onClick={() =>
                onDownloadTextFile(
                  'comparative_benchmarks.csv',
                  buildBenchmarksCsv(benchmarks),
                  'text/csv'
                )
              }
              className="inline-flex items-center gap-1 border border-slate-300 bg-transparent px-2.5 py-1 font-medium text-slate-800 hover:border-slate-900"
            >
              <Download className="h-3 w-3" />
              Benchmarks .csv
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 py-2">
          <div className="flex flex-wrap items-center gap-2">
            <label htmlFor="python-repo-file-select" className="text-[11px] font-medium text-slate-700">
              Repository File ({fileEntries.length} modules):
            </label>
            <select
              id="python-repo-file-select"
              value={activeFile.id}
              onChange={(e) => setSelectedFileId(e.target.value)}
              className="border border-slate-300 bg-white px-2.5 py-1 font-mono text-[11.5px] text-slate-900"
            >
              {fileEntries.map((file) => (
                <option key={file.id} value={file.id}>
                  {file.label}
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 border border-slate-300 bg-transparent px-2.5 py-1 text-xs font-medium text-slate-700 hover:border-slate-900"
            >
              {copied ? (
                <>
                  <Check className="h-3.5 w-3.5 text-emerald-600" />
                  <span>Copied</span>
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" />
                  <span>Copy File</span>
                </>
              )}
            </button>
            <button
              type="button"
              onClick={() => onDownloadTextFile(activeFile.downloadName, activeFile.content, activeFile.mime)}
              className="inline-flex items-center gap-1.5 border border-slate-900 bg-slate-900 px-2.5 py-1 text-xs font-medium text-white hover:bg-slate-800"
            >
              <Download className="h-3.5 w-3.5" />
              <span>Download {activeFile.downloadName}</span>
            </button>
          </div>
        </div>

        <pre className="max-h-[400px] overflow-auto bg-[#F3F1EC] p-4 font-mono text-[11.5px] leading-relaxed text-slate-800 border-l border-slate-300">
          <code>{activeFile.content}</code>
        </pre>
      </section>
    </div>
  );
}
