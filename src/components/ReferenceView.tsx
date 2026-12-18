import { useMemo } from 'react';
import { REFERENCE_DATA as REF, morseEnergy } from '../physics/referenceData';
import type { FullAnalysisResult } from '../physics/types';
import { ScientificLineChart, type LineSeries, type ScatterSeries } from './ScientificChart';

interface ReferenceViewProps {
  analysis: FullAnalysisResult;
}

const MACE_COLOR = '#1E3A5F';
const TERSOFF_COLOR = '#9E9B93';
const PMF_COLOR = '#B4690E';
const DSM_COLOR = '#3F7466';
const NNP_COLOR = '#5E3A78';

function sampleMorse(law: { r0: number; a: number; De: number }, r0: number, r1: number, n = 120) {
  const pts: { x: number; y: number }[] = [];
  for (let i = 0; i <= n; i++) {
    const r = r0 + ((r1 - r0) * i) / n;
    pts.push({ x: r, y: morseEnergy(law, r) });
  }
  return pts;
}

/** Shift a sampled curve so its minimum sits at zero, and keep only the window. */
function relativeCurve(points: { r: number; u: number }[], r0: number, r1: number) {
  const inWindow = points.filter((p) => p.r >= r0 && p.r <= r1 && Number.isFinite(p.u));
  if (inWindow.length === 0) return [];
  const uMin = Math.min(...inWindow.map((p) => p.u));
  return inWindow.map((p) => ({ x: p.r, y: p.u - uMin }));
}

function clampY(points: { x: number; y: number }[], yMax: number) {
  return points.filter((p) => p.y <= yMax * 1.05);
}

/**
 * Display-only relabelling of internal workstream names in the reference data, so each row
 * says what the method is. The copied JSON in src/data/reference/ is left unchanged.
 */
function describe(text: string): string {
  return text
    .replace(/\bRole B VFF\b/g, 'Valence force field')
    .replace(/\bRole B\b/g, 'Valence force-field retuning');
}

const CLS_STYLE: Record<string, string> = {
  ok: 'text-emerald-700',
  mid: 'text-amber-700',
  no: 'text-rose-700',
};

export function ReferenceView({ analysis }: ReferenceViewProps) {
  const sicChart = useMemo(() => {
    const window: [number, number] = [1.5, 2.15];
    const yMax = 1.2;
    const lines: LineSeries[] = [
      { id: 'mace', label: 'MACE-MP-0 Morse', color: MACE_COLOR, strokeWidth: 2, points: clampY(sampleMorse(REF.mace.SiC, ...window), yMax) },
      { id: 'tersoff', label: 'Tersoff Morse', color: TERSOFF_COLOR, dashed: true, points: clampY(sampleMorse(REF.tersoff.SiC, ...window), yMax) },
      { id: 'pmf', label: 'This lab · PMF Si@C3', color: PMF_COLOR, points: clampY(sampleMorse(analysis.sic3Pmf.morse, ...window), yMax) },
      {
        id: 'dsm',
        label: 'This lab · score match',
        color: DSM_COLOR,
        points: clampY(relativeCurve(analysis.scoreMatching.sic.points.map((p) => ({ r: p.r, u: p.uDsm })), ...window), yMax),
      },
      {
        id: 'nnp',
        label: 'This lab · BP-NNP',
        color: NNP_COLOR,
        points: clampY(relativeCurve(analysis.neuralPotential.sicCurve.points.map((p) => ({ r: p.r, u: p.uNnp })), ...window), yMax),
      },
    ];
    const scatters: ScatterSeries[] = [
      {
        id: 'mace-scan',
        label: 'MACE constrained scan',
        color: MACE_COLOR,
        points: REF.scans.filter((s) => s.method === 'mace' && s.bond === 'SiC').map((s) => ({ x: s.r, y: s.E })),
      },
    ];
    return { window, yMax, lines, scatters };
  }, [analysis]);

  const ccChart = useMemo(() => {
    const window: [number, number] = [1.2, 1.75];
    const yMax = 1.2;
    const lines: LineSeries[] = [
      { id: 'mace', label: 'MACE-MP-0 Morse', color: MACE_COLOR, strokeWidth: 2, points: clampY(sampleMorse(REF.mace.CC, ...window), yMax) },
      { id: 'tersoff', label: 'Tersoff Morse', color: TERSOFF_COLOR, dashed: true, points: clampY(sampleMorse(REF.tersoff.CC, ...window), yMax) },
      { id: 'pmf', label: 'This lab · PMF C–C', color: PMF_COLOR, points: clampY(sampleMorse(analysis.ccPmf.morse, ...window), yMax) },
      {
        id: 'dsm',
        label: 'This lab · score match',
        color: DSM_COLOR,
        points: clampY(relativeCurve(analysis.scoreMatching.cc.points.map((p) => ({ r: p.r, u: p.uDsm })), ...window), yMax),
      },
    ];
    const scatters: ScatterSeries[] = [
      {
        id: 'mace-scan',
        label: 'MACE constrained scan',
        color: MACE_COLOR,
        points: REF.scans.filter((s) => s.method === 'mace' && s.bond === 'CC').map((s) => ({ x: s.r, y: s.E })),
      },
    ];
    return { window, yMax, lines, scatters };
  }, [analysis]);

  const okCount = REF.validation.filter((v) => v.cls === 'ok').length;

  return (
    <div className="flex flex-col gap-10">
      {/* Interaction law */}
      <section className="border-t border-slate-900">
        <div className="border-b border-slate-200 py-3">
          <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
            Interaction law from MACE-MP-0
          </h2>
          <p className="mt-0.5 max-w-[80ch] text-[12px] leading-relaxed text-slate-600">
            {REF.modelLabel}. One 3D bond is constrained at a time while the rest of the cell relaxes, and a Morse
            curve is fitted over −0.15 to +0.30 Å about the minimum. Form: <span className="font-mono">{REF.form}</span>.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-8 py-4 xl:grid-cols-[minmax(0,1fr)_420px]">
          <div className="overflow-x-auto">
            <table className="booktabs">
              <thead>
                <tr className="border-b border-slate-200 text-[10.5px] uppercase tracking-wider text-slate-500">
                  <th className="px-4 py-2 text-left font-medium">Bond · model</th>
                  <th className="px-3 py-2 text-right font-medium">r₀ (Å)</th>
                  <th className="px-3 py-2 text-right font-medium">a (Å⁻¹)</th>
                  <th className="px-3 py-2 text-right font-medium">k Morse (eV/Å²)</th>
                  <th className="px-3 py-2 text-right font-medium">k Hessian</th>
                  <th className="px-3 py-2 text-right font-medium">This lab r₀ · k (PMF)</th>
                </tr>
              </thead>
              <tbody className="font-mono tabular-nums">
                <tr>
                  <td className="px-4 py-2 font-sans font-medium text-slate-900">Si–C (Si‑C₃) · MACE</td>
                  <td className="px-3 py-2 text-right">{REF.mace.SiC.r0.toFixed(3)}</td>
                  <td className="px-3 py-2 text-right">{REF.mace.SiC.a.toFixed(3)}</td>
                  <td className="px-3 py-2 text-right">{REF.mace.SiC.k.toFixed(2)}</td>
                  <td className="px-3 py-2 text-right">{REF.hessian.SiC_3D.toFixed(2)}</td>
                  <td className="px-3 py-2 text-right text-amber-700">
                    {analysis.sic3Pmf.morse.r0.toFixed(3)} · {analysis.sic3Pmf.morse.k.toFixed(1)}
                  </td>
                </tr>
                <tr>
                  <td className="px-4 py-2 font-sans text-slate-600">Si–C (Si‑C₃) · Tersoff</td>
                  <td className="px-3 py-2 text-right text-slate-600">{REF.tersoff.SiC.r0.toFixed(3)}</td>
                  <td className="px-3 py-2 text-right text-slate-600">{REF.tersoff.SiC.a.toFixed(3)}</td>
                  <td className="px-3 py-2 text-right text-slate-600">{REF.tersoff.SiC.k.toFixed(2)}</td>
                  <td className="px-3 py-2 text-right text-slate-400">—</td>
                  <td className="px-3 py-2 text-right text-slate-400" />
                </tr>
                <tr>
                  <td className="px-4 py-2 font-sans font-medium text-slate-900">C–C (pristine) · MACE</td>
                  <td className="px-3 py-2 text-right">{REF.mace.CC.r0.toFixed(3)}</td>
                  <td className="px-3 py-2 text-right">{REF.mace.CC.a.toFixed(3)}</td>
                  <td className="px-3 py-2 text-right">{REF.mace.CC.k.toFixed(2)}</td>
                  <td className="px-3 py-2 text-right">{REF.hessian.CC_3D.toFixed(2)}</td>
                  <td className="px-3 py-2 text-right text-amber-700">
                    {analysis.ccPmf.morse.r0.toFixed(3)} · {analysis.ccPmf.morse.k.toFixed(1)}
                  </td>
                </tr>
                <tr>
                  <td className="px-4 py-2 font-sans text-slate-600">C–C (pristine) · Tersoff</td>
                  <td className="px-3 py-2 text-right text-slate-600">{REF.tersoff.CC.r0.toFixed(3)}</td>
                  <td className="px-3 py-2 text-right text-slate-600">{REF.tersoff.CC.a.toFixed(3)}</td>
                  <td className="px-3 py-2 text-right text-slate-600">{REF.tersoff.CC.k.toFixed(2)}</td>
                  <td className="px-3 py-2 text-right text-slate-400">—</td>
                  <td className="px-3 py-2 text-right text-slate-400" />
                </tr>
              </tbody>
            </table>
            <p className="mt-3 max-w-[80ch] text-[11.5px] leading-relaxed text-slate-600">
              Projected Si–C stiffness drops to {REF.hessian.SiC_projected.toFixed(2)} eV/Å² because the bond can tilt
              instead of stretching. DFT-PBE places Si‑C₃ at {REF.dft.sic3R0.toFixed(3)} Å ({REF.dft.sic3R0Source}).
            </p>
          </div>

          <aside className="border-l border-slate-300 pl-4 text-[12px] leading-relaxed text-slate-700">
            <div className="kicker mb-1.5">Caveats carried with the law</div>
            <ul className="list-disc space-y-1.5 pl-4">
              {REF.caveats.map((c) => (
                <li key={c}>{c}</li>
              ))}
            </ul>
            <div className="kicker mb-1 mt-4">Measurement noise (centre-localisation analysis)</div>
            <p className="font-mono text-[11.5px] tabular-nums">
              σ_C {REF.noise.sigma_C.toFixed(3)} Å · σ_C near Si {REF.noise.sigma_C_near_Si.toFixed(3)} Å · σ_Si{' '}
              {REF.noise.sigma_Si.toFixed(3)} Å per axis
            </p>
          </aside>
        </div>

        <div className="grid grid-cols-1 gap-6 pb-2 lg:grid-cols-2">
          <ScientificLineChart
            title="Si–C energy, minimum shifted to zero"
            xLabel="r (Å)"
            yLabel="U − U_min (eV)"
            xDomain={sicChart.window}
            yDomain={[0, sicChart.yMax]}
            lines={sicChart.lines}
            scatters={sicChart.scatters}
            vMarkers={[{ x: REF.dft.sic3R0, label: 'DFT', color: '#2C4C3B' }]}
            caption="Curves from this lab's fits against the MACE-MP-0 law and its scan points. Minima are aligned at zero so the comparison shows position and curvature."
          />
          <ScientificLineChart
            title="C–C energy, minimum shifted to zero"
            xLabel="r (Å)"
            yLabel="U − U_min (eV)"
            xDomain={ccChart.window}
            yDomain={[0, ccChart.yMax]}
            lines={ccChart.lines}
            scatters={ccChart.scatters}
            caption="The C–C position is set by the pixel calibration in both projects; curvature is the meaningful difference."
          />
        </div>
      </section>

      {/* Reference-run validation table */}
      <section className="border-t border-slate-900">
        <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-slate-200 py-3">
          <div>
            <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
              Reference-run validation table
            </h2>
            <p className="mt-0.5 max-w-[80ch] text-[12px] text-slate-600">
              Each row is a prediction or an independent measurement, with its failures kept in. Rows citing
              python/mace_reference/results.json were recomputed from scratch with MACE-MP-0 (reproduce with
              python -m graphene_lab.mace_reference run); the other rows come from the original reference runs, whose
              source CSVs are named per row.
            </p>
          </div>
          <span className="font-mono text-xs font-semibold text-slate-800 tabular-nums">
            {okCount} / {REF.validation.length} ✓
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="booktabs">
            <thead>
              <tr className="border-b border-slate-200 text-[10.5px] uppercase tracking-wider text-slate-500">
                <th className="px-4 py-2 text-left font-medium">Result</th>
                <th className="px-3 py-2 text-left font-medium">Method</th>
                <th className="px-3 py-2 text-left font-medium">Reference / test</th>
                <th className="px-3 py-2 text-left font-medium">Value</th>
                <th className="px-3 py-2 text-right font-medium">Verdict</th>
              </tr>
            </thead>
            <tbody>
              {REF.validation.map((v) => (
                <tr key={v.result} className="align-top">
                  <td className="px-4 py-2 font-medium text-slate-900">
                    {describe(v.result)}
                    <div className="mt-0.5 font-mono text-[10px] font-normal text-slate-400">{v.source}</div>
                  </td>
                  <td className="px-3 py-2 text-[11.5px] text-slate-600">{describe(v.method)}</td>
                  <td className="px-3 py-2 text-[11.5px] text-slate-700">{describe(v.reference)}</td>
                  <td className="px-3 py-2 font-mono text-[11.5px] tabular-nums text-slate-900">{describe(v.value)}</td>
                  <td className={`whitespace-nowrap px-3 py-2 text-right font-mono text-[11.5px] font-semibold ${CLS_STYLE[v.cls] ?? 'text-slate-600'}`}>
                    {v.verdict}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-3 font-mono text-[11px] text-slate-500">
          Dataset: {REF.dataset.authors}, “{REF.dataset.title}”, {REF.dataset.journal} ({REF.dataset.year}),
          doi:{REF.dataset.doi}
        </p>
      </section>
    </div>
  );
}
