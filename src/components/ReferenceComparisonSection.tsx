import { Fragment } from 'react';
import { TOLERANCES } from '../physics/benchmarks';
import { REFERENCE_DATA as REF } from '../physics/referenceData';
import type { ComparisonGroup, ComparisonVerdict, ReferenceComparisonResult, ReferenceComparisonRow } from '../physics/types';

const GROUP_TITLES: Record<ComparisonGroup, string> = {
  data: 'Same STEM data, same quantity',
  inputs: 'Assumed inputs',
  bond_length: '3D Si–C bond length',
  stiffness_ratio: 'Relative stiffness',
  absolute_stiffness: 'Absolute stiffness (reported, not judged)',
  in_sample: 'In-sample consistency (not a test)',
  surrogate: 'Defect-agent relaxations',
};

const SHORT_LABEL: Record<string, string> = {
  r0_pmf: 'PMF + Morse (Si@C3)',
  r0_dsm: 'Score matching (all Si)',
  r0_nnp: 'BP-NNP',
  r0_bond_order: 'ABOP (published, unfitted)',
  ratio_pmf: 'PMF + Morse',
  ratio_dsm: 'Score matching',
  ratio_nnp: 'BP-NNP',
  ratio_bond_order: 'ABOP / Lindsay–Broido',
};

const GROUP_ORDER: ComparisonGroup[] = [
  'data',
  'inputs',
  'bond_length',
  'stiffness_ratio',
  'absolute_stiffness',
  'in_sample',
  'surrogate',
];

export function verdictLabel(v: ComparisonVerdict): { text: string; className: string } {
  switch (v) {
    case 'pass':
      return { text: '✓ within', className: 'text-emerald-700' };
    case 'fail':
      return { text: '✗ outside', className: 'text-rose-700' };
    case 'not_a_test':
      return { text: 'not a test', className: 'text-slate-500' };
    default:
      return { text: 'no data', className: 'text-slate-400' };
  }
}

function fmt(v: number | null, unit: string): string {
  if (v === null || !Number.isFinite(v)) return '—';
  const digits = unit === 'Å/px' ? 4 : unit === 'eV/Å²' ? 1 : unit === 'Å' ? 3 : 2;
  return v.toFixed(digits);
}

function fmtDelta(v: number | null, unit: string): string {
  if (v === null || !Number.isFinite(v)) return '—';
  const s = fmt(Math.abs(v), unit);
  return `${v >= 0 ? '+' : '−'}${s}`;
}

interface IntervalPanelProps {
  title: string;
  rows: ReferenceComparisonRow[];
  domain: [number, number];
  ticks: number[];
  reference: number;
  tolerance: number;
  referenceLabel: string;
  mace: number;
  maceLabel: string;
  unit: string;
}

/** Dot-and-band panel: one dot per method, shaded tolerance band around the reference. */
function IntervalPanel({
  title,
  rows,
  domain,
  ticks,
  reference,
  tolerance,
  referenceLabel,
  mace,
  maceLabel,
  unit,
}: IntervalPanelProps) {
  const W = 560;
  const left = 168;
  const right = 24;
  const rowH = 30;
  const top = 34;
  const H = top + rows.length * rowH + 34;
  const x = (v: number) =>
    left + ((Math.min(domain[1], Math.max(domain[0], v)) - domain[0]) / (domain[1] - domain[0])) * (W - left - right);

  return (
    <figure className="sci-figure m-0">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={title}>
        <rect
          x={x(reference - tolerance)}
          y={top - 8}
          width={x(reference + tolerance) - x(reference - tolerance)}
          height={rows.length * rowH + 8}
          fill="#EDF2EE"
        />
        <line x1={x(reference)} x2={x(reference)} y1={top - 10} y2={top + rows.length * rowH} stroke="#2C4C3B" strokeWidth={1.2} />
        <line
          x1={x(mace)}
          x2={x(mace)}
          y1={top - 10}
          y2={top + rows.length * rowH}
          stroke="#1E3A5F"
          strokeWidth={1.2}
          strokeDasharray="4 3"
        />
        <text x={x(reference)} y={top - 14} textAnchor="middle" className="fill-emerald-700 font-mono text-[9.5px]">
          {referenceLabel}
        </text>
        <text
          x={x(mace)}
          y={top - 24}
          textAnchor="middle"
          className="fill-blue-600 font-mono text-[9.5px]"
        >
          {maceLabel}
        </text>

        {rows.map((r, i) => {
          const cy = top + i * rowH + rowH / 2;
          const v = r.value ?? NaN;
          const outOfRange = Number.isFinite(v) && (v < domain[0] || v > domain[1]);
          const color = r.verdict === 'pass' ? '#2C4C3B' : '#A04020';
          return (
            <g key={r.id}>
              <line x1={left} x2={W - right} y1={cy} y2={cy} stroke="#E5E5E5" strokeWidth={1} />
              <text x={left - 10} y={cy + 3.5} textAnchor="end" className="fill-slate-700 text-[10.5px]">
                {SHORT_LABEL[r.id] ?? r.method}
              </text>
              {Number.isFinite(v) && (
                <>
                  <circle cx={x(v)} cy={cy} r={4.5} fill={color} />
                  <text x={x(v) + (outOfRange && v > domain[1] ? -8 : 8)} y={cy - 7} textAnchor={outOfRange && v > domain[1] ? 'end' : 'start'} className="font-mono text-[9.5px]" fill={color}>
                    {fmt(v, unit)}
                    {outOfRange ? ' →' : ''}
                  </text>
                </>
              )}
            </g>
          );
        })}

        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={top + rows.length * rowH} y2={top + rows.length * rowH + 4} stroke="#9E9B93" />
            <text x={x(t)} y={top + rows.length * rowH + 16} textAnchor="middle" className="fill-slate-500 font-mono text-[9.5px]">
              {t.toFixed(unit === 'Å' ? 2 : 1)}
            </text>
          </g>
        ))}
      </svg>
      <figcaption className="fig-caption text-[13px]">
        <span className="fig-num" />
        <span className="fig-title">{title}</span> Green band: reference ± tolerance. Dashed: MACE-MP-0 reference.
      </figcaption>
    </figure>
  );
}

export function ReferenceComparisonSection({ comparison }: { comparison: ReferenceComparisonResult }) {
  const bondRows = comparison.rows.filter((r) => r.group === 'bond_length');
  const ratioRows = comparison.rows.filter((r) => r.group === 'stiffness_ratio');

  return (
    <section className="border-t border-slate-900">
      <div className="flex flex-wrap items-baseline justify-between gap-3 border-b border-slate-200 py-3">
        <div className="max-w-[78ch]">
          <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
            Reference comparison against MACE-MP-0 runs and STEM measurements
          </h2>
          <p className="mt-0.5 text-[12px] leading-relaxed text-slate-600">
            Each number this lab derives from the frames is set next to DFT literature, the MACE-MP-0
            reference law, or the independently measured STEM interval, and judged by the tolerance in the row. No scores,
            floors or weighting.
          </p>
        </div>
        <span className="font-mono text-xs font-semibold text-slate-800 tabular-nums">
          {comparison.passCount} / {comparison.testedCount} within tolerance
        </span>
      </div>

      <div className="grid grid-cols-1 gap-6 py-4 lg:grid-cols-2">
        <IntervalPanel
          title="Si–C bond length r₀ (3D) by method."
          rows={bondRows}
          domain={[1.6, 1.9]}
          ticks={[1.6, 1.65, 1.7, 1.75, 1.8, 1.85, 1.9]}
          reference={REF.dft.sic3R0}
          tolerance={TOLERANCES.bondLengthA}
          referenceLabel={`DFT ${REF.dft.sic3R0.toFixed(3)} Å`}
          mace={REF.mace.SiC.r0}
          maceLabel={`MACE ${REF.mace.SiC.r0.toFixed(3)}`}
          unit="Å"
        />
        <IntervalPanel
          title="Stiffness ratio k_SiC / k_CC by method."
          rows={ratioRows}
          domain={[0, 1.2]}
          ticks={[0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]}
          reference={REF.ratio.maceMorse}
          tolerance={TOLERANCES.stiffnessRatio}
          referenceLabel={`MACE Morse ${REF.ratio.maceMorse.toFixed(2)}`}
          mace={REF.ratio.maceHessian}
          maceLabel={`Hessian ${REF.ratio.maceHessian.toFixed(2)}`}
          unit=""
        />
      </div>

      <div className="overflow-x-auto border-t border-slate-200">
        <table className="booktabs">
          <thead>
            <tr className="border-b border-slate-200 text-[10.5px] uppercase tracking-wider text-slate-500">
              <th className="px-4 py-2 text-left font-medium">Method · quantity</th>
              <th className="px-3 py-2 text-right font-medium">This lab</th>
              <th className="px-3 py-2 text-left font-medium">Reference</th>
              <th className="px-3 py-2 text-right font-medium">Δ</th>
              <th className="px-3 py-2 text-right font-medium">Tolerance</th>
              <th className="px-3 py-2 text-right font-medium">Verdict</th>
            </tr>
          </thead>
          <tbody>
            {GROUP_ORDER.map((g) => {
              const groupRows = comparison.rows.filter((r) => r.group === g);
              if (groupRows.length === 0) return null;
              return (
                <Fragment key={g}>
                  <tr>
                    <td colSpan={6} className="px-4 pb-1 pt-4 kicker">
                      {GROUP_TITLES[g]}
                    </td>
                  </tr>
                  {groupRows.map((r) => {
                    const v = verdictLabel(r.verdict);
                    return (
                      <tr key={r.id} className="align-top">
                        <td className="px-4 py-2">
                          <div className="font-medium text-slate-900">
                            {r.method} <span className="font-normal text-slate-500">· {r.quantity}</span>
                          </div>
                          <div className="mt-0.5 max-w-[60ch] text-[11px] leading-snug text-slate-500">{r.note}</div>
                        </td>
                        <td className="whitespace-nowrap px-3 py-2 text-right font-mono tabular-nums text-slate-900">
                          {fmt(r.value, r.unit)} {r.value !== null && r.unit}
                        </td>
                        <td className="px-3 py-2 text-[11.5px] text-slate-700">
                          <div>{r.referenceLabel}</div>
                          <div className="mt-0.5 text-[10.5px] text-slate-400">{r.referenceSource}</div>
                        </td>
                        <td className="whitespace-nowrap px-3 py-2 text-right font-mono tabular-nums text-slate-700">
                          {r.verdict === 'pass' || r.verdict === 'fail' || r.verdict === 'not_a_test'
                            ? fmtDelta(r.delta, r.unit)
                            : '—'}
                        </td>
                        <td className="whitespace-nowrap px-3 py-2 text-right font-mono text-[11px] text-slate-600">
                          {r.tolerance}
                        </td>
                        <td className={`whitespace-nowrap px-3 py-2 text-right font-mono text-[11.5px] font-semibold ${v.className}`}>
                          {v.text}
                        </td>
                      </tr>
                    );
                  })}
                </Fragment>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
