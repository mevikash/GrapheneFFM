/**
 * Reference comparison: every number this app derives from the STEM frames is set next to an
 * external reference taken from the reference-run exports (src/data/reference/), and judged by a
 * fixed tolerance stated in the row. There are no scores, floors, targets or weighting.
 *
 * References:
 *   - DFT-PBE literature values, as tabulated (with citations) alongside the reference runs
 *   - MACE-MP-0 (medium) constrained-scan Morse law and Hessian stiffness
 *   - Measured projected Si–C medians with bootstrap 95% intervals
 *
 * Mirrored in python/graphene_lab/benchmarks.py. Keep the tolerances identical.
 */
import { REFERENCE_DATA as REF } from './referenceData';
import type {
  AgentSiteReview,
  ComparisonVerdict,
  FullAnalysisResult,
  ReferenceComparisonResult,
  ReferenceComparisonRow,
} from './types';

/** Tolerances, all stated in the UI and exports next to each verdict. */
export const TOLERANCES = {
  /** Pixel scale: both projects calibrate on the same C–C peak. */
  scaleRelative: 0.005,
  /** 3D Si–C r0 vs DFT. MACE itself is +0.042 Å, so this is "as close as MACE or closer". */
  bondLengthA: 0.05,
  /** k_SiC / k_CC vs MACE Morse (≈0.54). Covers the MACE Hessian ratio (≈0.56–0.58) and Tersoff 0.53. */
  stiffnessRatio: 0.1,
  /** Assumed Si buckling vs MACE vertical Si–C component. */
  bucklingA: 0.1,
  /** Relaxed Si height above the lattice plane vs DFT. */
  siHeightA: 0.1,
} as const;

function median(values: number[]): number | null {
  if (values.length === 0) return null;
  const s = [...values].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : 0.5 * (s[mid - 1] + s[mid]);
}

function within(value: number | null, reference: number, tol: number): ComparisonVerdict {
  if (value === null || !Number.isFinite(value)) return 'info';
  return Math.abs(value - reference) <= tol ? 'pass' : 'fail';
}

function row(r: Omit<ReferenceComparisonRow, 'delta'>): ReferenceComparisonRow {
  const delta = r.value !== null && r.reference !== null ? r.value - r.reference : null;
  return { ...r, delta };
}

/** MACE vertical Si–C component from its 3D and projected Si‑C₃ bond lengths. */
function maceVerticalSicA(): number {
  const r3d = REF.mace.SiC.r0;
  const proj = REF.dft.projectedSicMace;
  return Number.isFinite(proj) ? Math.sqrt(Math.max(0, r3d * r3d - proj * proj)) : NaN;
}

export function computeReferenceComparison(
  analysis: FullAnalysisResult,
  reviewedSites: Record<string, AgentSiteReview>
): ReferenceComparisonResult {
  const rows: ReferenceComparisonRow[] = [];
  const dftLabel = `DFT-PBE ${REF.dft.sic3R0.toFixed(3)} Å`;
  const ratioRef = REF.ratio.maceMorse;
  const ratioLabel = `MACE Morse ${ratioRef.toFixed(2)} (Hessian ${REF.ratio.maceHessian.toFixed(2)}, Tersoff ${REF.ratio.tersoffMorse.toFixed(2)})`;

  // ── Same data, same quantity: the two pipelines must agree before anything else matters.
  rows.push(
    row({
      id: 'scale',
      group: 'data',
      method: 'Calibration (C–C pair spectrum)',
      quantity: 'Pixel scale',
      unit: 'Å/px',
      value: analysis.calibration.angstromPerPx,
      reference: REF.scaleAPerPx,
      referenceLabel: `Reference calibration ${REF.scaleAPerPx.toFixed(4)} Å/px`,
      referenceSource: 'reference force_field_report.json · calibration',
      maceValue: null,
      tolerance: `±${(TOLERANCES.scaleRelative * 100).toFixed(1)} %`,
      verdict: within(
        analysis.calibration.angstromPerPx,
        REF.scaleAPerPx,
        TOLERANCES.scaleRelative * REF.scaleAPerPx
      ),
      note: 'Both pipelines set the scale from the same first C–C peak, so this checks the ingest, not the physics.',
    })
  );

  const m3 = REF.measured.sic3Fold;
  const sic3Proj = median(analysis.frameGraphs.flatMap((fg) => fg.sicDists3Fold));
  rows.push(
    row({
      id: 'proj_sic3_median',
      group: 'data',
      method: 'Bond graph (3-fold Si)',
      quantity: 'Projected Si–C median, 3-fold Si',
      unit: 'Å',
      value: sic3Proj,
      reference: m3.data_SiC_A,
      referenceLabel: `Measured STEM ${m3.data_SiC_A.toFixed(3)} [${m3.data_SiC_A_lo.toFixed(3)}, ${m3.data_SiC_A_hi.toFixed(3)}] Å, n = ${m3.n_si}`,
      referenceSource: 'reference data.json · labels (step6_labels_comparison.csv)',
      maceValue: m3.model_SiC_A,
      tolerance: 'inside measured 95 % interval',
      verdict:
        sic3Proj === null
          ? 'info'
          : sic3Proj >= m3.data_SiC_A_lo && sic3Proj <= m3.data_SiC_A_hi
            ? 'pass'
            : 'fail',
      note: 'Same STEM centres. Site selection differs (this app counts each 3-fold Si per frame with its own cutoffs), so a miss points at the bond-graph cutoffs.',
    })
  );

  rows.push(
    row({
      id: 'cc_r0',
      group: 'data',
      method: 'PMF + Morse (C–C)',
      quantity: 'C–C r₀',
      unit: 'Å',
      value: analysis.ccPmf.morse.r0,
      reference: 1.42,
      referenceLabel: 'Graphene 1.42 Å',
      referenceSource: 'used to set the pixel scale',
      maceValue: REF.mace.CC.r0,
      tolerance: '—',
      verdict: 'not_a_test',
      note: 'The pixel scale is chosen so the C–C peak sits at 1.42 Å, so agreement here is built in.',
    })
  );

  // ── Inputs the analysis assumes rather than measures.
  const dzAssumed = analysis.config.applySi3BucklingCorrection ? analysis.config.si3BucklingDzA : 0;
  const dzMace = maceVerticalSicA();
  rows.push(
    row({
      id: 'buckling_dz',
      group: 'inputs',
      method: 'Si@C3 buckling correction (config)',
      quantity: 'Assumed vertical Si–C offset',
      unit: 'Å',
      value: dzAssumed,
      reference: dzMace,
      referenceLabel: `MACE √(r₃D² − r_proj²) = ${dzMace.toFixed(3)} Å`,
      referenceSource: 'reference step3_projection.csv / step4_morse.csv',
      maceValue: dzMace,
      tolerance: `±${TOLERANCES.bucklingA.toFixed(2)} Å`,
      verdict: within(dzAssumed, dzMace, TOLERANCES.bucklingA),
      note: 'This offset converts projected lengths to 3D in the PMF, score-matching and BP-NNP fits, so it sets their r₀ directly.',
    })
  );

  // ── 3D Si–C bond length per method.
  const bondMethods: { id: string; method: string; value: number; note: string }[] = [
    {
      id: 'r0_pmf',
      method: 'PMF + Morse (Si@C3)',
      value: analysis.sic3Pmf.morse.r0,
      note: 'Boltzmann-inverted projected histogram plus the configured buckling offset.',
    },
    {
      id: 'r0_dsm',
      method: 'Denoising score matching (all Si)',
      value: analysis.scoreMatching.sic.r0,
      note: 'Pools 3-fold and 4-fold Si, so it is not a clean Si@C3 value.',
    },
    {
      id: 'r0_nnp',
      method: 'Behler–Parrinello NNP',
      value: analysis.neuralPotential.sicCurve.r0,
      note: 'Minimum of the learned Si–C pair curve.',
    },
    {
      id: 'r0_bond_order',
      method: 'Erhart–Albe ABOP (published, not fitted)',
      value: analysis.bondOrder.sic3DEqA,
      note: 'A literature potential evaluated as-is; it tests the potential, not the STEM data.',
    },
  ];
  for (const m of bondMethods) {
    rows.push(
      row({
        id: m.id,
        group: 'bond_length',
        method: m.method,
        quantity: 'Si–C r₀, 3D',
        unit: 'Å',
        value: m.value,
        reference: REF.dft.sic3R0,
        referenceLabel: dftLabel,
        referenceSource: REF.dft.sic3R0Source,
        maceValue: REF.mace.SiC.r0,
        tolerance: `±${TOLERANCES.bondLengthA.toFixed(2)} Å`,
        verdict: within(m.value, REF.dft.sic3R0, TOLERANCES.bondLengthA),
        note: m.note,
      })
    );
  }

  // ── Relative stiffness (ratios are more trustworthy than absolute k for MACE, which is ~21% soft).
  const ratioMethods: { id: string; method: string; value: number }[] = [
    { id: 'ratio_pmf', method: 'PMF + Morse (Si@C3 / C–C)', value: analysis.sic3Pmf.morse.k / analysis.ccPmf.morse.k },
    { id: 'ratio_dsm', method: 'Denoising score matching', value: analysis.scoreMatching.sic.k / analysis.scoreMatching.cc.k },
    { id: 'ratio_nnp', method: 'Behler–Parrinello NNP', value: analysis.neuralPotential.sicCurve.k / analysis.neuralPotential.ccCurve.k },
    {
      id: 'ratio_bond_order',
      method: 'ABOP Si–C / Lindsay–Broido C–C',
      value: analysis.bondOrder.sicStiffnessEvA2 / analysis.bondOrder.ccLb2010StiffnessEvA2,
    },
  ];
  for (const m of ratioMethods) {
    rows.push(
      row({
        id: m.id,
        group: 'stiffness_ratio',
        method: m.method,
        quantity: 'k_SiC / k_CC',
        unit: '',
        value: m.value,
        reference: ratioRef,
        referenceLabel: ratioLabel,
        referenceSource: 'reference step4_morse.csv, step4_stiffness.csv',
        maceValue: ratioRef,
        tolerance: `±${TOLERANCES.stiffnessRatio.toFixed(2)}`,
        verdict: within(m.value, ratioRef, TOLERANCES.stiffnessRatio),
        note: 'A ratio cancels the effective-temperature scale, so it is the fairest test of a STEM-derived stiffness.',
      })
    );
  }

  // ── Absolute stiffness: reported, not judged.
  rows.push(
    row({
      id: 'k_abs_pmf',
      group: 'absolute_stiffness',
      method: 'PMF + Morse (Si@C3)',
      quantity: 'k_SiC',
      unit: 'eV/Å²',
      value: analysis.sic3Pmf.morse.k,
      reference: REF.mace.SiC.k,
      referenceLabel: `MACE Morse ${REF.mace.SiC.k.toFixed(1)} eV/Å² (Hessian ${REF.hessian.SiC_3D.toFixed(1)})`,
      referenceSource: 'reference step4_morse.csv',
      maceValue: REF.mace.SiC.k,
      tolerance: '—',
      verdict: 'not_a_test',
      note: `T_eff = ${Math.round(analysis.tEffK)} K is set by assuming k_CC = ${analysis.config.refCcStiffnessEvA2} eV/Å², and centre scatter is localisation error plus static disorder (centre-localisation analysis), so equipartition does not give an absolute k.`,
    })
  );

  // ── In-sample check: shown for completeness.
  rows.push(
    row({
      id: 'md_gr_overlap',
      group: 'in_sample',
      method: 'Langevin NVT MD',
      quantity: 'g(r) overlap with the fitted histograms',
      unit: '',
      value: analysis.validation.mdComparison.grOverlapScore,
      reference: null,
      referenceLabel: 'Same histograms the Morse fits were made from',
      referenceSource: 'this app',
      maceValue: null,
      tolerance: '—',
      verdict: 'not_a_test',
      note: 'MD run with the fitted potential reproduces the data it was fitted to; this is a consistency check, not validation.',
    })
  );

  // ── Surrogate relaxations, only once the user has actually run some.
  const reviews = Object.values(reviewedSites).filter((r) => r.envClass === 'pyramidal_sic3');
  const heights = reviews.map((r) => r.anchorSiDzA);
  const meanHeight = heights.length ? heights.reduce((s, v) => s + v, 0) / heights.length : null;
  const importedCount = reviews.filter((r) => r.origin === 'traces_json' || r.origin === 'csv').length;
  const importedNote = importedCount > 0 ? ` ${importedCount} of ${reviews.length} values were imported from saved files, not recomputed here.` : '';
  rows.push(
    row({
      id: 'surrogate_si_height',
      group: 'surrogate',
      method: `Morse surrogate z-relaxation (${reviews.length} reviewed Si@C3${importedCount ? `, ${importedCount} imported` : ''})`,
      quantity: 'Si height above lattice plane',
      unit: 'Å',
      value: meanHeight,
      reference: REF.dft.siHeight,
      referenceLabel: `DFT-PBE ${REF.dft.siHeight.toFixed(3)} Å`,
      referenceSource: REF.dft.siHeightSource,
      maceValue: REF.dft.siHeightMace,
      tolerance: `±${TOLERANCES.siHeightA.toFixed(2)} Å`,
      verdict: meanHeight === null ? 'info' : within(meanHeight, REF.dft.siHeight, TOLERANCES.siHeightA),
      note:
        meanHeight === null
          ? 'Run the defect agent on pyramidal Si@C3 sites to fill this row.'
          : 'Mean over reviewed sites, xy fixed to the STEM columns. The pair surrogate reproduces the MACE Si–C length but leaves Si height seed-dependent (about 0.66–0.99 Å for seeds 0.55–1.7 Å); use real MACE through python/atomic_mcp_server.py for buckling.' + importedNote,
    })
  );

  const tested = rows.filter((r) => r.verdict === 'pass' || r.verdict === 'fail');
  return {
    referenceModel: REF.modelLabel,
    rows,
    testedCount: tested.length,
    passCount: tested.filter((r) => r.verdict === 'pass').length,
    failCount: tested.filter((r) => r.verdict === 'fail').length,
    reviewedSiteCount: Object.keys(reviewedSites).length,
  };
}
