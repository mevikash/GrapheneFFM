import { ABOP_PAIR_CONSTANTS, TERSOFF_C_LINDSAY_2010 } from '../physics/bondOrder';
import { GRAPHENE_CC_REF_A } from '../physics/calibration';
import { REFERENCE_DATA as REF } from '../physics/referenceData';
import type { FullAnalysisResult, ReferenceComparisonResult } from '../physics/types';
import { DEFAULT_ANALYSIS_CONFIG as D } from '../physics/validation';

interface DevelopmentStatusPanelProps {
  analysis: FullAnalysisResult;
  comparison: ReferenceComparisonResult;
}

/** Erhart & Albe (2005), Table I, C–C pair: S. The code's adapted value differs. */
const ERHART_ALBE_TABLE_I_CC_S = 2.167;

const STRATEGY_LABEL: Record<string, string> = {
  adaptive: 'adaptive (estimated shell valleys)',
  lindsay2010: 'literature preset (hybrid)',
  custom: 'custom (user-set)',
};

const f3 = (v: number) => v.toFixed(3);

export function DevelopmentStatusPanel({ analysis, comparison }: DevelopmentStatusPanelProps) {
  const c = analysis.config;
  const dzRef = comparison.rows.find((r) => r.id === 'buckling_dz')?.reference ?? NaN;

  const rows: { name: string; startup: string; current: string; reference: string; origin: string }[] = [
    {
      name: 'C–C / Si–C / Si–Si cutoffs',
      startup: `${D.rCutCcA} / ${D.rCutSicA} / ${D.rCutSisiA} Å`,
      current: `${f3(analysis.effectiveRCutCcA)} / ${f3(analysis.effectiveRCutSicA)} / ${f3(analysis.effectiveRCutSisiA)} Å`,
      reference: '—',
      origin:
        'Application defaults. Adaptive mode replaces them with estimated g(r) shell valleys; the literature preset is a hybrid.',
    },
    {
      name: 'Cutoff switching half-width',
      startup: `${D.cutoffSwitchDA} Å`,
      current: `${c.cutoffSwitchDA} Å`,
      reference: '—',
      origin: 'Application setting; not a universally validated cutoff width.',
    },
    {
      name: 'Reference C–C stiffness',
      startup: `${D.refCcStiffnessEvA2} eV/Å²`,
      current: `${c.refCcStiffnessEvA2} eV/Å²`,
      reference: `MACE ${REF.mace.CC.k.toFixed(1)} (Hessian ${REF.hessian.CC_3D.toFixed(1)}) · Tersoff ${REF.tersoff.CC.k.toFixed(1)}`,
      origin: 'Assumed calibration input that sets T_eff. Source and transferability not verified.',
    },
    {
      name: 'Localisation noise σ',
      startup: `${D.locNoiseSigmaA} Å`,
      current: `${c.locNoiseSigmaA} Å`,
      reference: `measured σ_C ${REF.noise.sigma_C.toFixed(3)} · σ_Si ${REF.noise.sigma_Si.toFixed(3)} Å`,
      origin: 'Assumed measurement noise; should come from the imaging workflow.',
    },
    {
      name: 'Si@C3 height correction',
      startup: `${D.si3BucklingDzA} Å (${D.applySi3BucklingCorrection ? 'enabled' : 'off'})`,
      current: `${c.si3BucklingDzA} Å (${c.applySi3BucklingCorrection ? 'enabled' : 'off'})`,
      reference: `MACE vertical Si–C ${dzRef.toFixed(2)} Å`,
      origin: 'Assumed geometry correction, applied to every site; it sets the 3D r₀ of the PMF, score-matching and BP-NNP fits.',
    },
    {
      name: 'C–C scale anchor',
      startup: `${GRAPHENE_CC_REF_A.toFixed(2)} Å`,
      current: `${GRAPHENE_CC_REF_A.toFixed(2)} Å`,
      reference: '—',
      origin: 'Fixed graphene value used to set the pixel scale. Agreement with it is not independent validation.',
    },
  ];

  return (
    <section aria-labelledby="dev-status-heading" className="mt-12 border-t-2 border-slate-900 pt-5">
      <div className="kicker text-amber-700">Project in development · scientific validation not yet established</div>
      <h2 id="dev-status-heading" className="mt-1 font-serif text-[1.25rem] font-medium leading-snug text-slate-900">
        Status of these results
      </h2>
      <p className="prose-measure mt-2 font-serif text-[15px] leading-relaxed text-slate-700">
        This project is not complete. Results are preliminary, and work continues toward independent benchmarking,
        verified parameter sources and calibrated uncertainty. Internal checks support development; they do not
        establish scientific accuracy. A partial external comparison against DFT, MACE-MP-0 reference runs and
        measured STEM intervals is on the Validation &amp; Code page: currently{' '}
        <span className="font-mono text-[14px] tabular-nums">
          {comparison.passCount}/{comparison.testedCount}
        </span>{' '}
        quantities fall within tolerance.
      </p>

      <h3 className="mt-6 font-serif text-[16px] font-medium text-slate-900">Where do the initial parameters come from?</h3>
      <p className="mt-1 max-w-[80ch] text-[12.5px] leading-relaxed text-slate-600">
        Starting values mix application defaults, literature references and estimates from the loaded data; they are
        not all taken from one benchmark paper. Current cutoff strategy:{' '}
        <span className="font-medium text-slate-800">{STRATEGY_LABEL[c.cutoffStrategy] ?? c.cutoffStrategy}</span>.
      </p>

      <div className="mt-3 overflow-x-auto">
        <table className="booktabs">
          <thead>
            <tr className="border-b border-slate-200 text-[10.5px] uppercase tracking-wider text-slate-500">
              <th className="px-4 py-2 text-left font-medium">Parameter</th>
              <th className="px-3 py-2 text-right font-medium">Startup</th>
              <th className="px-3 py-2 text-right font-medium">Current</th>
              <th className="px-3 py-2 text-left font-medium">Reference value</th>
              <th className="px-3 py-2 text-left font-medium">Origin / limitation</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.name} className="align-top">
                <td className="px-4 py-2 font-medium text-slate-900">{r.name}</td>
                <td className="whitespace-nowrap px-3 py-2 text-right font-mono text-[11.5px] tabular-nums">{r.startup}</td>
                <td className="whitespace-nowrap px-3 py-2 text-right font-mono text-[11.5px] tabular-nums">{r.current}</td>
                <td className="px-3 py-2 font-mono text-[11px] text-slate-600">{r.reference}</td>
                <td className="max-w-[44ch] px-3 py-2 text-[11.5px] leading-snug text-slate-600">{r.origin}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <ul className="mt-4 max-w-[90ch] list-disc space-y-1.5 pl-5 text-[12.5px] leading-relaxed text-slate-700">
        <li>
          Lindsay &amp; Broido (2010) supplies the carbon-potential reference (B = {TERSOFF_C_LINDSAY_2010.B} eV,
          h = {TERSOFF_C_LINDSAY_2010.h}). It does not validate the added Si interactions or this implementation.
        </li>
        <li>
          Erhart &amp; Albe (2005), Table I, is the Si/C/SiC reference. The code holds adapted constants and mixed Si–C
          interactions and is not a verified reproduction of that set; for example its C–C pair S ={' '}
          {ABOP_PAIR_CONSTANTS.CC.S} differs from Table I&apos;s {ERHART_ALBE_TABLE_I_CC_S}.
        </li>
        <li>
          PMF/Morse parameters are fitted to the loaded coordinates under the assumptions above. BP-NNP and score-matching
          metrics use generated denoising targets (F* = −k<sub>B</sub>T<sub>eff</sub>·ε/σ²), not measured forces.
        </li>
        <li>
          The defect agent&apos;s engine is a Morse surrogate whose C–C and Si–C pairs come from the MACE-MP-0 fit; it is
          not a trained MACE model. It reproduces the MACE Si–C length, but its Si height depends on the starting guess.
          Real MACE-MP-0 runs only through <code className="font-mono text-[11.5px]">python/atomic_mcp_server.py</code>.
          All of these outputs are provisional.
        </li>
      </ul>

      <details className="mt-6 border-t border-slate-200 pt-3">
        <summary className="cursor-pointer font-serif text-[16px] font-medium text-slate-900">
          Implementation guide: from prototype to validated results
        </summary>
        <ol className="mt-3 max-w-[90ch] list-decimal space-y-2 pl-5 text-[12.5px] leading-relaxed text-slate-700">
          <li>
            <strong>Document every parameter.</strong> Record value, unit, role, source (DOI, table, equation) and whether
            it is copied, converted, assumed or fitted. Keep defaults and fitted outputs separate.
          </li>
          <li>
            <strong>Reproduce one published baseline.</strong> Use a complete, consistent parameter set with its exact
            equations. For Erhart–Albe SiC, start from the paper&apos;s recommended Si, C and Si–C sets and verify unit
            and angular-convention conversions. Treat hybrid mixing as a separate experimental model.
          </li>
          <li>
            <strong>Verify the implementation.</strong> Compare energies and forces with a trusted implementation on
            identical structures. Check force gradients, symmetries and cutoff continuity, then reproduce selected
            published observables.
          </li>
          <li>
            <strong>Freeze independent reference data.</strong> Obtain expert-reviewed site labels and, for energy/force
            claims, documented DFT references. Keep repeated observations of a defect together in specimen or trajectory
            splits. Fit calibration and model settings on training data only.
          </li>
          <li>
            <strong>Evaluate frozen predictions.</strong> Report precision/recall and confusion matrices for
            classification, or energy/force MAE and RMSE with units. Compare baseline and agent-assisted results on the
            same held-out cases. Refitting each subset only measures stability.
          </li>
          <li>
            <strong>Establish uncertainty and release criteria.</strong> Report sample counts, confidence intervals,
            failures and sensitivity to noise and cutoffs. Calibrate confidence on separate data. Keep &ldquo;not
            evaluated&rdquo; visible until these checks are complete.
          </li>
        </ol>
        <p className="mt-3 text-[11.5px] text-slate-500">
          Methodological guidance: J. D. Morrow, J. L. A. Gardner &amp; V. L. Deringer, &ldquo;How to validate machine-learned
          interatomic potentials,&rdquo; <em>J. Chem. Phys.</em> 158, 121501 (2023). These steps are planned work, not
          completed results.
        </p>
      </details>
    </section>
  );
}
