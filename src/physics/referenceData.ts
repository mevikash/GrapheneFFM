/**
 * Reference data: MACE-MP-0 interaction law, literature values and the measured STEM
 * intervals exported by separate reference runs on the same dataset.
 *
 * The JSON files under src/data/reference/ are copied verbatim by scripts/sync_reference_data.sh.
 * Nothing here is tuned to this app's results: every number is read from those files.
 */
import reportJson from '../data/reference/force_field_report.json';
import dataJson from '../data/reference/data.json';

export interface MorseLaw {
  r0: number;
  a: number;
  De: number;
  k: number;
  structure: string;
}

export interface ReferenceValidationRow {
  result: string;
  method: string;
  reference: string;
  value: string;
  cls: 'ok' | 'mid' | 'no' | string;
  verdict: string;
  source: string;
}

export interface ReferenceLiteratureRow {
  quantity: string;
  reference: number;
  reference_type: string;
  source: string;
  mace: number | null;
  mace_dev_pct: number | null;
  tersoff: number | null;
  tersoff_dev_pct: number | null;
}

export interface ReferenceLabelRow {
  method: string;
  data_label: string;
  n_si: number;
  indicative: boolean;
  data_SiC_A: number;
  data_SiC_A_lo: number;
  data_SiC_A_hi: number;
  model_SiC_A: number;
}

interface ReferenceReport {
  interaction_law: {
    model: string;
    form: string;
    mace: { CC: MorseLaw; SiC: MorseLaw };
    tersoff_comparison: { CC: MorseLaw; SiC: MorseLaw };
    hessian_k_eV_per_A2: { SiC_3D: number; CC_3D: number; SiC_projected: number };
    caveats: string[];
  };
  calibration: { scale_used_A_per_px: number; peak1_px: number; field_of_view_nm: number };
  noise_model: {
    per_axis_noise_A: { sigma_C: number; sigma_C_near_Si: number; sigma_Si: number };
  };
  validation: ReferenceValidationRow[];
  references: {
    dataset: { authors: string; title: string; journal: string; year: number; doi: string };
  };
}

interface ReferenceDataFile {
  literature: { rows: ReferenceLiteratureRow[] };
  labels: { rows: ReferenceLabelRow[] };
  law: { scans: { method: string; bond: string; r: number; E: number }[] };
}

const report = reportJson as unknown as ReferenceReport;
const data = dataJson as unknown as ReferenceDataFile;

function literature(quantityPrefix: string): ReferenceLiteratureRow {
  const row = data.literature.rows.find((r) => r.quantity.startsWith(quantityPrefix));
  if (!row) throw new Error(`reference literature row not found: ${quantityPrefix}`);
  return row;
}

function measured(label: string): ReferenceLabelRow {
  const row = data.labels.rows.find((r) => r.method === 'mace' && r.data_label === label);
  if (!row) throw new Error(`reference measured row not found: ${label}`);
  return row;
}

const dftSic3 = literature('Si‑C₃ Si–C bond, 3D');
const dftSiHeight = literature('Si‑C₃ Si height above lattice plane');
const dftProjected = literature('Si‑C₃ Si–C bond, projected');
const dftSic4 = literature('Si‑C₄ Si–C bond');
const dftCc = literature('graphene C–C bond (Å)');
const measured3Fold = measured('3-fold');
const measuredClean = measured('far_no_short');

const maceLaw = report.interaction_law.mace;
const tersoffLaw = report.interaction_law.tersoff_comparison;
const hessian = report.interaction_law.hessian_k_eV_per_A2;

/** Flat, typed view of every reference number the app compares against. */
export const REFERENCE_DATA = {
  modelLabel: report.interaction_law.model,
  form: report.interaction_law.form,
  caveats: report.interaction_law.caveats,
  mace: maceLaw,
  tersoff: tersoffLaw,
  hessian,
  ratio: {
    maceMorse: maceLaw.SiC.k / maceLaw.CC.k,
    maceHessian: hessian.SiC_3D / hessian.CC_3D,
    tersoffMorse: tersoffLaw.SiC.k / tersoffLaw.CC.k,
  },
  dft: {
    sic3R0: dftSic3.reference,
    sic3R0Source: dftSic3.source,
    siHeight: dftSiHeight.reference,
    siHeightMace: dftSiHeight.mace ?? NaN,
    siHeightSource: dftSiHeight.source,
    projectedSic: dftProjected.reference,
    projectedSicSource: dftProjected.source,
    projectedSicMace: dftProjected.mace ?? NaN,
    sic4R0: dftSic4.reference,
    sic4R0Mace: dftSic4.mace ?? NaN,
    sic4R0Tersoff: dftSic4.tersoff ?? NaN,
    sic4R0Source: dftSic4.source,
    ccR0: dftCc.reference,
  },
  measured: {
    sic3Fold: measured3Fold,
    sicClean: measuredClean,
  },
  scaleAPerPx: report.calibration.scale_used_A_per_px,
  noise: report.noise_model.per_axis_noise_A,
  validation: report.validation,
  literatureRows: data.literature.rows,
  scans: data.law.scans,
  dataset: report.references.dataset,
} as const;

export type ReferenceData = typeof REFERENCE_DATA;

/** Morse energy relative to the minimum, U(r) - U(r0). */
export function morseEnergy(law: Pick<MorseLaw, 'r0' | 'a' | 'De'>, r: number): number {
  const x = Math.exp(-law.a * (r - law.r0));
  return law.De * (1 - x) * (1 - x);
}

/** Morse force F = -dU/dr. */
export function morseForce(law: Pick<MorseLaw, 'r0' | 'a' | 'De'>, r: number): number {
  const x = Math.exp(-law.a * (r - law.r0));
  return -2 * law.a * law.De * x * (1 - x);
}
