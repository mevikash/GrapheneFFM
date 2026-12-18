export type Species = 0 | 1; // 0 = Carbon, 1 = Silicon

export type AtomRole =
  | 'C_bulk'
  | 'C_si_neighbor'
  | 'C_edge'
  | 'Si_3fold'
  | 'Si_4fold'
  | 'Si_other';

export type CutoffStrategy = 'adaptive' | 'lindsay2010' | 'custom';
export type MdForceEngine = 'nnp' | 'lindsay2010' | 'morse';

export interface RawAtom {
  row: number;
  col: number;
  species: Species;
}

export interface StemCoordsPayload {
  frames: number[][];
  shape: [number, number, number];
  imageSize: number;
  stride: number;
}

export interface ClassifiedAtom extends RawAtom {
  id: number;
  xA: number;
  yA: number;
  coordination: number;
  effectiveCoord: number; // Smooth cosine fc(r) weighted coordination z_eff
  cNeighborCount: number;
  siNeighborCount: number;
  role: AtomRole;
  excluded: boolean;
}

export interface BondEdge {
  i: number;
  j: number;
  distA: number;
  weightFc: number; // Smooth cutoff weight f_c(r) in [0, 1]
  type: 'C-C' | 'Si-C' | 'Si-Si';
  siRole?: 'Si_3fold' | 'Si_4fold' | 'Si_other';
  excluded: boolean;
}

export interface FrameGraph {
  frameIndex: number;
  atoms: ClassifiedAtom[];
  bonds: BondEdge[];
  ccDists: number[];
  sicDistsAll: number[];
  sicDists3Fold: number[];
  sicDists4Fold: number[];
  siSiDists: number[];
  csiCAnglesDeg: number[];
  counts: {
    cBulk: number;
    cSiNeighbor: number;
    cEdge: number;
    si3Fold: number;
    si4Fold: number;
    siOther: number;
    siSiPairs: number;
    totalC: number;
    totalSi: number;
    totalAtoms: number;
  };
}

export interface CalibrationBin {
  distPx: number;
  distA: number;
  count: number;
}

export interface ShellValleyInfo {
  rMinA: number;
  rMaxA: number;
  valleyCenterA: number;
  switchingWidthDA: number;
  firstPeakA: number;
  secondPeakA: number;
  histogram: { rA: number; grNorm: number; fc: number }[];
}

export interface CalibrationResult {
  peakCcPx: number;
  secondPeakCcPx: number;
  secondToFirstRatio: number;
  angstromPerPx: number;
  fovNm: number;
  ccSigmaPx: number;
  ccSigmaA: number;
  histogram: CalibrationBin[];
  ccShell: ShellValleyInfo;
  sicShell: ShellValleyInfo;
  sisiShell: ShellValleyInfo;
}

export interface MorseParams {
  r0: number;
  De: number;
  a: number;
  k: number;
  rSquared: number;
  rmseEv: number;
  sampleCount: number;
}

export interface PotentialSamplePoint {
  r: number;
  gr: number;
  uPmf: number | null;
  uMorse: number;
  fMorse: number;
  count: number;
}

export interface PmfFitResult {
  label: string;
  pairType: 'C-C' | 'Si-C-all' | 'Si@C3' | 'Si@C4' | 'Si-Si';
  morse: MorseParams;
  points: PotentialSamplePoint[];
  meanBondA: number;
  stdBondA: number;
  bucklingDzA: number;
}

export interface ScoreMatchingCurvePoint {
  r: number;
  fDsm: number;
  uDsm: number;
}

export interface ScoreMatchingPairResult {
  pairType: 'C-C' | 'Si-C';
  r0: number;
  k: number;
  minEnergyEv: number;
  points: ScoreMatchingCurvePoint[];
}

export interface ScoreMatchingResult {
  cc: ScoreMatchingPairResult;
  sic: ScoreMatchingPairResult;
  noiseSigmaA: number;
  rbfCount: number;
  trainingSamples: number;
}

export interface NnpEpochMetric {
  epoch: number;
  loss: number;
  forceRmseEvA: number;
}

export interface NnpParityPoint {
  targetForce: number;
  predForce: number;
  species: Species;
}

export interface NeuralPotentialWeights {
  descriptorDim: number;
  hidden1Dim: number;
  hidden2Dim: number;
  etaRadial: number[];
  rsRadial: number[];
  etaAngular: number[];
  zetaAngular: number[];
  lambdaAngular: number[];
  rcutCc: number;
  rcutSic: number;
  speciesMlp: {
    W1: number[][];
    b1: number[];
    W2: number[][];
    b2: number[];
    W3: number[];
    b3: number;
  }[];
  featureMean: number[];
  featureStd: number[];
}

export interface NeuralPotentialResult {
  architectureLabel: string;
  symmetryDescCount: number;
  totalParameters: number;
  trainingSamples: number;
  epochs: NnpEpochMetric[];
  paritySample: NnpParityPoint[];
  forceR2: number;
  forceRmseEvA: number;
  ccCurve: { r0: number; k: number; points: { r: number; uNnp: number; fNnp: number }[] };
  sicCurve: { r0: number; k: number; points: { r: number; uNnp: number; fNnp: number }[] };
  weights: NeuralPotentialWeights;
}

export interface BondOrderBenchmarkResult {
  citation: string;
  diatomCc: { r: number; u: number; f: number }[];
  diatomSic: { r: number; u: number; f: number }[];
  diatomSisi: { r: number; u: number; f: number }[];
  grapheneLb2010CohVsR: { r: number; ecohPerAtom: number }[];
  grapheneAbop2005CohVsR: { r: number; ecohPerAtom: number }[];
  grapheneLb2010R0A: number;
  grapheneLb2010EcohEv: number;
  grapheneAbop2005R0A: number;
  grapheneAbop2005EcohEv: number;
  sic3DEqA: number;
  sic4DEqA: number;
  sisiAbopR0A: number;
  sisiAbopDeEv: number;
  ccLb2010StiffnessEvA2: number;
  ccAbop2005StiffnessEvA2: number;
  sicStiffnessEvA2: number;
  sisiAbopStiffnessEvA2: number;
  summaryNote: string;
}

export interface SiTrackPoint {
  frame: number;
  xA: number;
  yA: number;
  row: number;
  col: number;
  role: AtomRole;
}

export interface SiTrajectory {
  trackId: number;
  points: SiTrackPoint[];
  totalPathA: number;
  netDisplacementA: number;
  maxStepA: number;
  jumpCount: number;
}

export interface SiJumpEvent {
  trackId: number;
  fromFrame: number;
  toFrame: number;
  displacementA: number;
  fromX: number;
  fromY: number;
  toX: number;
  toY: number;
  fromRole: AtomRole;
  toRole: AtomRole;
}

export interface SiDynamicsResult {
  trajectories: SiTrajectory[];
  jumps: SiJumpEvent[];
  frameDriftA: { frame: number; dxA: number; dyA: number }[];
  totalSiFramePairs: number;
  hopRatePerSec: number;
  attemptFreqHz: number;
  kramersBarrierEv: number;
  morseBridgeBarrierEv: number;
  frameIntervalSec: number;
}

export type SiEnvironmentClass =
  | 'pore_edge_asym'
  | 'si_si_cluster'
  | 'under_coord_adatom'
  | 'over_coord_amorphous'
  | 'pyramidal_sic3'
  | 'planar_sic4'
  | 'user_roi_box';

export interface DefectBoundingBox {
  id: string;
  frameIdx: number;
  source: 'user' | 'agent';
  label: string;
  category: SiEnvironmentClass | 'nanopore_region' | 'custom';
  xMinA: number;
  yMinA: number;
  xMaxA: number;
  yMaxA: number;
  anchorSiIdx?: number;
  cCount: number;
  siCount: number;
  siIndices: number[];
  rationale?: string;
  createdAtIso: string;
}

export type LlmProviderId = 'gemini' | 'openai_compatible' | 'anthropic' | 'ollama';
/** Providers recorded on agent runs; 'scripted' is the offline demo client of the Python agent server. */
export type AgentRunProviderId = LlmProviderId | 'scripted';

export interface LlmWorkflowSettings {
  provider: LlmProviderId;
  model: string;
  baseUrl?: string;
}

export interface AgentToolCallRecord {
  tool: string;
  arguments: Record<string, unknown>;
  result: unknown;
  timestampIso: string;
}

export interface AgentTraceTurn {
  turn: number;
  thoughts: string[];
  calls: AgentToolCallRecord[];
  assistantText?: string;
}

export interface AgentCommittedCutoff {
  siSiteClass: string;
  rCutCcA: number;
  rCutSicA: number;
  rCutSisiA: number;
  switchingWidthA: number;
  justification: string;
}

export interface AgentSiteReview {
  key: string; // `${frameIdx}:${anchorSiIdx}`
  frameIdx: number;
  anchorSiIdx: number;
  envClass: SiEnvironmentClass;
  modelUsed: string;
  providerUsed: AgentRunProviderId;
  anchorSiDzA: number;
  energyGainEv: number;
  recommendedSicCutA: number;
  covalentBonds3d: number;
  strainedBridges: number;
  brokenPoreGaps: number;
  naiveAsymError: boolean;
  classificationSummary: string;
  committedCutoff?: AgentCommittedCutoff;
  narrative: string;
  reviewedAtIso: string;
  /** Where this review came from; absent means produced in this session. */
  origin?: 'session' | 'traces_json' | 'csv';
  /** Set by the agentic MACE workflow: simulator backend and ledger ids the values were copied from. */
  simBackend?: 'mace' | 'surrogate';
  ledgerResultIds?: string[];
  roiId?: string;
}

/** Agentic MACE workflow (Python agent server) */
export interface AgentRoi {
  roi_id: string;
  frame_idx: number;
  bounds_A: [number, number, number, number];
  target_kind: 'si_site' | 'carbon_region' | 'mixed';
  label: string;
  rationale: string;
  priority: number;
  anchor_si_idx: number | null;
  core_atom_count: number;
  core_atom_indices: number[];
  status: 'proposed' | 'built' | 'simulated' | 'reported' | 'skipped';
}

export interface AgentStructure {
  structure_id: string;
  roi_id: string;
  frame_idx: number;
  n_atoms: number;
  n_Si: number;
  n_C: number;
  role_counts: Record<string, number>;
  outer_bounds_A: [number, number, number, number];
  cell_A: [number, number, number];
  params: Record<string, unknown>;
  structure_hash: string;
  atom_indices: number[];
  roles: string[];
  z_seed_A: number[];
}

export interface AgentLedgerRecord {
  result_id: string;
  seq: number;
  kind: 'relax' | 'md';
  roi_id: string;
  structure_id: string;
  structure_hash: string;
  backend: 'mace' | 'surrogate';
  model_label: string;
  params: Record<string, unknown>;
  outputs: Record<string, unknown>;
  rationale: string;
  created_at: string;
  record_hash: string;
  frame_idx: number;
  atom_indices: number[];
  relaxed_z_A?: number[];
  energy_trace?: { step: number; energy_eV: number; fmax_eV_A: number }[];
  temperature_trace_K?: number[];
}

export interface AgentClaimCheck {
  n_claims: number;
  n_unmatched: number;
  status: 'ok' | 'numeric_claim_mismatch';
  claims: { text: string; matched: boolean; matched_path: string | null }[];
}

export interface AgentFinding {
  roi_id: string;
  type: 'finding' | 'skipped';
  interpretation: string;
  confidence: 'low' | 'medium' | 'high' | null;
  cited_result_ids: string[];
  claim_check: AgentClaimCheck;
}

export interface AgentCutoff {
  roi_id: string;
  pair: 'C-C' | 'Si-C' | 'Si-Si';
  cutoff_A: number;
  rule: string;
  source_result_id: string;
  backend: 'mace' | 'surrogate';
  rationale: string;
}

export interface AgentRejection {
  turn: number;
  tool: string;
  param: string;
  value: unknown;
  allowed: string;
  message: string;
}

export interface AgentToolLogEntry {
  turn: number;
  tool: string;
  arguments: Record<string, unknown>;
  status: 'ok' | 'rejected' | 'budget' | 'error' | 'cancelled';
  result: unknown;
  duration_s: number;
}

export interface AgentBackendInfo {
  backend: 'mace' | 'surrogate';
  description: string;
  device?: string;
  gpu?: string | null;
  fallback_reason?: string | null;
}

export interface AgentBudget {
  max_rois_simulated: number;
  rois_simulated: number;
  rois_remaining: number;
  max_sims_per_roi: number;
  max_atoms_per_structure: number;
  simulations_run: number;
}

export interface AgentIntegrity {
  records: number;
  chain_ok: boolean;
  head_hash: string;
  unmatched_numeric_claims: number;
  claim_check_status: 'ok' | 'numeric_claim_mismatch';
  rejected_parameter_calls: number;
}

export interface AgenticRunState {
  runId: string | null;
  frameIdx: number;
  status: 'idle' | 'running' | 'complete' | 'error' | 'cancelled';
  statusMessage: string;
  error?: string;
  backend?: AgentBackendInfo;
  budget?: AgentBudget;
  rois: Record<string, AgentRoi>;
  structures: Record<string, AgentStructure>;
  ledger: AgentLedgerRecord[];
  findings: AgentFinding[];
  cutoffs: AgentCutoff[];
  rejections: AgentRejection[];
  turns: { turn: number; assistant_text: string[]; calls: { tool: string; arguments: Record<string, unknown> }[] }[];
  toolLog: AgentToolLogEntry[];
  integrity?: AgentIntegrity;
  finalSummary?: string;
  reportJsonUrl?: string;
  reportHtmlUrl?: string;
  simProgress?: string;
}

export interface AgentRunRecord {
  runId: string;
  frameIdx: number;
  anchorSiIdx: number;
  boxId?: string;
  provider: AgentRunProviderId;
  model: string;
  startedAtIso: string;
  completedAtIso?: string;
  status: 'running' | 'complete' | 'error';
  errorMessage?: string;
  turns: AgentTraceTurn[];
  committedCutoffs: AgentCommittedCutoff[];
  finalNarrative: string;
}

export type ComparisonVerdict = 'pass' | 'fail' | 'info' | 'not_a_test';

export type ComparisonGroup =
  | 'data'
  | 'inputs'
  | 'bond_length'
  | 'stiffness_ratio'
  | 'absolute_stiffness'
  | 'in_sample'
  | 'surrogate';

/**
 * One measured comparison between a number this app computes and an external reference
 * (MACE-MP-0 reference result, DFT literature, or the independently measured STEM interval).
 * `verdict` is decided by a fixed, stated tolerance; no score is derived from it.
 */
export interface ReferenceComparisonRow {
  id: string;
  group: ComparisonGroup;
  method: string;
  quantity: string;
  unit: string;
  value: number | null;
  reference: number | null;
  referenceLabel: string;
  referenceSource: string;
  maceValue: number | null;
  delta: number | null;
  tolerance: string;
  verdict: ComparisonVerdict;
  note: string;
}

export interface ReferenceComparisonResult {
  referenceModel: string;
  rows: ReferenceComparisonRow[];
  testedCount: number;
  passCount: number;
  failCount: number;
  reviewedSiteCount: number;
}

export interface HistogramBin {
  center: number;
  value: number;
}

export interface MdAtom {
  id: number;
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  x0: number;
  y0: number;
  species: Species;
  fixed: boolean;
  defectRole: 'bulk' | 'Si@C3' | 'Si@C4';
  localEnergyEv: number;
  localStressMag: number;
}

export interface MdBond {
  i: number;
  j: number;
  type: 'C-C' | 'Si-C';
}

export interface MdAngleTriplet {
  center: number;
  a: number;
  b: number;
  theta0Rad: number;
  kTheta: number;
}

export interface MdSimulationState {
  atoms: MdAtom[];
  bonds: MdBond[];
  angles: MdAngleTriplet[];
  step: number;
  timeFs: number;
  temperatureK: number;
  potentialEnergyEv: number;
  kineticEnergyEv: number;
  virialStressEvA2: number;
  boxWidthA: number;
  boxHeightA: number;
  ccHist: number[];
  sicHist: number[];
  angleHist: number[];
  sampleFrames: number;
  energyTrace: { timeFs: number; uPot: number; eKin: number; tempK: number }[];
  velHistory: { vx: Float64Array; vy: Float64Array }[];
  msdTrace: { lagFs: number; msdA2: number }[];
  vacfTrace: { lagFs: number; vacf: number }[];
  vdosSpectrum: { freqThz: number; intensity: number }[];
  diffusivityA2PerPs: number;
  lindemannIndex: number;
}

export interface ValidationCheckItem {
  id: string;
  title: string;
  category: string;
  status: 'pass' | 'caution' | 'fail';
  metricLabel: string;
  observed: string;
  reference: string;
  detail: string;
}

export interface FrameSplitMetrics {
  trainFrames: string;
  testFrames: string;
  trainCcR0: number;
  testCcR0: number;
  trainSicR0: number;
  testSicR0: number;
  trainSicK: number;
  testSicK: number;
  deltaR0A: number;
  deltaKPercent: number;
  grCorrelationR2: number;
}

export interface ValidationSuiteResult {
  checks: ValidationCheckItem[];
  frameSplit: FrameSplitMetrics;
  mdComparison: {
    expCcGr: HistogramBin[];
    simCcGr: HistogramBin[];
    expSicGr: HistogramBin[];
    simSicGr: HistogramBin[];
    expAngles: HistogramBin[];
    simAngles: HistogramBin[];
    ccPeakErrA: number;
    sicPeakErrA: number;
    grOverlapScore: number;
  };
  literatureRows: {
    source: string;
    method: string;
    ccR0: string;
    sic3R0: string;
    sic4R0: string;
    stiffnessRatio: string;
    notes: string;
  }[];
}

export interface LlmTunedPriors {
  ccDeEv: number;
  sic3DeEv: number;
  sic4DeEv: number;
  sisiDeEv: number;
  reasoningSummary: string;
  appliedAtIso: string;
}

export interface AnalysisConfig {
  cutoffStrategy: CutoffStrategy;
  rCutSicA: number;
  rCutCcA: number;
  rCutSisiA: number;
  cutoffSwitchDA: number;
  excludeEdgeAtoms: boolean;
  refCcStiffnessEvA2: number;
  locNoiseSigmaA: number;
  applySi3BucklingCorrection: boolean;
  si3BucklingDzA: number;
  llmPriors?: LlmTunedPriors;
}

export interface FullAnalysisResult {
  config: AnalysisConfig;
  effectiveRCutCcA: number;
  effectiveRCutSicA: number;
  effectiveRCutSisiA: number;
  calibration: CalibrationResult;
  frameGraphs: FrameGraph[];
  kbtEffEv: number;
  tEffK: number;
  ccPmf: PmfFitResult;
  sicAllPmf: PmfFitResult;
  sic3Pmf: PmfFitResult;
  sic4Pmf: PmfFitResult;
  sisiPmf: PmfFitResult;
  scoreMatching: ScoreMatchingResult;
  neuralPotential: NeuralPotentialResult;
  bondOrder: BondOrderBenchmarkResult;
  siDynamics: SiDynamicsResult;
  validation: ValidationSuiteResult;
  summaryCounts: {
    frames: number;
    totalC: number;
    totalSi: number;
    totalBulkC: number;
    totalSiNbrC: number;
    totalEdgeC: number;
    meanCPerFrame: number;
    meanSiPerFrame: number;
    edgeMaskedPct: number;
    si3Count: number;
    si4Count: number;
    siOtherCount: number;
    siSiPairCount: number;
  };
}
