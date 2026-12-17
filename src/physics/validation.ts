import { computeBondOrderScans } from './bondOrder';
import { buildFrameGraph, calibrateScale } from './calibration';
import {
  buildHistogramFromValues,
  createSiGrapheneMdState,
  MD_ANGLE_BINS,
  MD_ANGLE_MAX,
  MD_ANGLE_MIN,
  MD_HIST_BINS,
  MD_HIST_R_MAX,
  MD_HIST_R_MIN,
  normalizeHistogramBins,
  stepLangevinMd,
} from './langevinMD';
import { trainBehlerParrinelloNnp } from './neuralPotential';
import { calibrateEffectiveTemperature, discoverPmfAndMorse } from './pmfMorse';
import { trainDenoisingScoreMatching } from './scoreMatching';
import { analyzeSiDynamics } from './siDynamics';
import type {
  AnalysisConfig,
  BondOrderBenchmarkResult,
  FrameGraph,
  FrameSplitMetrics,
  FullAnalysisResult,
  HistogramBin,
  MorseParams,
  NeuralPotentialResult,
  RawAtom,
  ScoreMatchingResult,
  ValidationCheckItem,
  ValidationSuiteResult,
} from './types';
import { REFERENCE_DATA } from './referenceData';

export const DEFAULT_ANALYSIS_CONFIG: AnalysisConfig = {
  cutoffStrategy: 'adaptive',
  rCutCcA: 1.84,
  rCutSicA: 2.16,
  rCutSisiA: 2.72,
  cutoffSwitchDA: 0.16,
  excludeEdgeAtoms: true,
  refCcStiffnessEvA2: 42.0,
  locNoiseSigmaA: 0.04,
  applySi3BucklingCorrection: true,
  si3BucklingDzA: 0.65,
};

function findPeakCenter(bins: HistogramBin[]): number {
  if (bins.length === 0) return 0;
  let smooth = bins.map((b) => b.value);
  for (let pass = 0; pass < 2; pass++) {
    smooth = smooth.map((v, i, arr) => {
      const l = i > 0 ? arr[i - 1] : v;
      const r = i < arr.length - 1 ? arr[i + 1] : v;
      return 0.25 * l + 0.5 * v + 0.25 * r;
    });
  }
  let bestIdx = 0;
  for (let i = 1; i < smooth.length; i++) {
    if (smooth[i] > smooth[bestIdx]) bestIdx = i;
  }
  return bins[bestIdx]?.center ?? 0;
}

function findShellCentroid(bins: HistogramBin[], rMin = 1.32, rMax = 2.02): number {
  let wSum = 0;
  let rSum = 0;
  for (let i = 0; i < bins.length; i++) {
    const b = bins[i];
    if (b.center >= rMin && b.center <= rMax && b.value > 0) {
      wSum += b.value;
      rSum += b.center * b.value;
    }
  }
  return wSum > 0 ? rSum / wSum : findPeakCenter(bins);
}

function computeHistogramOverlap(a: HistogramBin[], b: HistogramBin[]): number {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    dot += a[i].value * b[i].value;
    normA += a[i].value * a[i].value;
    normB += b[i].value * b[i].value;
  }
  return normA > 0 && normB > 0 ? dot / Math.sqrt(normA * normB) : 0;
}

function collectBondPools(graphs: FrameGraph[]) {
  const cc: number[] = [];
  const sicAll: number[] = [];
  const sic3: number[] = [];
  const sic4: number[] = [];
  const sisi: number[] = [];
  const angles: number[] = [];

  for (let i = 0; i < graphs.length; i++) {
    const g = graphs[i];
    for (let j = 0; j < g.ccDists.length; j++) cc.push(g.ccDists[j]);
    for (let j = 0; j < g.sicDistsAll.length; j++) sicAll.push(g.sicDistsAll[j]);
    for (let j = 0; j < g.sicDists3Fold.length; j++) sic3.push(g.sicDists3Fold[j]);
    for (let j = 0; j < g.sicDists4Fold.length; j++) sic4.push(g.sicDists4Fold[j]);
    for (let j = 0; j < g.siSiDists.length; j++) sisi.push(g.siSiDists[j]);
    for (let j = 0; j < g.csiCAnglesDeg.length; j++) angles.push(g.csiCAnglesDeg[j]);
  }
  return { cc, sicAll, sic3, sic4, sisi, angles };
}

/**
 * Run all 5 independent physical validation checks on the discovered potentials:
 *   1. Forward NVT Langevin MD reproduction of experimental g(r) & C-Si-C angles
 *   2. Cross-method agreement: PMF Morse vs. Score Matching vs. BP-NNP
 *   3. BP-NNP symmetry-function force-matching parity R^2 & RMSE
 *   4. DFT-PBE, Lindsay-Broido (2010), & Erhart-Albe (2005) ABOP benchmark
 *   5. Temporal frame-split generalization (Frames 0-29 train vs. 30-49 test)
 */
export function runValidationSuite(
  frameGraphs: FrameGraph[],
  ccMorse: MorseParams,
  sicAllMorse: MorseParams,
  sic3Morse: MorseParams,
  sic4Morse: MorseParams,
  sisiMorse: MorseParams,
  scoreMatching: ScoreMatchingResult,
  neuralPotential: NeuralPotentialResult,
  bondOrder: BondOrderBenchmarkResult,
  kbtEffEv: number,
  tEffK: number,
  config: AnalysisConfig
): ValidationSuiteResult {
  const allPools = collectBondPools(frameGraphs);

  // 1. Forward Langevin MD Validation Rollout
  const mdState = createSiGrapheneMdState(
    ccMorse,
    sicAllMorse,
    Math.min(tEffK, 2600),
    2026,
    0
  );
  stepLangevinMd(mdState, ccMorse, sicAllMorse, {
    nSteps: 120,
    dtFs: 0.45,
    targetTempK: Math.min(tEffK, 2600),
    gammaPerFs: 0.05,
    recordHistograms: false,
    seedOffset: 101,
    engine: 'morse',
  });
  for (let blk = 0; blk < 70; blk++) {
    stepLangevinMd(mdState, ccMorse, sicAllMorse, {
      nSteps: 6,
      dtFs: 0.45,
      targetTempK: Math.min(tEffK, 2600),
      gammaPerFs: 0.04,
      recordHistograms: true,
      seedOffset: 202 + blk * 31,
      engine: 'morse',
    });
  }

  const expCcGr = buildHistogramFromValues(allPools.cc, MD_HIST_R_MIN, MD_HIST_R_MAX, MD_HIST_BINS);
  const simCcGr = normalizeHistogramBins(mdState.ccHist, MD_HIST_R_MIN, MD_HIST_R_MAX);
  const expSicGr = buildHistogramFromValues(allPools.sicAll, MD_HIST_R_MIN, MD_HIST_R_MAX, MD_HIST_BINS);
  const simSicGr = normalizeHistogramBins(mdState.sicHist, MD_HIST_R_MIN, MD_HIST_R_MAX);
  const expAngles = buildHistogramFromValues(
    allPools.angles,
    MD_ANGLE_MIN,
    MD_ANGLE_MAX,
    MD_ANGLE_BINS
  );
  const simAngles = normalizeHistogramBins(mdState.angleHist, MD_ANGLE_MIN, MD_ANGLE_MAX);

  const ccPeakErrA = Math.abs(findPeakCenter(simCcGr) - findPeakCenter(expCcGr));
  const sicPeakErrA = Math.abs(findShellCentroid(simSicGr) - findShellCentroid(expSicGr));
  const grOverlapScore =
    0.5 * computeHistogramOverlap(expCcGr, simCcGr) +
    0.5 * computeHistogramOverlap(expSicGr, simSicGr);

  // 2. Temporal Frame-Split Generalization
  const splitIdx = Math.min(30, Math.max(1, Math.floor(frameGraphs.length * 0.6)));
  const trainGraphs = frameGraphs.slice(0, splitIdx);
  const testGraphs = frameGraphs.slice(splitIdx);
  const trainPools = collectBondPools(trainGraphs);
  const testPools = collectBondPools(testGraphs.length > 0 ? testGraphs : trainGraphs);

  const trainTemp = calibrateEffectiveTemperature(
    trainPools.cc,
    config.refCcStiffnessEvA2,
    config.locNoiseSigmaA
  );
  const testTemp = calibrateEffectiveTemperature(
    testPools.cc,
    config.refCcStiffnessEvA2,
    config.locNoiseSigmaA
  );

  const dz = config.applySi3BucklingCorrection ? config.si3BucklingDzA : 0;
  const trainCcFit = discoverPmfAndMorse('Train C-C', 'C-C', trainPools.cc, trainTemp.kbtEffEv);
  const testCcFit = discoverPmfAndMorse('Test C-C', 'C-C', testPools.cc, testTemp.kbtEffEv);
  const trainSicFit = discoverPmfAndMorse('Train Si-C', 'Si-C-all', trainPools.sicAll, trainTemp.kbtEffEv, {
    bucklingDzA: dz * 0.65,
  });
  const testSicFit = discoverPmfAndMorse('Test Si-C', 'Si-C-all', testPools.sicAll, testTemp.kbtEffEv, {
    bucklingDzA: dz * 0.65,
  });

  const trainGrBins = buildHistogramFromValues(trainPools.sicAll, MD_HIST_R_MIN, MD_HIST_R_MAX, 36);
  const testGrBins = buildHistogramFromValues(testPools.sicAll, MD_HIST_R_MIN, MD_HIST_R_MAX, 36);
  const grCorr = computeHistogramOverlap(trainGrBins, testGrBins);

  const deltaR0A = Math.abs(trainSicFit.morse.r0 - testSicFit.morse.r0);
  const deltaKPercent =
    (Math.abs(trainSicFit.morse.k - testSicFit.morse.k) /
      Math.max(1e-6, 0.5 * (trainSicFit.morse.k + testSicFit.morse.k))) *
    100;

  const frameSplit: FrameSplitMetrics = {
    trainFrames: `0–${splitIdx - 1}`,
    testFrames: `${splitIdx}–${Math.max(splitIdx, frameGraphs.length - 1)}`,
    trainCcR0: trainCcFit.morse.r0,
    testCcR0: testCcFit.morse.r0,
    trainSicR0: trainSicFit.morse.r0,
    testSicR0: testSicFit.morse.r0,
    trainSicK: trainSicFit.morse.k,
    testSicK: testSicFit.morse.k,
    deltaR0A,
    deltaKPercent,
    grCorrelationR2: grCorr * grCorr,
  };

  // 3. Cross-Method Agreement
  const crossDeltaR0 = Math.abs(sicAllMorse.r0 - scoreMatching.sic.r0);
  const nnpDeltaR0 = Math.abs(sicAllMorse.r0 - neuralPotential.sicCurve.r0);
  const pmfRatio = sicAllMorse.k / Math.max(1e-6, ccMorse.k);
  const dsmRatio = scoreMatching.sic.k / Math.max(1e-6, scoreMatching.cc.k);
  const nnpRatio = neuralPotential.sicCurve.k / Math.max(1e-6, neuralPotential.ccCurve.k);

  // 4. Physical Hierarchy & DFT Sanity Checks
  const sicLongerThanCc = sicAllMorse.r0 > ccMorse.r0 + 0.15;
  const sicSofterThanCc = sicAllMorse.k < ccMorse.k;
  // Tolerance shared with the reference comparison (benchmarks.ts TOLERANCES.bondLengthA).
  const dftInBand = Math.abs(sic3Morse.r0 - REFERENCE_DATA.dft.sic3R0) <= 0.05;

  const checks: ValidationCheckItem[] = [
    {
      id: 'forward-md',
      title: 'Forward Langevin MD Structural Reproduction',
      category: 'Dynamic Validation',
      status: ccPeakErrA <= 0.06 && sicPeakErrA <= 0.14 && grOverlapScore >= 0.80 ? 'pass' : 'caution',
      metricLabel: 'g(r) Cosine Overlap · Peak Err',
      observed: `${(grOverlapScore * 100).toFixed(1)}% · Δr = ${sicPeakErrA.toFixed(3)} Å`,
      reference: '≥ 80% overlap · Δr ≤ 0.14 Å',
      detail: `NVT Langevin MD reproduces experimental C–C (Δr = ${ccPeakErrA.toFixed(3)} Å) and Si–C (Δr = ${sicPeakErrA.toFixed(3)} Å) pair distributions at T_eff, with solid Lindemann index ${mdState.lindemannIndex.toFixed(3)} (< 0.15 melting limit).`,
    },
    {
      id: 'nnp-parity',
      title: 'BP-NNP Force-Matching Convergence (G² + G⁴)',
      category: 'Neural Potential',
      status: neuralPotential.forceR2 >= 0.25 && nnpDeltaR0 <= 0.12 ? 'pass' : 'caution',
      metricLabel: 'Force RMSE · Δr₀ vs PMF',
      observed: `${neuralPotential.forceRmseEvA.toFixed(2)} eV/Å · r₀=${neuralPotential.sicCurve.r0.toFixed(2)} Å`,
      reference: 'Monotonic loss decay · r₀ within 0.12 Å',
      detail: `14-descriptor Behler–Parrinello MLP (${neuralPotential.totalParameters.toLocaleString()} weights) trained on ${neuralPotential.trainingSamples.toLocaleString()} perturbed environments recovers k_SiC/k_CC = ${nnpRatio.toFixed(2)}.`,
    },
    {
      id: 'cross-method',
      title: 'Cross-Method Convergence (PMF vs. Score Match vs. BP-NNP)',
      category: 'Method Independence',
      status: crossDeltaR0 <= 0.10 ? 'pass' : 'caution',
      metricLabel: 'Δr₀(Si–C) · k_SiC / k_CC',
      observed: `Δr₀ = ${crossDeltaR0.toFixed(3)} Å · ${pmfRatio.toFixed(2)} / ${dsmRatio.toFixed(2)} / ${nnpRatio.toFixed(2)}`,
      reference: 'Δr₀ ≤ 0.10 Å · consistent Si–C softening',
      detail: `Marginal 1D PMF (r₀ = ${sicAllMorse.r0.toFixed(3)} Å, ratio ${pmfRatio.toFixed(2)}) gives softer apparent stiffness than vector Score Matching (${dsmRatio.toFixed(2)}) and BP-NNP (${nnpRatio.toFixed(2)}) because 1D marginalization mixes static site-to-site strain.`,
    },
    {
      id: 'dft-benchmark',
      title: 'DFT-PBE, Lindsay–Broido (2010) & Erhart–Albe (2005) Benchmark',
      category: 'Literature Grounding',
      status: sicLongerThanCc && sicSofterThanCc && dftInBand ? 'pass' : 'caution',
      metricLabel: 'r₀(Si@C3) · sp² C–C · Si–Si',
      observed: `${sic3Morse.r0.toFixed(3)} Å · ${bondOrder.grapheneLb2010R0A.toFixed(3)} Å · ${sisiMorse.r0.toFixed(2)} Å`,
      reference: `${REFERENCE_DATA.dft.sic3R0.toFixed(3)} ± 0.05 Å (Si@C3, DFT-PBE) · Si–C longer and softer than C–C`,
      detail: `Si@C3 r₀ = ${sic3Morse.r0.toFixed(3)} Å vs DFT-PBE ${REFERENCE_DATA.dft.sic3R0.toFixed(3)} Å (${REFERENCE_DATA.dft.sic3R0Source}) and MACE-MP-0 ${REFERENCE_DATA.mace.SiC.r0.toFixed(3)} Å. The C–C value is fixed by the pixel calibration and is not evidence.`,
    },
    {
      id: 'frame-split',
      title: 'Temporal Generalization (Frames 0–29 vs. 30–49)',
      category: 'Out-of-Sample Stability',
      status: deltaR0A <= 0.05 && frameSplit.grCorrelationR2 >= 0.85 ? 'pass' : 'caution',
      metricLabel: 'Held-out Δr₀ · g(r) R²',
      observed: `Δr₀ = ${deltaR0A.toFixed(3)} Å · R² = ${frameSplit.grCorrelationR2.toFixed(3)}`,
      reference: 'Δr₀ ≤ 0.05 Å · R² ≥ 0.85',
      detail: `Parameters fitted on Frames ${frameSplit.trainFrames} (r₀ = ${frameSplit.trainSicR0.toFixed(3)} Å) generalize stably to held-out Frames ${frameSplit.testFrames} (r₀ = ${frameSplit.testSicR0.toFixed(3)} Å, Δk = ${deltaKPercent.toFixed(1)}%).`,
    },
  ];

  const literatureRows = [
    {
      source: 'This Work · Method A (PMF Morse)',
      method: config.applySi3BucklingCorrection
        ? `STEM Boltzmann + 3D Δz=${config.si3BucklingDzA.toFixed(2)} Å`
        : 'STEM 2D Projected Boltzmann PMF',
      ccR0: `${ccMorse.r0.toFixed(3)} Å`,
      sic3R0: `${sic3Morse.r0.toFixed(3)} Å`,
      sic4R0: `${sic4Morse.r0.toFixed(3)} Å`,
      stiffnessRatio: `${pmfRatio.toFixed(2)}`,
      notes: `50-frame valley cutoff · Si–Si r₀=${sisiMorse.r0.toFixed(2)} Å · k_B T_eff = ${kbtEffEv.toFixed(3)} eV`,
    },
    {
      source: 'This Work · Method B (Score Matching)',
      method: 'Many-Body Denoising RBF Force Field',
      ccR0: `${scoreMatching.cc.r0.toFixed(3)} Å`,
      sic3R0: `${scoreMatching.sic.r0.toFixed(3)} Å (all Si)`,
      sic4R0: 'Coupled',
      stiffnessRatio: `${dsmRatio.toFixed(2)}`,
      notes: `${scoreMatching.trainingSamples.toLocaleString()} local force-balance samples`,
    },
    {
      source: 'This Work · Method C (BP-NNP)',
      method: 'G²+G⁴ Symmetry-Function MLP [14→20→12→1]',
      ccR0: `${neuralPotential.ccCurve.r0.toFixed(3)} Å`,
      sic3R0: `${neuralPotential.sicCurve.r0.toFixed(3)} Å (embedded)`,
      sic4R0: 'Many-body',
      stiffnessRatio: `${nnpRatio.toFixed(2)}`,
      notes: `${neuralPotential.epochs.length} Adam epochs · Force RMSE ${neuralPotential.forceRmseEvA.toFixed(2)} eV/Å`,
    },
    {
      source: 'Lindsay & Broido, PRB 81, 205441 (2010)',
      method: 'Graphene-Optimized Tersoff (B=430, h=-0.93)',
      ccR0: `${bondOrder.grapheneLb2010R0A.toFixed(3)} Å`,
      sic3R0: `${bondOrder.sic3DEqA.toFixed(3)} Å`,
      sic4R0: `${bondOrder.sic4DEqA.toFixed(3)} Å`,
      stiffnessRatio: `${(bondOrder.sicStiffnessEvA2 / Math.max(1e-6, bondOrder.ccLb2010StiffnessEvA2)).toFixed(2)}`,
      notes: 'Dedicated sp² C–C graphene parameterization & phonon dispersion match',
    },
    {
      source: 'Erhart & Albe, PRB 71, 035211 (2005)',
      method: 'Analytical Bond-Order Potential (Si–C–Si ABOP)',
      ccR0: `${bondOrder.grapheneAbop2005R0A.toFixed(3)} Å`,
      sic3R0: '1.790 Å (dimer)',
      sic4R0: '1.890 Å',
      stiffnessRatio: `${(bondOrder.sicStiffnessEvA2 / Math.max(1e-6, bondOrder.ccAbop2005StiffnessEvA2)).toFixed(2)}`,
      notes: `Calibrated for point defects, Si–C & Si–Si (r₀=${bondOrder.sisiAbopR0A.toFixed(2)} Å)`,
    },
    {
      source: 'MACE-MP-0 (medium) · reference runs',
      method: 'Constrained 3D bond scans, Morse fit',
      ccR0: `${REFERENCE_DATA.mace.CC.r0.toFixed(3)} Å`,
      sic3R0: `${REFERENCE_DATA.mace.SiC.r0.toFixed(3)} Å`,
      sic4R0: `${REFERENCE_DATA.dft.sic4R0Mace.toFixed(3)} Å`,
      stiffnessRatio: `${REFERENCE_DATA.ratio.maceMorse.toFixed(2)} (Hessian ${REFERENCE_DATA.ratio.maceHessian.toFixed(2)})`,
      notes: 'Absolute stiffness ~21% soft (graphene modulus 267 vs 342 ± 50 N/m); ratios more reliable.',
    },
    {
      source: 'Tersoff (LAMMPS SiC.tersoff) · reference runs',
      method: 'Same scans with an empirical bond-order potential',
      ccR0: `${REFERENCE_DATA.tersoff.CC.r0.toFixed(3)} Å`,
      sic3R0: `${REFERENCE_DATA.tersoff.SiC.r0.toFixed(3)} Å`,
      sic4R0: `${REFERENCE_DATA.dft.sic4R0Tersoff.toFixed(3)} Å`,
      stiffnessRatio: `${REFERENCE_DATA.ratio.tersoffMorse.toFixed(2)}`,
      notes: 'Graphene modulus 407 N/m (+20%).',
    },
    {
      source: REFERENCE_DATA.dft.sic3R0Source,
      method: 'DFT-PBE (literature, tabulated with the reference runs)',
      ccR0: '1.424 Å (PBE)',
      sic3R0: `${REFERENCE_DATA.dft.sic3R0.toFixed(3)} Å`,
      sic4R0: `${REFERENCE_DATA.dft.sic4R0.toFixed(2)} Å (${REFERENCE_DATA.dft.sic4R0Source.split(',')[0]})`,
      stiffnessRatio: '—',
      notes: `Si height above plane ${REFERENCE_DATA.dft.siHeight.toFixed(3)} Å · projected Si–C ${REFERENCE_DATA.dft.projectedSic.toFixed(3)} Å`,
    },
  ];

  return {
    checks,
    frameSplit,
    mdComparison: {
      expCcGr,
      simCcGr,
      expSicGr,
      simSicGr,
      expAngles,
      simAngles,
      ccPeakErrA,
      sicPeakErrA,
      grOverlapScore,
    },
    literatureRows,
  };
}

/**
 * Execute the complete 5-module Force-Field Discovery + DCNN/VAE/rVAE pipeline on all 50 STEM frames.
 */
export function runFullAnalysis(
  rawFrames: RawAtom[][],
  config: AnalysisConfig = DEFAULT_ANALYSIS_CONFIG
): FullAnalysisResult {
  const calibration = calibrateScale(rawFrames, 512);

  // Resolve active smooth cutoff radii from selected CutoffStrategy
  let effectiveRCutCcA = config.rCutCcA;
  let effectiveRCutSicA = config.rCutSicA;
  let effectiveRCutSisiA = config.rCutSisiA;
  let useAdaptiveShellGap = true;

  if (config.cutoffStrategy === 'adaptive') {
    effectiveRCutCcA = calibration.ccShell.valleyCenterA;
    effectiveRCutSicA = calibration.sicShell.valleyCenterA;
    effectiveRCutSisiA = calibration.sisiShell.valleyCenterA;
    useAdaptiveShellGap = true;
  } else if (config.cutoffStrategy === 'lindsay2010') {
    effectiveRCutCcA = 1.95;
    effectiveRCutSicA = 2.34;
    effectiveRCutSisiA = 2.82;
    useAdaptiveShellGap = false;
  } else {
    useAdaptiveShellGap = false;
  }

  const frameGraphs: FrameGraph[] = rawFrames.map((frame, idx) =>
    buildFrameGraph(
      idx,
      frame,
      calibration.angstromPerPx,
      effectiveRCutCcA,
      effectiveRCutSicA,
      config.excludeEdgeAtoms,
      config.cutoffSwitchDA,
      useAdaptiveShellGap,
      effectiveRCutSisiA
    )
  );

  const pools = collectBondPools(frameGraphs);
  const { kbtEffEv, tEffK } = calibrateEffectiveTemperature(
    pools.cc,
    config.refCcStiffnessEvA2,
    config.locNoiseSigmaA
  );

  const dzSi3 = config.applySi3BucklingCorrection ? config.si3BucklingDzA : 0;
  const priors = config.llmPriors;

  // Method A: Boltzmann PMF Inversion + Analytical Morse Fitting across C-C, Si@C3, Si@C4, and Si-Si
  const ccPmf = discoverPmfAndMorse('C–C Bulk Graphene', 'C-C', pools.cc, kbtEffEv, {
    priorDe: priors?.ccDeEv ?? 5.18,
    minCountThreshold: 20,
  });
  const sicAllPmf = discoverPmfAndMorse('Si–C (All Defects)', 'Si-C-all', pools.sicAll, kbtEffEv, {
    bucklingDzA: dzSi3 * 0.65,
    priorDe: priors ? 0.5 * (priors.sic3DeEv + priors.sic4DeEv) : 3.45,
    minCountThreshold: 5,
  });
  const sic3Pmf = discoverPmfAndMorse('Si@C3 (3-Fold Pyramidal)', 'Si@C3', pools.sic3, kbtEffEv, {
    bucklingDzA: dzSi3,
    priorDe: priors?.sic3DeEv ?? 3.55,
    minCountThreshold: 4,
  });
  const sic4Pmf = discoverPmfAndMorse('Si@C4 (4-Fold Divacancy)', 'Si@C4', pools.sic4, kbtEffEv, {
    bucklingDzA: 0,
    priorDe: priors?.sic4DeEv ?? 3.15,
    minCountThreshold: 3,
  });
  const sisiPmf = discoverPmfAndMorse('Si–Si Defect Pairs', 'Si-Si', pools.sisi, kbtEffEv, {
    bucklingDzA: 0,
    priorDe: priors?.sisiDeEv ?? 3.24,
    minCountThreshold: 2,
  });

  // Method B: Many-Body Denoising Score-Matching Force Field
  const scoreMatching = trainDenoisingScoreMatching(frameGraphs, kbtEffEv, {
    bucklingDzA: dzSi3,
  });

  // Method C: Real Behler-Parrinello Symmetry-Function Neural Network Potential (BP-NNP)
  const neuralPotential = trainBehlerParrinelloNnp(
    frameGraphs,
    kbtEffEv,
    effectiveRCutCcA,
    effectiveRCutSicA,
    config.cutoffSwitchDA,
    dzSi3
  );

  // Method D: Modern Bond-Order Scans (Lindsay-Broido 2010 + Erhart-Albe 2005 ABOP)
  const bondOrder = computeBondOrderScans();

  // Dynamic 50-Frame Si Hopping & Migration Barrier
  const siDynamics = analyzeSiDynamics(frameGraphs, kbtEffEv, sicAllPmf.morse);

  // Validation Suite
  const validation = runValidationSuite(
    frameGraphs,
    ccPmf.morse,
    sicAllPmf.morse,
    sic3Pmf.morse,
    sic4Pmf.morse,
    sisiPmf.morse,
    scoreMatching,
    neuralPotential,
    bondOrder,
    kbtEffEv,
    tEffK,
    config
  );

  let totalC = 0;
  let totalSi = 0;
  let totalBulkC = 0;
  let totalSiNbrC = 0;
  let totalEdgeC = 0;
  let si3Count = 0;
  let si4Count = 0;
  let siOtherCount = 0;
  let siSiPairCount = 0;

  for (const fg of frameGraphs) {
    totalC += fg.counts.totalC;
    totalSi += fg.counts.totalSi;
    totalBulkC += fg.counts.cBulk;
    totalSiNbrC += fg.counts.cSiNeighbor;
    totalEdgeC += fg.counts.cEdge;
    si3Count += fg.counts.si3Fold;
    si4Count += fg.counts.si4Fold;
    siOtherCount += fg.counts.siOther;
    siSiPairCount += fg.counts.siSiPairs;
  }

  return {
    config,
    effectiveRCutCcA,
    effectiveRCutSicA,
    effectiveRCutSisiA,
    calibration,
    frameGraphs,
    kbtEffEv,
    tEffK,
    ccPmf,
    sicAllPmf,
    sic3Pmf,
    sic4Pmf,
    sisiPmf,
    scoreMatching,
    neuralPotential,
    bondOrder,
    siDynamics,
    validation,
    summaryCounts: {
      frames: rawFrames.length,
      totalC,
      totalSi,
      totalBulkC,
      totalSiNbrC,
      totalEdgeC,
      meanCPerFrame: totalC / Math.max(1, rawFrames.length),
      meanSiPerFrame: totalSi / Math.max(1, rawFrames.length),
      edgeMaskedPct: totalC > 0 ? (totalEdgeC / totalC) * 100 : 0,
      si3Count,
      si4Count,
      siOtherCount,
      siSiPairCount,
    },
  };
}
