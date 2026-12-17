import type { MultiFrameOddityCatalog, SiOutlierSite } from './maceDefectEngine';
import type {
  AgentRunRecord,
  AgentSiteReview,
  BenchmarkComparisonResult,
  DefectBoundingBox,
  FullAnalysisResult,
} from './types';

function roundMorse(m: { r0: number; De: number; a: number; k: number; rSquared: number; rmseEv: number }) {
  return {
    r0_A: Number(m.r0.toFixed(4)),
    De_eV: Number(m.De.toFixed(3)),
    a_invA: Number(m.a.toFixed(3)),
    k_eV_A2: Number(m.k.toFixed(2)),
    rSquared: Number(m.rSquared.toFixed(4)),
    rmse_eV: Number(m.rmseEv.toFixed(4)),
  };
}

/**
 * Generate a structured JSON report containing all quantitative force-field parameters,
 * adaptive cutoffs (C-C, Si-C, Si-Si), BP-NNP metrics, Lindsay-Broido (2010) & Erhart-Albe (2005)
 * benchmarks, Si dynamics, and validation outcomes.
 */
export function buildJsonReport(result: FullAnalysisResult): string {
  const report = {
    challenge: '2.2 — Graphene Force-Field Discovery',
    dataset: {
      source: 'KalininGroup/2026_ML_for_Microscopy (3DStack13-1-exp.npy, 3DStack13-1-coord.npy)',
      reference: 'Valleti, Ziatdinov, Kalinin, Science Advances 7, eabd5084 (2021)',
      frames: result.summaryCounts.frames,
      totalCarbonAtoms: result.summaryCounts.totalC,
      totalSiliconAtoms: result.summaryCounts.totalSi,
      meanCarbonPerFrame: Number(result.summaryCounts.meanCPerFrame.toFixed(1)),
      meanSiliconPerFrame: Number(result.summaryCounts.meanSiPerFrame.toFixed(1)),
      si3FoldCount50Fr: result.summaryCounts.si3Count,
      si4FoldCount50Fr: result.summaryCounts.si4Count,
      siSiPairs50Fr: result.summaryCounts.siSiPairCount,
      edgeMaskedCarbonPct: Number(result.summaryCounts.edgeMaskedPct.toFixed(2)),
    },
    calibrationAndCutoffs: {
      cutoffStrategy: result.config.cutoffStrategy,
      effectiveRCutCcA: Number(result.effectiveRCutCcA.toFixed(3)),
      effectiveRCutSicA: Number(result.effectiveRCutSicA.toFixed(3)),
      effectiveRCutSisiA: Number(result.effectiveRCutSisiA.toFixed(3)),
      switchingWidthDA: Number(result.config.cutoffSwitchDA.toFixed(3)),
      detectedCcShellValleyA: Number(result.calibration.ccShell.valleyCenterA.toFixed(3)),
      detectedSicShellValleyA: Number(result.calibration.sicShell.valleyCenterA.toFixed(3)),
      detectedSisiShellValleyA: Number(result.calibration.sisiShell.valleyCenterA.toFixed(3)),
      peakCcPixels: Number(result.calibration.peakCcPx.toFixed(4)),
      secondToFirstRatio: Number(result.calibration.secondToFirstRatio.toFixed(4)),
      angstromPerPixel: Number(result.calibration.angstromPerPx.toFixed(5)),
      fieldOfViewNm: Number(result.calibration.fovNm.toFixed(3)),
      effectiveEnergyKbtEv: Number(result.kbtEffEv.toFixed(4)),
      effectiveTempK: Math.round(result.tEffK),
    },
    morsePotentials: {
      formula_U: 'U(r) = De * (1 - exp(-a * (r - r0)))^2 - De  [eV]',
      formula_F: 'F(r) = -dU/dr = -2 * a * De * (1 - exp(-a * (r - r0))) * exp(-a * (r - r0))  [eV/A]',
      bucklingCorrectionApplied: result.config.applySi3BucklingCorrection,
      si3BucklingDzA: result.config.si3BucklingDzA,
      C_C: roundMorse(result.ccPmf.morse),
      Si_C_all: roundMorse(result.sicAllPmf.morse),
      Si_C_3fold: roundMorse(result.sic3Pmf.morse),
      Si_C_4fold: roundMorse(result.sic4Pmf.morse),
      Si_Si: roundMorse(result.sisiPmf.morse),
    },
    neuralPotentialBPNNP: {
      architecture: result.neuralPotential.architectureLabel,
      symmetryDescriptors: result.neuralPotential.symmetryDescCount,
      totalParameters: result.neuralPotential.totalParameters,
      trainingSamples: result.neuralPotential.trainingSamples,
      forceR2: Number(result.neuralPotential.forceR2.toFixed(4)),
      forceRmseEvA: Number(result.neuralPotential.forceRmseEvA.toFixed(4)),
      embeddedCcR0A: Number(result.neuralPotential.ccCurve.r0.toFixed(4)),
      embeddedCcStiffnessEvA2: Number(result.neuralPotential.ccCurve.k.toFixed(2)),
      embeddedSicR0A: Number(result.neuralPotential.sicCurve.r0.toFixed(4)),
      embeddedSicStiffnessEvA2: Number(result.neuralPotential.sicCurve.k.toFixed(2)),
    },
    bondOrderLiteratureModels: {
      citation: result.bondOrder.citation,
      lindsayBroido2010GrapheneR0A: Number(result.bondOrder.grapheneLb2010R0A.toFixed(4)),
      lindsayBroido2010GrapheneEcohEv: Number(result.bondOrder.grapheneLb2010EcohEv.toFixed(3)),
      erhartAlbe2005GrapheneR0A: Number(result.bondOrder.grapheneAbop2005R0A.toFixed(4)),
      erhartAlbe2005SisiR0A: Number(result.bondOrder.sisiAbopR0A.toFixed(4)),
      sic3DEqA: Number(result.bondOrder.sic3DEqA.toFixed(4)),
      sic4DEqA: Number(result.bondOrder.sic4DEqA.toFixed(4)),
      summaryNote: result.bondOrder.summaryNote,
    },
    scoreMatchingForceField: {
      noiseSigmaA: result.scoreMatching.noiseSigmaA,
      rbfCount: result.scoreMatching.rbfCount,
      trainingSamples: result.scoreMatching.trainingSamples,
      C_C: {
        r0_A: Number(result.scoreMatching.cc.r0.toFixed(4)),
        k_eV_A2: Number(result.scoreMatching.cc.k.toFixed(2)),
      },
      Si_C: {
        r0_A: Number(result.scoreMatching.sic.r0.toFixed(4)),
        k_eV_A2: Number(result.scoreMatching.sic.k.toFixed(2)),
      },
    },
    siDynamics: {
      detectedJumps: result.siDynamics.jumps.length,
      trackedTrajectories: result.siDynamics.trajectories.length,
      hopRatePerSec: Number(result.siDynamics.hopRatePerSec.toExponential(3)),
      kramersBarrierEv: Number(result.siDynamics.kramersBarrierEv.toFixed(3)),
      morseBridgeBarrierEv: Number(result.siDynamics.morseBridgeBarrierEv.toFixed(3)),
    },
    validation: {
      frameSplit: result.validation.frameSplit,
      mdOverlapScore: Number(result.validation.mdComparison.grOverlapScore.toFixed(4)),
      checks: result.validation.checks.map((c) => ({
        id: c.id,
        title: c.title,
        status: c.status,
        observed: c.observed,
        reference: c.reference,
      })),
    },
  };

  return JSON.stringify(report, null, 2);
}

/**
 * Full Scientific Bundle JSON: analytical metrics + 50-frame Si oddity taxonomy +
 * user/agent bounding boxes + streaming LLM+MACE-MCP execution traces + comparative benchmarks.
 */
export function buildComprehensiveBundleJson(params: {
  analysis: FullAnalysisResult;
  catalog: MultiFrameOddityCatalog;
  boundingBoxes: DefectBoundingBox[];
  reviewedSites: Record<string, AgentSiteReview>;
  agentRuns: AgentRunRecord[];
  benchmarks: BenchmarkComparisonResult;
}): string {
  const base = JSON.parse(buildJsonReport(params.analysis)) as Record<string, unknown>;
  const bundle = {
    ...base,
    siEnvironmentCatalog: {
      totalSiSites: params.catalog.totalSiSites,
      totalOddities: params.catalog.totalOddities,
      classCounts: params.catalog.classCounts,
      sites: params.catalog.allSites,
    },
    boundingBoxes: params.boundingBoxes,
    llmMaceMcpWorkflow: {
      optionalOverlayEnabled: Object.keys(params.reviewedSites).length > 0,
      reviewedCount: Object.keys(params.reviewedSites).length,
      reviewedSites: Object.values(params.reviewedSites),
      executionRuns: params.agentRuns,
    },
    comparativeBenchmarks: params.benchmarks,
  };
  return JSON.stringify(bundle, null, 2);
}

/**
 * Export complete LLM + Atomic-MCP + MACE execution traces and bounding boxes.
 */
export function buildTracesJson(
  agentRuns: AgentRunRecord[],
  boundingBoxes: DefectBoundingBox[],
  reviewedSites: Record<string, AgentSiteReview>
): string {
  return JSON.stringify(
    {
      exportedAtIso: new Date().toISOString(),
      totalRuns: agentRuns.length,
      totalReviewedSites: Object.keys(reviewedSites).length,
      totalBoundingBoxes: boundingBoxes.length,
      boundingBoxes,
      reviewedSites: Object.values(reviewedSites),
      runs: agentRuns,
    },
    null,
    2
  );
}

function csvEscape(v: unknown): string {
  const s = String(v ?? '');
  if (/[",\n]/.test(s)) return `"${s.replace(/"/g, '""')}"`;
  return s;
}

/**
 * Export every unique Si site (across all 50 frames) plus any LLM+MACE-MCP review outcome as CSV.
 */
export function buildSiObjectsCsv(
  sites: SiOutlierSite[],
  reviewedSites: Record<string, AgentSiteReview>
): string {
  const header = [
    'key',
    'frame_idx',
    'anchor_si_idx',
    'env_class',
    'env_label',
    'is_oddity',
    'pore_adjacent',
    'c_coord_2_2A',
    'si_si_neighbors',
    'r_min_A',
    'r_max_A',
    'asymmetry_ratio',
    'x_A',
    'y_A',
    'box_xMin_A',
    'box_yMin_A',
    'box_xMax_A',
    'box_yMax_A',
    'llm_reviewed',
    'llm_provider',
    'llm_model',
    'mace_dz_A',
    'mace_rec_sic_cut_A',
    'covalent_3d',
    'strained_bridges',
    'broken_pore_gaps',
  ].join(',');

  const rows = sites.map((s) => {
    const rev = reviewedSites[s.key];
    return [
      s.key,
      s.frameIdx,
      s.anchorSiIdx,
      s.envClass,
      s.envLabel,
      s.isOddity,
      s.poreAdjacent,
      s.cCoord22,
      s.siSiNeighbors,
      s.rMinA.toFixed(3),
      s.rMaxA.toFixed(3),
      s.asymmetryRatio.toFixed(3),
      s.xA.toFixed(3),
      s.yA.toFixed(3),
      s.recommendedBox.xMinA.toFixed(2),
      s.recommendedBox.yMinA.toFixed(2),
      s.recommendedBox.xMaxA.toFixed(2),
      s.recommendedBox.yMaxA.toFixed(2),
      Boolean(rev),
      rev?.providerUsed ?? '',
      rev?.modelUsed ?? '',
      rev ? rev.anchorSiDzA.toFixed(3) : '',
      rev ? rev.recommendedSicCutA.toFixed(3) : '',
      rev ? rev.covalentBonds3d : '',
      rev ? rev.strainedBridges : '',
      rev ? rev.brokenPoreGaps : '',
    ]
      .map(csvEscape)
      .join(',');
  });

  return [header, ...rows].join('\n');
}

/**
 * Export user-drawn and agent-drawn ROI bounding boxes as CSV.
 */
export function buildBoundingBoxesCsv(boxes: DefectBoundingBox[]): string {
  const header = [
    'id',
    'frame_idx',
    'source',
    'label',
    'category',
    'x_min_A',
    'y_min_A',
    'x_max_A',
    'y_max_A',
    'anchor_si_idx',
    'c_count',
    'si_count',
    'si_indices',
    'rationale',
    'created_at_iso',
  ].join(',');

  const rows = boxes.map((b) =>
    [
      b.id,
      b.frameIdx,
      b.source,
      b.label,
      b.category,
      b.xMinA.toFixed(2),
      b.yMinA.toFixed(2),
      b.xMaxA.toFixed(2),
      b.yMaxA.toFixed(2),
      b.anchorSiIdx ?? '',
      b.cCount,
      b.siCount,
      b.siIndices.join(';'),
      b.rationale ?? '',
      b.createdAtIso,
    ]
      .map(csvEscape)
      .join(',')
  );

  return [header, ...rows].join('\n');
}

/**
 * Export isolated vs LLM+MACE-MCP supplemented tool benchmarks & histogram bins as CSV.
 */
export function buildBenchmarksCsv(benchmarks: BenchmarkComparisonResult): string {
  const lines: string[] = [];
  lines.push(
    [
      'section',
      'id_or_bin',
      'name',
      'isolated_global_pct_or_count',
      'supplemented_global_pct_or_count',
      'isolated_oddity_pct',
      'supplemented_oddity_pct',
      'delta_global_pct',
      'reviewed_sites',
      'total_sites',
    ].join(',')
  );

  for (const t of benchmarks.toolScores) {
    lines.push(
      [
        'tool_score',
        t.toolId,
        t.toolName,
        t.isolatedGlobalScore.toFixed(1),
        t.supplementedGlobalScore.toFixed(1),
        t.isolatedOddityScore.toFixed(1),
        t.supplementedOddityScore.toFixed(1),
        t.deltaGlobalPct.toFixed(1),
        benchmarks.reviewedCount,
        benchmarks.totalSiSites,
      ]
        .map(csvEscape)
        .join(',')
    );
  }

  for (const bin of benchmarks.scoreDistributionBins) {
    lines.push(
      [
        'histogram_bin',
        bin.label,
        `Si sites in ${bin.label}`,
        bin.isolatedCount,
        bin.supplementedCount,
        '',
        '',
        bin.supplementedCount - bin.isolatedCount,
        benchmarks.reviewedCount,
        benchmarks.totalSiSites,
      ]
        .map(csvEscape)
        .join(',')
    );
  }

  return lines.join('\n');
}

/**
 * Generate a complete, standalone Python summary pipeline script referencing
 * smooth shell-gap cutoffs (C-C, Si@C3, Si@C4, Si-Si), BP-NNP, Lindsay-Broido (2010),
 * and the modular Python package in `python/graphene_lab/`.
 */
export function buildPythonPipelineScript(result: FullAnalysisResult): string {
  const {
    calibration,
    ccPmf,
    sic3Pmf,
    sic4Pmf,
    sisiPmf,
    neuralPotential,
    bondOrder,
    kbtEffEv,
    tEffK,
    effectiveRCutCcA,
    effectiveRCutSicA,
    effectiveRCutSisiA,
    summaryCounts,
  } = result;

  return `"""
Challenge 2.2 — Graphene Force-Field Discovery (50-Frame Python Pipeline)
Dataset: Valleti, Ziatdinov, Kalinin, Science Advances 7, eabd5084 (2021)

Modular Python implementation lives under python/graphene_lab/:
  - python/graphene_lab/calibration.py        (g(r) valley detection & smooth f_c(r))
  - python/graphene_lab/pmf_morse.py          (Boltzmann PMF + LM Morse + buckling dz)
  - python/graphene_lab/bond_order.py         (Lindsay-Broido 2010 & Erhart-Albe 2005 ABOP)
  - python/graphene_lab/score_matching.py     (Vector force-balance RBF denoising score matching)
  - python/graphene_lab/neural_potential.py   (Behler-Parrinello G2+G4 MLP force-matching)
  - python/graphene_lab/langevin_md.py        (BAOAB NVT Langevin MD + MSD + VACF + VDOS)
  - python/graphene_lab/mace_defect_engine.py (All-frame Si oddity taxonomy & xy-locked MACE z-relaxation)
  - python/graphene_lab/llm_provider.py       (BYO-LLM provider layer: Gemini / OpenAI-Compatible / Anthropic / Ollama)
  - python/atomic_mcp_server.py               (FastMCP server with draw_bounding_box & analyze_bounding_box_region)
  - python/agentic_mace_loop.py               (Standalone CLI & --all-frames batch agent runner)

Dataset Totals (50 frames):
  Total C = ${summaryCounts.totalC} (${summaryCounts.meanCPerFrame.toFixed(1)}/frame) | Total Si = ${summaryCounts.totalSi} (${summaryCounts.meanSiPerFrame.toFixed(1)}/frame)
  Scale = ${calibration.angstromPerPx.toFixed(5)} A/px | Cutoffs: R_CC=${effectiveRCutCcA.toFixed(2)} A, R_SiC=${effectiveRCutSicA.toFixed(2)} A, R_SiSi=${effectiveRCutSisiA.toFixed(2)} A
  k_B T_eff = ${kbtEffEv.toFixed(4)} eV (T_eff ~ ${Math.round(tEffK)} K)
"""

import json
import numpy as np
from scipy.spatial import cKDTree

def smooth_fc(r, R, D=${result.config.cutoffSwitchDA.toFixed(2)}):
    r = np.asarray(r, dtype=float)
    fc = np.ones_like(r)
    mid = (r > R - D) & (r < R + D)
    fc[mid] = 0.5 - 0.5 * np.sin(0.5 * np.pi * (r[mid] - R) / D)
    fc[r >= R + D] = 0.0
    return fc

def classify_frame_adaptive(xy_A, species, r_cut_cc=${effectiveRCutCcA.toFixed(2)}, r_cut_sic=${effectiveRCutSicA.toFixed(2)}, r_cut_sisi=${effectiveRCutSisiA.toFixed(2)}):
    tree = cKDTree(xy_A)
    si_idx = np.where(species == 1)[0]
    sic3, sic4, sisi = [], [], []
    for idx in si_idx:
        nbrs = tree.query_ball_point(xy_A[idx], max(2.42, r_cut_sisi))
        c_dists = sorted([np.linalg.norm(xy_A[j] - xy_A[idx]) for j in nbrs if species[j] == 0 and j != idx])
        if len(c_dists) >= 4:
            gap34 = c_dists[3] - c_dists[2]
            gap45 = (c_dists[4] if len(c_dists) >= 5 else 2.65) - c_dists[3]
            n_shell = 4 if (c_dists[3] <= 2.34 and (gap45 > gap34 * 1.1 or c_dists[3] <= r_cut_sic)) else 3
        else:
            n_shell = sum(1 for d in c_dists if d <= r_cut_sic + 0.1)
        for d in c_dists[:n_shell]:
            (sic3 if n_shell == 3 else sic4).append(d)
        for j in nbrs:
            if j > idx and species[j] == 1:
                d_si = float(np.linalg.norm(xy_A[j] - xy_A[idx]))
                if d_si <= r_cut_sisi:
                    sisi.append(d_si)
    return np.array(sic3), np.array(sic4), np.array(sisi)

def lindsay_broido_2010_graphene():
    A, B, l1, l2 = 1393.6, 430.0, 3.4879, 2.2119
    beta, n, c, d, h, R, D = 1.5724e-7, 0.72751, 38049.0, 4.3484, -0.93, 1.95, 0.15
    g = 1.0 + (c**2)/(d**2) - (c**2)/(d**2 + (h - (-0.5))**2)
    b = (1.0 + (beta * 2.0 * g)**n)**(-1.0 / (2.0 * n))
    r_grid = np.linspace(1.20, 1.85, 651)
    fc = smooth_fc(r_grid, R, D)
    ecoh = 1.5 * fc * (A * np.exp(-l1 * r_grid) - b * B * np.exp(-l2 * r_grid))
    idx = int(np.argmin(ecoh))
    return {"r0_A": float(r_grid[idx]), "Ecoh_eV": float(ecoh[idx])}

DISCOVERED_SUMMARY = {
    "counts": {"total_C": ${summaryCounts.totalC}, "total_Si": ${summaryCounts.totalSi}, "si_si_pairs": ${summaryCounts.siSiPairCount}},
    "pmf_morse": {
        "C-C": {"r0": ${ccPmf.morse.r0.toFixed(4)}, "De": ${ccPmf.morse.De.toFixed(3)}, "k": ${ccPmf.morse.k.toFixed(2)}},
        "Si@C3": {"r0": ${sic3Pmf.morse.r0.toFixed(4)}, "De": ${sic3Pmf.morse.De.toFixed(3)}, "k": ${sic3Pmf.morse.k.toFixed(2)}},
        "Si@C4": {"r0": ${sic4Pmf.morse.r0.toFixed(4)}, "De": ${sic4Pmf.morse.De.toFixed(3)}, "k": ${sic4Pmf.morse.k.toFixed(2)}},
        "Si-Si": {"r0": ${sisiPmf.morse.r0.toFixed(4)}, "De": ${sisiPmf.morse.De.toFixed(3)}, "k": ${sisiPmf.morse.k.toFixed(2)}},
    },
    "bp_nnp": {"params": ${neuralPotential.totalParameters}, "force_rmse": ${neuralPotential.forceRmseEvA.toFixed(4)}, "sic_r0": ${neuralPotential.sicCurve.r0.toFixed(4)}},
    "lindsay_broido_2010": {"cc_r0_A": ${bondOrder.grapheneLb2010R0A.toFixed(4)}, "erhart_albe_2005_sisi_r0_A": ${bondOrder.sisiAbopR0A.toFixed(4)}},
}

if __name__ == "__main__":
    print(json.dumps(DISCOVERED_SUMMARY, indent=2))
`;
}
