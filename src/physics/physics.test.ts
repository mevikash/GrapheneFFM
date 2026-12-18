import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

import { computeReferenceComparison } from './benchmarks';
import { REFERENCE_DATA } from './referenceData';
import { computeBondOrderScans, tersoffCutoff } from './bondOrder';
import { buildFrameGraph, calibrateScale, unpackStemFrames } from './calibration';
import { createSiGrapheneMdState, stepLangevinMd } from './langevinMD';
import {
  catalogUniqueSiEnvironmentsAllFrames,
  computeAllFramesOutlierTimeSeries,
  createBoundingBoxFromAngstrom,
  extractDefectSupercell,
  inspectFrameSiOutliers,
  relaxPatchZOnlyMlip,
  runDefectZoomMd,
} from './maceDefectEngine';
import { trainBehlerParrinelloNnp } from './neuralPotential';
import {
  calibrateEffectiveTemperature,
  discoverPmfAndMorse,
  evaluateMorseF,
  evaluateMorseU,
} from './pmfMorse';
import { buildReplayEvents, EMPTY_RUN_STATE, reduceEvent } from './agenticRunStore';
import { linearSumAssignment } from './siDynamics';
import { DEFAULT_ANALYSIS_CONFIG, runFullAnalysis } from './validation';
import type { AgentSiteReview, RawAtom, StemCoordsPayload } from './types';

test('Morse potential and analytical force satisfy F(r) = -dU/dr and equilibrium at r0', () => {
  const r0 = 1.76;
  const De = 3.5;
  const a = 1.95;

  assert.ok(Math.abs(evaluateMorseU(r0, r0, De, a) - -De) < 1e-12);
  assert.ok(Math.abs(evaluateMorseF(r0, r0, De, a)) < 1e-12);
  assert.ok(evaluateMorseF(r0 - 0.15, r0, De, a) > 0);
  assert.ok(evaluateMorseF(r0 + 0.15, r0, De, a) < 0);

  const eps = 1e-5;
  const rTest = 1.62;
  const numForce = -(evaluateMorseU(rTest + eps, r0, De, a) - evaluateMorseU(rTest - eps, r0, De, a)) / (2 * eps);
  const anaForce = evaluateMorseF(rTest, r0, De, a);
  assert.ok(Math.abs(numForce - anaForce) < 1e-5, `Expected ${numForce}, got ${anaForce}`);
});

test('Smooth cosine cutoff f_c(r) is C^1 continuous with exact derivative', () => {
  const R = 2.16;
  const D = 0.16;
  assert.equal(tersoffCutoff(R - D - 0.01, R, D).fc, 1.0);
  assert.equal(tersoffCutoff(R + D + 0.01, R, D).fc, 0.0);
  assert.ok(Math.abs(tersoffCutoff(R, R, D).fc - 0.5) < 1e-12);

  const eps = 1e-6;
  const r = R + 0.04;
  const numDfc = (tersoffCutoff(r + eps, R, D).fc - tersoffCutoff(r - eps, R, D).fc) / (2 * eps);
  const anaDfc = tersoffCutoff(r, R, D).dfc;
  assert.ok(Math.abs(numDfc - anaDfc) < 1e-5, `Expected ${numDfc}, got ${anaDfc}`);
});

test('Lindsay-Broido (2010) and Erhart-Albe (2005) bond-order models reproduce sp2 C-C, Si-C, and Si-Si equilibria', () => {
  const scans = computeBondOrderScans();
  assert.ok(
    Math.abs(scans.grapheneLb2010R0A - 1.42) < 0.03,
    `Expected Lindsay-Broido C-C r0 near 1.42, got ${scans.grapheneLb2010R0A}`
  );
  assert.ok(scans.sic3DEqA > 1.70 && scans.sic4DEqA > scans.sic3DEqA);
  assert.ok(scans.sisiAbopR0A > 2.20 && scans.sisiAbopR0A < 2.50);
  assert.ok(scans.diatomSisi.length > 10);
});

test('PMF Boltzmann inversion recovers synthetic Morse equilibrium and stiffness', () => {
  const r0True = 1.75;
  const DeTrue = 3.6;
  const aTrue = 1.85;
  const kTrue = 2 * aTrue * aTrue * DeTrue;
  const kbt = 0.22;

  const dists: number[] = [];
  for (let r = 1.42; r <= 2.15; r += 0.005) {
    const u = evaluateMorseU(r, r0True, DeTrue, aTrue) + DeTrue;
    const count = Math.round(90 * (r / r0True) * Math.exp(-u / kbt));
    for (let c = 0; c < count; c++) dists.push(r);
  }

  const fit = discoverPmfAndMorse('Synthetic Si-C', 'Si-C-all', dists, kbt, {
    priorDe: DeTrue,
    minCountThreshold: 3,
  });

  assert.ok(Math.abs(fit.morse.r0 - r0True) < 0.025);
  assert.ok(Math.abs(fit.morse.k - kTrue) / kTrue < 0.18);
  assert.ok(fit.morse.rSquared > 0.92);
});

test('Hungarian linearSumAssignment finds exact minimum-cost matching on rectangular matrices', () => {
  const cost = [
    [4, 1, 3],
    [2, 0, 5],
    [3, 2, 2],
  ];
  const pairs = linearSumAssignment(cost);
  const total = pairs.reduce((acc, [r, c]) => acc + cost[r][c], 0);
  assert.equal(pairs.length, 3);
  assert.equal(total, 5);
});

test('Adaptive shell-gap edge masking isolates bulk graphene, Si coordination, and explicit C/Si counts', () => {
  const scale = 0.2;
  const aPx = 1.42 / scale;
  const raw: RawAtom[] = [
    { row: 100, col: 100, species: 0 },
    { row: 100 - aPx, col: 100, species: 0 },
    { row: 100 + aPx * 0.5, col: 100 - aPx * 0.866, species: 0 },
    { row: 100 + aPx * 0.5, col: 100 + aPx * 0.866, species: 0 },
    { row: 200, col: 200, species: 0 },
    { row: 200, col: 200 + aPx, species: 0 },
  ];

  const fg = buildFrameGraph(0, raw, scale, 1.84, 2.16, true, 0.16, true, 2.72);
  assert.equal(fg.atoms[0].role, 'C_bulk');
  assert.equal(fg.atoms[0].excluded, false);
  assert.equal(fg.atoms[4].role, 'C_edge');
  assert.equal(fg.atoms[4].excluded, true);
  assert.equal(fg.counts.totalC, 6);
  assert.equal(fg.counts.totalSi, 0);
});

test('Langevin MD generates MSD, VACF, and VDOS analytics across Morse and Lindsay-Broido 2010 engines', () => {
  const ccMorse = { r0: 1.42, De: 5.18, a: 2.02, k: 42.3, rSquared: 0.99, rmseEv: 0.02, sampleCount: 20 };
  const sicMorse = { r0: 1.76, De: 3.5, a: 1.82, k: 23.2, rSquared: 0.96, rmseEv: 0.03, sampleCount: 20 };

  for (const engine of ['morse', 'lindsay2010'] as const) {
    const md = createSiGrapheneMdState(ccMorse, sicMorse, 1200, 7, 0.65);
    stepLangevinMd(md, ccMorse, sicMorse, {
      nSteps: 60,
      dtFs: 0.45,
      targetTempK: 1200,
      gammaPerFs: 0.04,
      recordHistograms: true,
      engine,
    });

    assert.equal(md.step, 60);
    assert.ok(Number.isFinite(md.potentialEnergyEv));
    assert.ok(md.temperatureK > 150 && md.temperatureK < 5000);
    assert.ok(md.vacfTrace.length > 5, `Expected VACF trace for ${engine}`);
    assert.ok(md.msdTrace.length > 5, `Expected MSD trace for ${engine}`);
    assert.ok(md.vdosSpectrum.length > 10, `Expected VDOS spectrum for ${engine}`);
    assert.ok(md.lindemannIndex >= 0 && md.lindemannIndex < 0.25);
  }
});

test('End-to-end 50-frame pipeline computes C/Si counts, Si-Si PMF, BP-NNP, and 5 validation checks', () => {
  const dataPath = path.resolve(process.cwd(), 'public/data/stem_coords.json');
  const payload = JSON.parse(fs.readFileSync(dataPath, 'utf-8')) as StemCoordsPayload;
  const rawFrames = unpackStemFrames(payload);

  assert.equal(rawFrames.length, 50);

  const cal = calibrateScale(rawFrames, 512);
  assert.ok(cal.ccShell.valleyCenterA >= 1.70 && cal.ccShell.valleyCenterA <= 2.05);
  assert.ok(cal.sicShell.valleyCenterA >= 1.98 && cal.sicShell.valleyCenterA <= 2.35);

  const result = runFullAnalysis(rawFrames, DEFAULT_ANALYSIS_CONFIG);

  // Explicit C & Si counts + Si-Si potential check
  assert.ok(result.summaryCounts.totalC > 40000);
  assert.ok(result.summaryCounts.totalSi > 400);
  assert.ok(result.sisiPmf.morse.r0 >= 2.0 && result.sisiPmf.morse.r0 <= 2.8);

  // Verify BP-NNP loss decreases over epochs and produces finite MD forces
  const nnp = result.neuralPotential;
  assert.ok(nnp.epochs.length >= 20);
  assert.ok(
    nnp.epochs[nnp.epochs.length - 1].loss < nnp.epochs[0].loss,
    'BP-NNP Adam loss should decrease across training epochs'
  );
  assert.ok(nnp.sicCurve.r0 > nnp.ccCurve.r0 + 0.1);

  // Verify BP-NNP runs stably as an MD engine
  const nnpMd = createSiGrapheneMdState(result.ccPmf.morse, result.sicAllPmf.morse, 1200, 11, 0.65);
  stepLangevinMd(nnpMd, result.ccPmf.morse, result.sicAllPmf.morse, {
    nSteps: 45,
    dtFs: 0.45,
    targetTempK: 1200,
    gammaPerFs: 0.045,
    recordHistograms: true,
    engine: 'nnp',
    nnpWeights: nnp.weights,
  });
  assert.ok(Number.isFinite(nnpMd.potentialEnergyEv));
  assert.ok(nnpMd.vdosSpectrum.length > 10);

  // Verify 5 validation checks & literature comparison (with zero Tersoff 1994 rows)
  assert.equal(result.validation.checks.length, 5);
  assert.ok(result.validation.literatureRows.every((r) => !r.source.includes('1994')));

  const tempCheck = calibrateEffectiveTemperature(result.frameGraphs[0].ccDists, 42, 0.04);
  assert.ok(tempCheck.kbtEffEv > 0.05 && tempCheck.kbtEffEv < 1.5);
  assert.ok(typeof trainBehlerParrinelloNnp === 'function');
});

test('All-frame Si oddity taxonomy catalogs ALL unique molecular environments without a 3-object cap', () => {
  const payloadPath = path.resolve(process.cwd(), 'public/data/stem_coords.json');
  const payload = JSON.parse(fs.readFileSync(payloadPath, 'utf-8')) as StemCoordsPayload;
  const rawFrames = unpackStemFrames(payload);
  const scale = 0.1568;

  const frame0Sites = inspectFrameSiOutliers(rawFrames[0], scale, 0);
  const frame0SiCount = rawFrames[0].filter((a) => a.species === 1).length;
  assert.ok(frame0Sites.length >= 10 && frame0Sites.length <= frame0SiCount);

  const catalog = catalogUniqueSiEnvironmentsAllFrames(rawFrames, scale);
  assert.ok(catalog.totalSiSites > 400, 'Should index all Si sites across 50 frames');
  assert.ok(catalog.totalOddities > 20, 'Should detect many oddities across 50 frames without 3-object cap');
  assert.equal(catalog.perFrameCounts.length, 50);

  const top = frame0Sites[0];
  const bbox = createBoundingBoxFromAngstrom(rawFrames[0], scale, 0, top.recommendedBox, {
    source: 'user',
    label: `ROI Si#${top.anchorSiIdx}`,
    category: top.envClass,
  });
  assert.ok(bbox.siCount >= 1);
  assert.ok(bbox.siIndices.includes(top.anchorSiIdx));
  assert.ok(bbox.cCount > 0);
});

test('Reference data loads the MACE-MP-0 and DFT values', () => {
  // MACE values must be exactly those recomputed by python -m graphene_lab.mace_reference run
  const repro = JSON.parse(
    fs.readFileSync(path.resolve(process.cwd(), 'python/mace_reference/results.json'), 'utf-8'),
  ).summary as Record<string, number>;
  assert.ok(Math.abs(REFERENCE_DATA.mace.SiC.r0 - repro.morse_SiC_r0_A) < 1e-5);
  assert.ok(Math.abs(REFERENCE_DATA.mace.CC.k - repro.morse_CC_k_eV_A2) < 1e-4);
  assert.equal(REFERENCE_DATA.dft.sic3R0, 1.762);
  assert.ok(Math.abs(REFERENCE_DATA.ratio.maceMorse - repro.ratio_morse_SiC_CC) < 1e-3);
  assert.equal(REFERENCE_DATA.validation.length, 22);
  assert.ok(REFERENCE_DATA.measured.sic3Fold.data_SiC_A_lo < REFERENCE_DATA.measured.sic3Fold.data_SiC_A_hi);
});

test('Reference comparison judges real values by fixed tolerances and can fail', () => {
  const payloadPath = path.resolve(process.cwd(), 'public/data/stem_coords.json');
  const payload = JSON.parse(fs.readFileSync(payloadPath, 'utf-8')) as StemCoordsPayload;
  const result = runFullAnalysis(unpackStemFrames(payload), DEFAULT_ANALYSIS_CONFIG);

  const cmp = computeReferenceComparison(result, {});
  const byId = Object.fromEntries(cmp.rows.map((r) => [r.id, r]));
  // Verdict follows |value - reference| <= tolerance, nothing else.
  assert.equal(byId.r0_pmf.value, result.sic3Pmf.morse.r0);
  assert.equal(byId.r0_pmf.verdict, Math.abs(result.sic3Pmf.morse.r0 - 1.762) <= 0.05 ? 'pass' : 'fail');
  assert.equal(byId.cc_r0.verdict, 'not_a_test');
  assert.equal(byId.md_gr_overlap.verdict, 'not_a_test');
  assert.equal(byId.surrogate_si_height.verdict, 'info');
  assert.equal(cmp.passCount + cmp.failCount, cmp.testedCount);

  // An absurd analysis must fail, not be floored to a passing score.
  const absurd = structuredClone(result);
  absurd.sic3Pmf.morse.r0 = 5.0;
  absurd.scoreMatching.sic.r0 = 5.0;
  absurd.neuralPotential.sicCurve.r0 = 5.0;
  const bad = computeReferenceComparison(absurd, {});
  for (const id of ['r0_pmf', 'r0_dsm', 'r0_nnp']) {
    assert.equal(bad.rows.find((r) => r.id === id)!.verdict, 'fail');
  }

  // Reviews only fill the surrogate row with their own values; they never move other rows.
  const reviews: Record<string, AgentSiteReview> = {
    '0:1': {
      key: '0:1', frameIdx: 0, anchorSiIdx: 1, envClass: 'pyramidal_sic3', modelUsed: 'test', providerUsed: 'gemini',
      anchorSiDzA: 0.2, energyGainEv: 0, recommendedSicCutA: 2.2, covalentBonds3d: 3, strainedBridges: 0,
      brokenPoreGaps: 0, naiveAsymError: false, classificationSummary: '', narrative: '', reviewedAtIso: '',
    },
  };
  const withReview = computeReferenceComparison(result, reviews);
  assert.equal(withReview.rows.find((r) => r.id === 'surrogate_si_height')!.verdict, 'fail');
  for (const r of withReview.rows.filter((x) => x.group !== 'surrogate')) {
    assert.equal(r.verdict, byId[r.id].verdict);
  }
});

test('Surrogate z-only relaxation freezes (x,y) STEM columns and recovers 3D buckling and pore-gap verdicts', () => {
  const payloadPath = path.resolve(process.cwd(), 'public/data/stem_coords.json');
  const payload = JSON.parse(fs.readFileSync(payloadPath, 'utf-8')) as StemCoordsPayload;
  const rawFrames = unpackStemFrames(payload);
  const scale = 0.1568;

  const outliers = inspectFrameSiOutliers(rawFrames[0], scale, 0);
  assert.ok(outliers.length >= 5, 'Should detect multiple Si sites in frame 0');

  const topOutlier = outliers[0];
  const patch = extractDefectSupercell(rawFrames[0], scale, 0, topOutlier.anchorSiIdx, 8.5, true, 0.55);
  assert.ok(patch.atoms.length > 25, 'Extracted defect supercell should preserve bulk graphene context');
  assert.ok(patch.bulkBufferCount > 5, 'Should retain outer strained bulk graphene buffer atoms');

  const xBefore = patch.atoms.map((a) => a.xA);
  const yBefore = patch.atoms.map((a) => a.yA);

  const relaxed = relaxPatchZOnlyMlip(patch, 0.015, 75);
  assert.ok(relaxed.energyGainEv <= 0.01, 'z-relaxation must lower or stabilize energy');
  assert.ok(Math.abs(relaxed.anchorSiDzA) > 0.25, '3-fold / edge Si relaxes out-of-plane in z');

  // Verify strict xy column lock
  for (let i = 0; i < patch.atoms.length; i++) {
    assert.equal(relaxed.patch.atoms[i].xA, xBefore[i]);
    assert.equal(relaxed.patch.atoms[i].yA, yBefore[i]);
  }
  assert.ok(relaxed.anchorBonds.length >= 2);
});

test('Defect-zoom NVT MD and 50-frame outlier time series produce physical cutoff bounds', () => {
  const payloadPath = path.resolve(process.cwd(), 'public/data/stem_coords.json');
  const payload = JSON.parse(fs.readFileSync(payloadPath, 'utf-8')) as StemCoordsPayload;
  const rawFrames = unpackStemFrames(payload);
  const scale = 0.1568;

  const outliers = inspectFrameSiOutliers(rawFrames[0], scale, 0);
  const patch = extractDefectSupercell(rawFrames[0], scale, 0, outliers[0].anchorSiIdx, 8.5, true, 0.55);
  const relaxed = relaxPatchZOnlyMlip(patch, 0.015, 75);
  const md = runDefectZoomMd(relaxed, 1200, 120, 0.55);

  assert.ok(md.trace.length > 20);
  assert.ok(md.derivedSicCutA >= 2.02 && md.derivedSicCutA <= 2.42);

  const ts = computeAllFramesOutlierTimeSeries(rawFrames, scale);
  assert.equal(ts.length, 50);
  assert.ok(ts.every((pt) => pt.totalSi > 0 && Number.isFinite(pt.maxAsymRatio)));
});

test('Saved-state import round-trips this app\'s own exports and rejects foreign sites', async () => {
  const { buildBoundingBoxesCsv, buildSiObjectsCsv, buildTracesJson } = await import('./exportCode');
  const { loadSavedAgentState, mergeAgentState, parseCsv, parseImportFile, saveAgentState, STORAGE_KEY } = await import(
    './savedState'
  );
  const payload = JSON.parse(
    fs.readFileSync(path.resolve(process.cwd(), 'public/data/stem_coords.json'), 'utf-8')
  ) as StemCoordsPayload;
  const frames = unpackStemFrames(payload);
  const catalog = catalogUniqueSiEnvironmentsAllFrames(frames, 0.1568);
  const keys = new Set(catalog.allSites.map((s) => s.key));
  const site = catalog.allSites.find((s) => s.envClass === 'pyramidal_sic3')!;

  const review: AgentSiteReview = {
    key: site.key, frameIdx: site.frameIdx, anchorSiIdx: site.anchorSiIdx, envClass: site.envClass,
    modelUsed: 'claude-sonnet-5-5', providerUsed: 'anthropic', anchorSiDzA: 0.712, energyGainEv: -0.3,
    recommendedSicCutA: 2.21, covalentBonds3d: 3, strainedBridges: 1, brokenPoreGaps: 0, naiveAsymError: false,
    classificationSummary: 'x', narrative: 'note, with "quotes"', reviewedAtIso: '2026-12-17T00:00:00Z',
  };
  const box = {
    id: 'box-1', frameIdx: site.frameIdx, source: 'user' as const, label: 'Pore, rim', category: 'custom' as const,
    xMinA: 1, yMinA: 2, xMaxA: 10, yMaxA: 12, cCount: 30, siCount: 2, siIndices: [4, 9], createdAtIso: '',
  };
  const run = {
    runId: 'run-1', frameIdx: site.frameIdx, anchorSiIdx: site.anchorSiIdx, provider: 'anthropic' as const,
    model: 'claude-sonnet-5-5', startedAtIso: '', status: 'complete' as const, turns: [], committedCutoffs: [],
    finalNarrative: '',
  };

  // Traces JSON restores everything, tagged as imported.
  const traces = parseImportFile('t.json', buildTracesJson([run], [box], { [site.key]: review }), keys, frames.length);
  assert.equal(traces.kind, 'traces_json');
  assert.equal(traces.reviewedSites[site.key].anchorSiDzA, 0.712);
  assert.equal(traces.reviewedSites[site.key].origin, 'traces_json');
  assert.equal(traces.boundingBoxes.length, 1);
  assert.equal(traces.agentRuns.length, 1);

  // Si objects CSV restores the summary fields.
  const csv = parseImportFile('s.csv', buildSiObjectsCsv(catalog.allSites, { [site.key]: review }), keys, frames.length);
  assert.equal(csv.kind, 'si_objects_csv');
  assert.deepEqual(Object.keys(csv.reviewedSites), [site.key]);
  assert.equal(csv.reviewedSites[site.key].anchorSiDzA, 0.712);
  assert.equal(csv.reviewedSites[site.key].origin, 'csv');

  // Older exports used mace_* column names.
  const legacy = buildSiObjectsCsv(catalog.allSites, { [site.key]: review })
    .replace('surrogate_dz_A', 'mace_dz_A')
    .replace('surrogate_rec_sic_cut_A', 'mace_rec_sic_cut_A');
  assert.equal(parseImportFile('old.csv', legacy, keys, frames.length).reviewedSites[site.key].anchorSiDzA, 0.712);

  // ROI boxes CSV with quoted label survives.
  const boxes = parseImportFile('b.csv', buildBoundingBoxesCsv([box]), keys, frames.length);
  assert.equal(boxes.kind, 'roi_boxes_csv');
  assert.equal(boxes.boundingBoxes[0].label, 'Pore, rim');
  assert.deepEqual(boxes.boundingBoxes[0].siIndices, [4, 9]);
  assert.deepEqual(parseCsv('a,"b,""c"""\n1,2'), [['a', 'b,"c"'], ['1', '2']]);

  // A review for a site this dataset does not have is skipped, not imported.
  const foreign = parseImportFile(
    't.json', buildTracesJson([], [], { '99:99999': { ...review, key: '99:99999' } }), keys, frames.length
  );
  assert.equal(Object.keys(foreign.reviewedSites).length, 0);
  assert.equal(foreign.skipped.length, 1);
  assert.throws(() => parseImportFile('x.csv', 'foo,bar\n1,2', keys, frames.length));

  // Merge: duplicates collapse and a trace replaces a CSV summary.
  const m = mergeAgentState({ reviewedSites: {}, boundingBoxes: [], agentRuns: [] }, [csv, traces, boxes]);
  assert.equal(Object.keys(m.state.reviewedSites).length, 1);
  assert.equal(m.state.reviewedSites[site.key].origin, 'traces_json');
  assert.equal(m.state.boundingBoxes.length, 1);
  assert.equal(m.merged.reviews, 1);
  assert.equal(m.merged.boxes, 1);

  // Browser persistence round-trip through a fake storage.
  const mem = new Map<string, string>();
  const storage = {
    getItem: (k: string) => mem.get(k) ?? null,
    setItem: (k: string, v: string) => void mem.set(k, v),
    removeItem: (k: string) => void mem.delete(k),
  };
  assert.ok(saveAgentState(m.state, storage));
  assert.equal(loadSavedAgentState(storage).reviewedSites[site.key].anchorSiDzA, 0.712);
  saveAgentState({ reviewedSites: {}, boundingBoxes: [], agentRuns: [] }, storage);
  assert.equal(mem.has(STORAGE_KEY), false);

  // Imported reviews are counted in the surrogate row.
  const result = runFullAnalysis(frames, DEFAULT_ANALYSIS_CONFIG);
  const row = computeReferenceComparison(result, m.state.reviewedSites).rows.find((r) => r.id === 'surrogate_si_height')!;
  assert.match(row.method, /1 imported/);
  assert.equal(row.value, 0.712);
});

test('recorded demo run replays to the same final state as the report', () => {
  const rep = JSON.parse(fs.readFileSync(path.resolve(process.cwd(), 'public/demo/agent_run.json'), 'utf-8'));
  const events = buildReplayEvents(rep);
  const run = events.reduce((s, e) => reduceEvent(s, e.event, e.payload), EMPTY_RUN_STATE(rep.frame.frame_idx));
  assert.equal(run.status, 'complete');
  assert.equal(run.runId, rep.run_id);
  assert.equal(Object.keys(run.rois).length, rep.rois.length);
  assert.equal(Object.keys(run.structures).length, rep.structures.length);
  assert.deepEqual(run.ledger.map((r) => r.result_id), rep.ledger.map((r: { result_id: string }) => r.result_id));
  assert.equal(run.findings.length, rep.findings.length);
  assert.equal(run.cutoffs.length, rep.cutoffs.length);
  assert.equal(run.toolLog.length, rep.trace.tool_log.length);
  assert.equal(run.integrity?.chain_ok, true);
  // Each ROI ends in the status the report gives it.
  for (const roi of rep.rois) assert.equal(run.rois[roi.roi_id].status, roi.status);
  assert.equal(events.filter((e) => e.event === 'site_review').length, rep.site_reviews.length);
});
