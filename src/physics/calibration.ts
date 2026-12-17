import { tersoffCutoff } from './bondOrder';
import type {
  AtomRole,
  BondEdge,
  CalibrationBin,
  CalibrationResult,
  ClassifiedAtom,
  FrameGraph,
  RawAtom,
  ShellValleyInfo,
  Species,
  StemCoordsPayload,
} from './types';

export const GRAPHENE_CC_REF_A = 1.42;

/**
 * Unpack compact flat coordinate payload `[r0, c0, s0, ...]` into typed RawAtom frames.
 */
export function unpackStemFrames(payload: StemCoordsPayload): RawAtom[][] {
  const stride = payload.stride || 3;
  return payload.frames.map((flat) => {
    const n = Math.floor(flat.length / stride);
    const atoms: RawAtom[] = new Array(n);
    for (let i = 0; i < n; i++) {
      const base = i * stride;
      atoms[i] = {
        row: flat[base],
        col: flat[base + 1],
        species: (flat[base + 2] >= 0.5 ? 1 : 0) as Species,
      };
    }
    return atoms;
  });
}

interface SpatialGrid {
  cellSize: number;
  cells: Map<number, number[]>;
}

function makeCellKey(gx: number, gy: number): number {
  return (gx + 4096) * 8192 + (gy + 4096);
}

function buildSpatialGrid(xs: Float64Array, ys: Float64Array, cellSize: number): SpatialGrid {
  const cells = new Map<number, number[]>();
  const n = xs.length;
  for (let i = 0; i < n; i++) {
    const gx = Math.floor(xs[i] / cellSize);
    const gy = Math.floor(ys[i] / cellSize);
    const key = makeCellKey(gx, gy);
    let bucket = cells.get(key);
    if (!bucket) {
      bucket = [];
      cells.set(key, bucket);
    }
    bucket.push(i);
  }
  return { cellSize, cells };
}

/**
 * Detect first-shell and second-shell peaks and the inter-shell valley minimum in g(r)
 * across all 50 frames to define a data-driven smooth Tersoff cutoff f_c(r).
 */
function detectShellValley(
  distsA: number[],
  rMinA: number,
  rMaxA: number,
  firstSearchRange: [number, number],
  valleySearchRange: [number, number],
  secondSearchRange: [number, number],
  switchingWidthDA: number
): ShellValleyInfo {
  const step = 0.05;
  const numBins = Math.round((rMaxA - rMinA) / step);
  const counts = new Float64Array(numBins);

  for (let i = 0; i < distsA.length; i++) {
    const d = distsA[i];
    if (d >= rMinA && d < rMaxA) {
      const idx = Math.floor((d - rMinA) / step);
      if (idx >= 0 && idx < numBins) counts[idx] += 1;
    }
  }

  // Convert pair counts to 2D g(r) ~ counts / (2 pi r dr)
  const gr = new Float64Array(numBins);
  for (let i = 0; i < numBins; i++) {
    const r = rMinA + (i + 0.5) * step;
    gr[i] = counts[i] / (2 * Math.PI * r * step);
  }

  // Binomial smoothing for robust valley finding
  const smooth = new Float64Array(numBins);
  for (let i = 0; i < numBins; i++) {
    const l = i > 0 ? gr[i - 1] : gr[i];
    const c = gr[i];
    const r = i < numBins - 1 ? gr[i + 1] : gr[i];
    smooth[i] = 0.22 * l + 0.56 * c + 0.22 * r;
  }

  let maxGr = 0;
  for (let i = 0; i < numBins; i++) {
    if (smooth[i] > maxGr) maxGr = smooth[i];
  }
  const norm = maxGr > 0 ? maxGr : 1;

  const findExtremum = (range: [number, number], findMax: boolean, fallback: number) => {
    const i0 = Math.max(0, Math.floor((range[0] - rMinA) / step));
    const i1 = Math.min(numBins - 1, Math.floor((range[1] - rMinA) / step));
    if (i1 <= i0) return fallback;
    let bestIdx = i0;
    for (let i = i0 + 1; i <= i1; i++) {
      if (findMax ? smooth[i] > smooth[bestIdx] : smooth[i] < smooth[bestIdx]) {
        bestIdx = i;
      }
    }
    return rMinA + (bestIdx + 0.5) * step;
  };

  const firstPeakA = findExtremum(firstSearchRange, true, firstSearchRange[0] + 0.2);
  const valleyCenterA = findExtremum(valleySearchRange, false, 0.5 * (valleySearchRange[0] + valleySearchRange[1]));
  const secondPeakA = findExtremum(secondSearchRange, true, secondSearchRange[0] + 0.3);

  const histogram = Array.from({ length: numBins }, (_, i) => {
    const rA = rMinA + (i + 0.5) * step;
    const { fc } = tersoffCutoff(rA, valleyCenterA, switchingWidthDA);
    return {
      rA,
      grNorm: smooth[i] / norm,
      fc,
    };
  });

  return {
    rMinA,
    rMaxA,
    valleyCenterA,
    switchingWidthDA,
    firstPeakA,
    secondPeakA,
    histogram,
  };
}

/**
 * Empirically calibrate pixel-to-Angstrom scale from the pristine bulk C-C
 * nearest-neighbor distance distribution anchored to graphene r0 = 1.420 Å,
 * and detect the adaptive 1st/2nd shell valleys across all 50 frames.
 */
export function calibrateScale(frames: RawAtom[][], imageWidthPx = 512): CalibrationResult {
  const minPx = 5.0;
  const maxPx = 22.0;
  const binStep = 0.1;
  const numBins = Math.round((maxPx - minPx) / binStep);
  const rawCounts = new Float64Array(numBins);

  const frameStride = frames.length > 15 ? 2 : 1;
  const cellSize = 24.0;
  const sicSamplePx: number[] = [];
  const ccSamplePx: number[] = [];
  const sisiSamplePx: number[] = [];

  for (let fi = 0; fi < frames.length; fi += frameStride) {
    const atoms = frames[fi];
    const n = atoms.length;
    const xs = new Float64Array(n);
    const ys = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      xs[i] = atoms[i].col;
      ys[i] = atoms[i].row;
    }
    const grid = buildSpatialGrid(xs, ys, cellSize);

    for (let i = 0; i < n; i++) {
      const gx = Math.floor(xs[i] / cellSize);
      const gy = Math.floor(ys[i] / cellSize);
      const s1 = atoms[i].species;

      for (let dx = -1; dx <= 1; dx++) {
        for (let dy = -1; dy <= 1; dy++) {
          const bucket = grid.cells.get(makeCellKey(gx + dx, gy + dy));
          if (!bucket) continue;
          for (let bi = 0; bi < bucket.length; bi++) {
            const j = bucket[bi];
            if (j <= i) continue;
            const s2 = atoms[j].species;
            const d = Math.hypot(xs[j] - xs[i], ys[j] - ys[i]);
            if (s1 === 0 && s2 === 0) {
              if (d >= minPx && d < maxPx) {
                const idx = Math.floor((d - minPx) / binStep);
                if (idx >= 0 && idx < numBins) {
                  rawCounts[idx] += 1;
                }
                if (fi % 4 === 0 && i % 2 === 0) ccSamplePx.push(d);
              }
            } else if (s1 !== s2 && d >= 4.0 && d <= 22.0) {
              sicSamplePx.push(d);
            } else if (s1 === 1 && s2 === 1 && d >= 6.0 && d <= 24.0) {
              sisiSamplePx.push(d);
            }
          }
        }
      }
    }
  }

  // Convert raw pair counts to 2D g(r) ~ counts / r so calibration peak matches Boltzmann PMF peak
  const grCounts = new Float64Array(numBins);
  for (let i = 0; i < numBins; i++) {
    const centerPx = minPx + (i + 0.5) * binStep;
    grCounts[i] = rawCounts[i] / centerPx;
  }

  // Light Gaussian smoothing (sigma = 1.5 bins = 0.15 px) to stabilize peak localization
  const smooth = new Float64Array(numBins);
  const kernel = [0.061, 0.242, 0.394, 0.242, 0.061];
  for (let i = 0; i < numBins; i++) {
    let acc = 0;
    for (let k = -2; k <= 2; k++) {
      const idx = Math.min(numBins - 1, Math.max(0, i + k));
      acc += grCounts[idx] * kernel[k + 2];
    }
    smooth[i] = acc;
  }

  // Find 1st-neighbor peak in [6.0, 12.0] px
  const idx1Start = Math.max(1, Math.floor((6.0 - minPx) / binStep));
  const idx1End = Math.min(numBins - 2, Math.floor((12.0 - minPx) / binStep));
  let peak1Idx = idx1Start;
  for (let i = idx1Start; i <= idx1End; i++) {
    if (smooth[i] > smooth[peak1Idx]) peak1Idx = i;
  }

  // Parabolic sub-bin interpolation around peak1Idx
  const yL = smooth[peak1Idx - 1];
  const yC = smooth[peak1Idx];
  const yR = smooth[peak1Idx + 1];
  const denom = yL - 2 * yC + yR;
  const delta1 = Math.abs(denom) > 1e-9 ? (0.5 * (yL - yR)) / denom : 0;
  const peakCcPx = minPx + (peak1Idx + 0.5 + delta1) * binStep;

  // Estimate 1st-neighbor Gaussian width around peakCcPx (within +/- 1.35 px)
  let sumW = 0;
  let sumD2 = 0;
  for (let i = 0; i < numBins; i++) {
    const center = minPx + (i + 0.5) * binStep;
    const diff = center - peakCcPx;
    if (Math.abs(diff) <= 1.35) {
      const w = rawCounts[i];
      sumW += w;
      sumD2 += w * diff * diff;
    }
  }
  const ccSigmaPx = sumW > 0 ? Math.sqrt(sumD2 / sumW) : 0.6;

  // Find 2nd-neighbor peak near sqrt(3) * peakCcPx
  const expected2 = peakCcPx * Math.sqrt(3);
  const idx2Start = Math.max(1, Math.floor((expected2 - 2.2 - minPx) / binStep));
  const idx2End = Math.min(numBins - 2, Math.floor((expected2 + 2.2 - minPx) / binStep));
  let peak2Idx = idx2Start;
  for (let i = idx2Start; i <= idx2End; i++) {
    if (smooth[i] > smooth[peak2Idx]) peak2Idx = i;
  }
  const y2L = smooth[peak2Idx - 1];
  const y2C = smooth[peak2Idx];
  const y2R = smooth[peak2Idx + 1];
  const denom2 = y2L - 2 * y2C + y2R;
  const delta2 = Math.abs(denom2) > 1e-9 ? (0.5 * (y2L - y2R)) / denom2 : 0;
  const secondPeakCcPx = minPx + (peak2Idx + 0.5 + delta2) * binStep;

  const angstromPerPx = GRAPHENE_CC_REF_A / peakCcPx;
  const fovNm = (imageWidthPx * angstromPerPx) / 10.0;
  const ccSigmaA = ccSigmaPx * angstromPerPx;

  // Coarser 0.2 px bins for crisp chart display (5..19 px)
  const displayMaxBins = Math.round((19.0 - minPx) / binStep);
  const histogram: CalibrationBin[] = [];
  for (let i = 0; i < displayMaxBins; i += 2) {
    const distPx = minPx + (i + 1) * binStep;
    const count = rawCounts[i] + (i + 1 < numBins ? rawCounts[i + 1] : 0);
    histogram.push({
      distPx,
      distA: distPx * angstromPerPx,
      count,
    });
  }

  // Detect empirical shell valleys in Å across all sampled frames
  const ccSampleA = ccSamplePx.map((d) => d * angstromPerPx);
  const sicSampleA = sicSamplePx.map((d) => d * angstromPerPx);
  const sisiSampleA = sisiSamplePx.map((d) => d * angstromPerPx);

  const ccShell = detectShellValley(
    ccSampleA,
    1.0,
    3.0,
    [1.25, 1.58],
    [1.68, 2.08],
    [2.25, 2.68],
    0.16
  );

  const sicShell = detectShellValley(
    sicSampleA,
    1.0,
    3.2,
    [1.45, 1.85],
    [1.95, 2.38],
    [2.48, 2.95],
    0.18
  );

  const sisiShell = detectShellValley(
    sisiSampleA,
    1.6,
    3.6,
    [2.05, 2.55],
    [2.58, 3.05],
    [3.08, 3.55],
    0.16
  );

  return {
    peakCcPx,
    secondPeakCcPx,
    secondToFirstRatio: secondPeakCcPx / peakCcPx,
    angstromPerPx,
    fovNm,
    ccSigmaPx,
    ccSigmaA,
    histogram,
    ccShell,
    sicShell,
    sisiShell,
  };
}

/**
 * Construct calibrated atomic neighbor graph using smooth Tersoff switching f_c(r)
 * and adaptive largest-shell-gap coordination for Si (separating 3-fold Si@C3 vs
 * 4-fold divacancy Si@C4 without a brittle hard binary cutoff), while masking
 * under-coordinated edge carbons bordering excluded holes / amorphous Si.
 */
export function buildFrameGraph(
  frameIndex: number,
  rawAtoms: RawAtom[],
  angstromPerPx: number,
  rCutCcA = 1.85,
  rCutSicA = 2.18,
  excludeEdgeAtoms = true,
  cutoffSwitchDA = 0.16,
  useAdaptiveShellGap = true,
  rCutSisiA = 2.72
): FrameGraph {
  const n = rawAtoms.length;
  const xs = new Float64Array(n);
  const ys = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    xs[i] = rawAtoms[i].col * angstromPerPx;
    ys[i] = rawAtoms[i].row * angstromPerPx;
  }

  // Search slightly past the smooth switching window R + D to capture soft 1st-shell tails
  const searchCutCc = rCutCcA + cutoffSwitchDA;
  const searchCutSic = useAdaptiveShellGap ? Math.max(rCutSicA + cutoffSwitchDA, 2.45) : rCutSicA + cutoffSwitchDA;
  const searchCutSisi = rCutSisiA + cutoffSwitchDA;
  const maxCut = Math.max(searchCutCc, searchCutSic, searchCutSisi);
  const grid = buildSpatialGrid(xs, ys, maxCut + 0.15);

  // Collect candidate carbon neighbors per atom so we can apply per-Si shell-gap classification
  const cNeighborsOf: { j: number; distA: number }[][] = Array.from({ length: n }, () => []);
  const siNeighborsOf: { j: number; distA: number }[][] = Array.from({ length: n }, () => []);
  const rawPairs: { i: number; j: number; distA: number; type: 'C-C' | 'Si-C' | 'Si-Si' }[] = [];

  for (let i = 0; i < n; i++) {
    const gx = Math.floor(xs[i] / grid.cellSize);
    const gy = Math.floor(ys[i] / grid.cellSize);
    const s1 = rawAtoms[i].species;

    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        const bucket = grid.cells.get(makeCellKey(gx + dx, gy + dy));
        if (!bucket) continue;
        for (let bi = 0; bi < bucket.length; bi++) {
          const j = bucket[bi];
          if (j <= i) continue;
          const s2 = rawAtoms[j].species;
          const distA = Math.hypot(xs[j] - xs[i], ys[j] - ys[i]);
          if (distA < 0.72) continue;

          if (s1 === 0 && s2 === 0) {
            if (distA <= searchCutCc) {
              rawPairs.push({ i, j, distA, type: 'C-C' });
              cNeighborsOf[i].push({ j, distA });
              cNeighborsOf[j].push({ j: i, distA });
            }
          } else if (s1 !== s2) {
            if (distA <= searchCutSic) {
              rawPairs.push({ i, j, distA, type: 'Si-C' });
              if (s1 === 1) {
                cNeighborsOf[i].push({ j, distA });
                siNeighborsOf[j].push({ j: i, distA });
              } else {
                siNeighborsOf[i].push({ j, distA });
                cNeighborsOf[j].push({ j: i, distA });
              }
            }
          } else if (distA <= searchCutSisi) {
            rawPairs.push({ i, j, distA, type: 'Si-Si' });
            siNeighborsOf[i].push({ j, distA });
            siNeighborsOf[j].push({ j: i, distA });
          }
        }
      }
    }
  }

  // Determine exact first-shell Si-C membership via Adaptive Shell-Gap or Smooth Cutoff
  const siAcceptedBonds = new Map<string, number>(); // key "siIdx:cIdx" -> weightFc
  const siShellCount = new Int32Array(n);
  const siEffCoord = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    if (rawAtoms[i].species !== 1) continue;
    const sortedC = [...cNeighborsOf[i]].sort((a, b) => a.distA - b.distA);

    let shellSize = 0;
    if (useAdaptiveShellGap) {
      // Find physical first-shell count using largest inter-shell radial gap + smooth envelope
      // Candidate first shell can contain up to 4 C neighbors below 2.42 Å
      const candidates = sortedC.filter((nb) => nb.distA <= 2.42);
      if (candidates.length <= 3) {
        shellSize = candidates.filter((nb) => nb.distA <= rCutSicA + cutoffSwitchDA * 0.7).length;
      } else {
        const d3 = candidates[2].distA;
        const d4 = candidates[3].distA;
        const d5 = candidates.length >= 5 ? candidates[4].distA : 2.70;
        const gap34 = d4 - d3;
        const gap45 = d5 - d4;
        if (d4 <= 2.18 && gap45 > Math.max(0.22, gap34 * 1.25)) {
          shellSize = 4;
        } else {
          shellSize = 3;
        }
      }
    } else {
      shellSize = sortedC.filter((nb) => nb.distA <= rCutSicA).length;
    }

    let effZ = 0;
    for (let k = 0; k < sortedC.length; k++) {
      const nb = sortedC[k];
      const { fc } = tersoffCutoff(nb.distA, rCutSicA, cutoffSwitchDA);
      if (k < shellSize) {
        const w = useAdaptiveShellGap ? Math.max(0.35, fc) : fc;
        siAcceptedBonds.set(`${i}:${nb.j}`, w);
        effZ += w;
      }
    }
    siShellCount[i] = shellSize;
    siEffCoord[i] = effZ;
  }

  let cBulk = 0;
  let cSiNeighbor = 0;
  let cEdge = 0;
  let si3Fold = 0;
  let si4Fold = 0;
  let siOther = 0;

  const atoms: ClassifiedAtom[] = new Array(n);
  for (let i = 0; i < n; i++) {
    const raw = rawAtoms[i];
    if (raw.species === 1) {
      const cN = siShellCount[i];
      const siN = siNeighborsOf[i].length;
      let role: AtomRole;
      let excluded = false;

      if (cN === 3) {
        role = 'Si_3fold';
        si3Fold += 1;
      } else if (cN === 4) {
        role = 'Si_4fold';
        si4Fold += 1;
      } else {
        role = 'Si_other';
        siOther += 1;
        if (excludeEdgeAtoms && cN < 3) {
          excluded = true;
        }
      }

      atoms[i] = {
        ...raw,
        id: i,
        xA: xs[i],
        yA: ys[i],
        coordination: cN + siN,
        effectiveCoord: siEffCoord[i],
        cNeighborCount: cN,
        siNeighborCount: siN,
        role,
        excluded,
      };
    } else {
      // Carbon atom: weight C-C bonds by smooth Tersoff cutoff f_c(r; rCutCcA, D)
      let cN = 0;
      let effC = 0;
      for (let k = 0; k < cNeighborsOf[i].length; k++) {
        const d = cNeighborsOf[i][k].distA;
        if (d <= rCutCcA + cutoffSwitchDA * 0.4) cN += 1;
        effC += tersoffCutoff(d, rCutCcA, cutoffSwitchDA).fc;
      }
      // Count only accepted first-shell Si bonds
      let siN = 0;
      for (let k = 0; k < siNeighborsOf[i].length; k++) {
        const siIdx = siNeighborsOf[i][k].j;
        if (siAcceptedBonds.has(`${siIdx}:${i}`)) {
          siN += 1;
          effC += siAcceptedBonds.get(`${siIdx}:${i}`) ?? 0;
        }
      }

      const coord = cN + siN;
      let role: AtomRole;
      let excluded = false;

      if (siN > 0) {
        role = 'C_si_neighbor';
        cSiNeighbor += 1;
      } else if (coord >= 3 && effC >= 2.1) {
        role = 'C_bulk';
        cBulk += 1;
      } else {
        role = 'C_edge';
        cEdge += 1;
        if (excludeEdgeAtoms) excluded = true;
      }

      atoms[i] = {
        ...raw,
        id: i,
        xA: xs[i],
        yA: ys[i],
        coordination: coord,
        effectiveCoord: effC,
        cNeighborCount: cN,
        siNeighborCount: siN,
        role,
        excluded,
      };
    }
  }

  const bonds: BondEdge[] = [];
  const ccDists: number[] = [];
  const sicDistsAll: number[] = [];
  const sicDists3Fold: number[] = [];
  const sicDists4Fold: number[] = [];
  const siSiDists: number[] = [];
  const siCNeighbors: Map<number, number[]> = new Map();

  for (let p = 0; p < rawPairs.length; p++) {
    const pair = rawPairs[p];
    const a1 = atoms[pair.i];
    const a2 = atoms[pair.j];

    let weightFc = 1.0;
    let siRole: 'Si_3fold' | 'Si_4fold' | 'Si_other' | undefined;

    if (pair.type === 'C-C') {
      if (pair.distA > rCutCcA + cutoffSwitchDA * 0.4) continue;
      weightFc = tersoffCutoff(pair.distA, rCutCcA, cutoffSwitchDA).fc;
    } else if (pair.type === 'Si-C') {
      const siAtom = a1.species === 1 ? a1 : a2;
      const cAtom = a1.species === 0 ? a1 : a2;
      const w = siAcceptedBonds.get(`${siAtom.id}:${cAtom.id}`);
      if (w === undefined) continue;
      weightFc = w;
      siRole = siAtom.role as 'Si_3fold' | 'Si_4fold' | 'Si_other';

      let list = siCNeighbors.get(siAtom.id);
      if (!list) {
        list = [];
        siCNeighbors.set(siAtom.id, list);
      }
      list.push(cAtom.id);
    } else {
      if (pair.distA > rCutSisiA + cutoffSwitchDA * 0.4) continue;
      weightFc = tersoffCutoff(pair.distA, rCutSisiA, cutoffSwitchDA).fc;
    }

    const excluded = a1.excluded || a2.excluded;
    bonds.push({
      i: pair.i,
      j: pair.j,
      distA: pair.distA,
      weightFc,
      type: pair.type,
      siRole,
      excluded,
    });

    if (!excluded) {
      if (pair.type === 'C-C' && a1.role === 'C_bulk' && a2.role === 'C_bulk') {
        ccDists.push(pair.distA);
      } else if (pair.type === 'Si-C') {
        sicDistsAll.push(pair.distA);
        if (siRole === 'Si_3fold') sicDists3Fold.push(pair.distA);
        else if (siRole === 'Si_4fold') sicDists4Fold.push(pair.distA);
      } else if (pair.type === 'Si-Si') {
        siSiDists.push(pair.distA);
      }
    }
  }

  // Compute C-Si-C bond angles for all non-excluded Si atoms with >= 2 C neighbors
  const csiCAnglesDeg: number[] = [];
  siCNeighbors.forEach((neighbors, siIdx) => {
    const si = atoms[siIdx];
    if (si.excluded || neighbors.length < 2) return;
    const sorted = neighbors
      .map((cIdx) => {
        const dx = atoms[cIdx].xA - si.xA;
        const dy = atoms[cIdx].yA - si.yA;
        return { cIdx, dx, dy, ang: Math.atan2(dy, dx) };
      })
      .sort((a, b) => a.ang - b.ang);

    for (let k = 0; k < sorted.length; k++) {
      const curr = sorted[k];
      const next = sorted[(k + 1) % sorted.length];
      let diff = next.ang - curr.ang;
      if (diff <= 0) diff += 2 * Math.PI;
      const deg = (diff * 180) / Math.PI;
      if (deg >= 40 && deg <= 175) {
        csiCAnglesDeg.push(deg);
      }
    }
  });

  const totalC = cBulk + cSiNeighbor + cEdge;
  const totalSi = si3Fold + si4Fold + siOther;

  return {
    frameIndex,
    atoms,
    bonds,
    ccDists,
    sicDistsAll,
    sicDists3Fold,
    sicDists4Fold,
    siSiDists,
    csiCAnglesDeg,
    counts: {
      cBulk,
      cSiNeighbor,
      cEdge,
      si3Fold,
      si4Fold,
      siOther,
      siSiPairs: siSiDists.length,
      totalC,
      totalSi,
      totalAtoms: n,
    },
  };
}
