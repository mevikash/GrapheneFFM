import type { MorseParams, PmfFitResult, PotentialSamplePoint } from './types';

export const KB_EV_PER_K = 8.617333262e-5;

/**
 * Evaluate analytical Morse potential U(r) in eV:
 * U(r) = De * (1 - exp(-a * (r - r0)))^2 - De
 * Minimum is at U(r0) = -De; dissociates to 0 as r -> infinity.
 */
export function evaluateMorseU(r: number, r0: number, De: number, a: number): number {
  const e = Math.exp(-a * (r - r0));
  const term = 1 - e;
  return De * term * term - De;
}

/**
 * Evaluate analytical Morse force F(r) = -dU/dr in eV/Å:
 * F(r) > 0 for r < r0 (repulsive), F(r) < 0 for r > r0 (attractive).
 */
export function evaluateMorseF(r: number, r0: number, De: number, a: number): number {
  const e = Math.exp(-a * (r - r0));
  return -2 * a * De * (1 - e) * e;
}

/**
 * Calibrate effective e-beam + thermal energy k_B T_eff (in eV) from pristine
 * bulk C-C bond fluctuations using equipartition:
 *   k_B T_eff = k_CC * (sigma_obs^2 - sigma_loc^2)
 */
export function calibrateEffectiveTemperature(
  ccDists: number[],
  refCcStiffnessEvA2 = 42.0,
  locNoiseSigmaA = 0.04
): { kbtEffEv: number; tEffK: number; meanCcA: number; sigmaObsA: number; sigmaThermalA: number } {
  if (ccDists.length === 0) {
    return {
      kbtEffEv: 0.25,
      tEffK: 0.25 / KB_EV_PER_K,
      meanCcA: 1.42,
      sigmaObsA: 0.085,
      sigmaThermalA: 0.075,
    };
  }

  // Robustly restrict to core first-neighbor peak [1.12, 1.72] Å
  const core = ccDists.filter((d) => d >= 1.12 && d <= 1.72);
  const arr = core.length >= 20 ? core : ccDists;

  let sum = 0;
  for (let i = 0; i < arr.length; i++) sum += arr[i];
  const mean = sum / arr.length;

  let varSum = 0;
  for (let i = 0; i < arr.length; i++) {
    const diff = arr[i] - mean;
    varSum += diff * diff;
  }
  const sigmaObsA = Math.sqrt(varSum / Math.max(1, arr.length - 1));
  const thermalVar = Math.max(0.0009, sigmaObsA * sigmaObsA - locNoiseSigmaA * locNoiseSigmaA);
  const sigmaThermalA = Math.sqrt(thermalVar);
  const kbtEffEv = refCcStiffnessEvA2 * thermalVar;
  const tEffK = kbtEffEv / KB_EV_PER_K;

  return {
    kbtEffEv,
    tEffK,
    meanCcA: mean,
    sigmaObsA,
    sigmaThermalA,
  };
}

/**
 * Fit analytical shifted Morse potential U_shifted(r) = De * (1 - exp(-a*(r - r0)))^2
 * to Boltzmann-inverted PMF samples (r_i, u_i >= 0, w_i) using damped Gauss-Newton
 * (Levenberg-Marquardt) with physically grounded bounds.
 */
export function fitMorseToPmf(
  rs: number[],
  us: number[],
  weights: number[],
  initR0: number,
  initK: number,
  priorDe: number
): MorseParams {
  // Estimate harmonic curvature directly from PMF samples: u(r) ~ 0.5 * k * (r - r0)^2
  let numK = 0;
  let denK = 0;
  for (let i = 0; i < rs.length; i++) {
    const dr2 = (rs[i] - initR0) * (rs[i] - initR0);
    numK += weights[i] * dr2 * us[i];
    denK += weights[i] * dr2 * dr2;
  }
  const estK = denK > 1e-8 ? Math.max(5.0, Math.min(80.0, (2 * numK) / denK)) : initK;

  // Initial parameter guesses from well curvature k = 2 a^2 De
  let r0 = initR0;
  let De = Math.max(2.0, Math.min(7.5, priorDe));
  let a = Math.sqrt(Math.max(4.0, estK) / (2 * De));
  a = Math.max(1.1, Math.min(3.4, a));

  let offset = 0; // Small vertical offset because discrete histogram maximum may sit slightly off r0

  const n = rs.length;
  if (n < 4) {
    return {
      r0,
      De,
      a,
      k: 2 * a * a * De,
      rSquared: 0,
      rmseEv: 0,
      sampleCount: n,
    };
  }

  let lambda = 1e-2;
  const maxIter = 80;

  const evalLoss = (pR0: number, pDe: number, pA: number, pOff: number): number => {
    let s = 0;
    for (let i = 0; i < n; i++) {
      const e = Math.exp(-pA * (rs[i] - pR0));
      const pred = pDe * (1 - e) * (1 - e) + pOff;
      const err = pred - us[i];
      s += weights[i] * err * err;
    }
    // Gentle physical prior on De to break narrow-well De-a degeneracy (since PMF only samples near well bottom)
    const reg = 0.08 * (pDe - priorDe) * (pDe - priorDe);
    return s + reg;
  };

  let currentLoss = evalLoss(r0, De, a, offset);

  for (let iter = 0; iter < maxIter; iter++) {
    // 4x4 normal equations J^T W J + lambda * diag
    const H = [
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
    ];
    const g = [0, 0, 0, 0];

    for (let i = 0; i < n; i++) {
      const dr = rs[i] - r0;
      const e = Math.exp(-a * dr);
      const oneMinusE = 1 - e;
      const pred = De * oneMinusE * oneMinusE + offset;
      const resid = pred - us[i];
      const w = weights[i];

      // Analytical partial derivatives of De * (1 - exp(-a*(r - r0)))^2 + offset
      const dR0 = -2 * De * oneMinusE * a * e;
      const dDe = oneMinusE * oneMinusE;
      const dA = 2 * De * oneMinusE * dr * e;
      const dOff = 1;
      const J = [dR0, dDe, dA, dOff];

      for (let p = 0; p < 4; p++) {
        g[p] += w * J[p] * resid;
        for (let q = 0; q < 4; q++) {
          H[p][q] += w * J[p] * J[q];
        }
      }
    }

    // Add gentle De prior gradient & curvature
    g[1] += 0.08 * (De - priorDe);
    H[1][1] += 0.08;

    // Damping
    for (let p = 0; p < 4; p++) {
      H[p][p] += lambda * (H[p][p] + 1e-4);
    }

    const step = solveLinearSystem4(H, [-g[0], -g[1], -g[2], -g[3]]);
    if (!step) {
      lambda *= 10;
      continue;
    }

    const candR0 = Math.max(initR0 - 0.16, Math.min(initR0 + 0.16, r0 + step[0]));
    const candDe = Math.max(2.0, Math.min(7.5, De + step[1]));
    const candA = Math.max(1.05, Math.min(3.4, a + step[2]));
    const candOff = Math.max(-0.22, Math.min(0.22, offset + step[3]));

    const candLoss = evalLoss(candR0, candDe, candA, candOff);
    if (candLoss < currentLoss) {
      const improvement = currentLoss - candLoss;
      r0 = candR0;
      De = candDe;
      a = candA;
      offset = candOff;
      currentLoss = candLoss;
      lambda = Math.max(1e-6, lambda * 0.4);
      if (improvement < 1e-9) break;
    } else {
      lambda = Math.min(1e5, lambda * 4);
    }
  }

  // Compute unweighted R^2 and RMSE on the PMF well points
  let meanU = 0;
  for (let i = 0; i < n; i++) meanU += us[i];
  meanU /= n;

  let ssRes = 0;
  let ssTot = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(-a * (rs[i] - r0));
    const pred = De * (1 - e) * (1 - e) + offset;
    const err = pred - us[i];
    ssRes += err * err;
    ssTot += (us[i] - meanU) * (us[i] - meanU);
  }
  const rSquared = ssTot > 1e-9 ? Math.max(0, 1 - ssRes / ssTot) : 0;
  const rmseEv = Math.sqrt(ssRes / n);

  return {
    r0,
    De,
    a,
    k: 2 * a * a * De,
    rSquared,
    rmseEv,
    sampleCount: n,
  };
}

function solveLinearSystem4(A: number[][], b: number[]): number[] | null {
  const M = A.map((row, idx) => [...row, b[idx]]);
  for (let col = 0; col < 4; col++) {
    let pivot = col;
    for (let row = col + 1; row < 4; row++) {
      if (Math.abs(M[row][col]) > Math.abs(M[pivot][col])) pivot = row;
    }
    if (Math.abs(M[pivot][col]) < 1e-12) return null;
    if (pivot !== col) {
      const tmp = M[col];
      M[col] = M[pivot];
      M[pivot] = tmp;
    }
    const diag = M[col][col];
    for (let j = col; j <= 4; j++) M[col][j] /= diag;
    for (let row = 0; row < 4; row++) {
      if (row === col) continue;
      const factor = M[row][col];
      for (let j = col; j <= 4; j++) M[row][j] -= factor * M[col][j];
    }
  }
  return [M[0][4], M[1][4], M[2][4], M[3][4]];
}

/**
 * Compute pair distribution g(r), Boltzmann-inverted U_PMF(r), and fitted Morse potential
 * for a given set of bond distances.
 */
export function discoverPmfAndMorse(
  label: string,
  pairType: 'C-C' | 'Si-C-all' | 'Si@C3' | 'Si@C4' | 'Si-Si',
  rawDists: number[],
  kbtEffEv: number,
  options?: {
    rMin?: number;
    rMax?: number;
    binWidth?: number;
    bucklingDzA?: number;
    priorDe?: number;
    minCountThreshold?: number;
  }
): PmfFitResult {
  const isSiSi = pairType === 'Si-Si';
  const rMin = options?.rMin ?? (isSiSi ? 1.65 : 1.05);
  const rMax = options?.rMax ?? (isSiSi ? 3.05 : 2.35);
  const binWidth = options?.binWidth ?? 0.03;
  const bucklingDzA = options?.bucklingDzA ?? 0;
  const priorDe = options?.priorDe ?? (pairType === 'C-C' ? 5.18 : isSiSi ? 3.24 : 3.45);
  const minCountThreshold = options?.minCountThreshold ?? (pairType === 'C-C' ? 18 : isSiSi ? 2 : 4);

  // Optionally apply 3D buckling de-projection r_3D = sqrt(r_2D^2 + dz^2) for Si@C3
  const dists =
    bucklingDzA > 0
      ? rawDists.map((r) => Math.sqrt(r * r + bucklingDzA * bucklingDzA))
      : rawDists;

  const numBins = Math.round((rMax - rMin) / binWidth);
  const counts = new Float64Array(numBins);
  let meanSum = 0;
  let validCount = 0;

  for (let i = 0; i < dists.length; i++) {
    const d = dists[i];
    if (d >= rMin && d < rMax) {
      const idx = Math.floor((d - rMin) / binWidth);
      if (idx >= 0 && idx < numBins) {
        counts[idx] += 1;
        meanSum += d;
        validCount += 1;
      }
    }
  }

  const meanBondA =
    validCount > 0 ? meanSum / validCount : pairType === 'C-C' ? 1.42 : isSiSi ? 2.35 : 1.76;
  let varSum = 0;
  for (let i = 0; i < dists.length; i++) {
    const d = dists[i];
    if (d >= rMin && d < rMax) {
      varSum += (d - meanBondA) * (d - meanBondA);
    }
  }
  const stdBondA = validCount > 1 ? Math.sqrt(varSum / (validCount - 1)) : 0.12;

  // Mild 3-point binomial smoothing for clean PMF derivatives on sparse Si@C4 / Si-Si subsets
  const smoothCounts = new Float64Array(numBins);
  for (let i = 0; i < numBins; i++) {
    const cL = i > 0 ? counts[i - 1] : counts[i];
    const cC = counts[i];
    const cR = i < numBins - 1 ? counts[i + 1] : counts[i];
    smoothCounts[i] = 0.2 * cL + 0.6 * cC + 0.2 * cR;
  }

  // Convert counts to 2D radial distribution g(r) ~ counts / (2 * pi * r * dr) normalized to peak = 1
  const grRaw = new Float64Array(numBins);
  let maxGr = 0;
  let peakIdx = 0;
  // Restrict peak search to physical covalent window
  const searchMin = pairType === 'C-C' ? 1.25 : isSiSi ? 2.02 : 1.52;
  const searchMax = pairType === 'C-C' ? 1.60 : isSiSi ? 2.72 : 2.12;
  for (let i = 0; i < numBins; i++) {
    const r = rMin + (i + 0.5) * binWidth;
    const g = smoothCounts[i] / (2 * Math.PI * r * binWidth);
    grRaw[i] = g;
    if (r >= searchMin && r <= searchMax && g > maxGr) {
      maxGr = g;
      peakIdx = i;
    }
  }

  const peakR = maxGr > 0 ? rMin + (peakIdx + 0.5) * binWidth : isSiSi ? 2.35 : 1.76;
  const fitWindowHalf = pairType === 'C-C' ? 0.22 : isSiSi ? 0.34 : 0.26;

  const fitRs: number[] = [];
  const fitUs: number[] = [];
  const fitWeights: number[] = [];

  for (let i = 0; i < numBins; i++) {
    const r = rMin + (i + 0.5) * binWidth;
    const gNorm = maxGr > 0 ? grRaw[i] / maxGr : 0;
    if (
      counts[i] >= minCountThreshold &&
      gNorm > 0.20 &&
      Math.abs(r - peakR) <= fitWindowHalf
    ) {
      const uRel = -kbtEffEv * Math.log(gNorm);
      fitRs.push(r);
      fitUs.push(uRel);
      fitWeights.push(Math.sqrt(counts[i]));
    }
  }

  const initK = kbtEffEv / Math.max(0.002, stdBondA * stdBondA);
  const morse = fitMorseToPmf(fitRs, fitUs, fitWeights, peakR, initK, priorDe);

  // Build full sample points with U_PMF shifted so minimum matches -De for direct comparison with U_Morse(r)
  const points: PotentialSamplePoint[] = [];
  for (let i = 0; i < numBins; i++) {
    const r = rMin + (i + 0.5) * binWidth;
    const gNorm = maxGr > 0 ? grRaw[i] / maxGr : 0;
    const hasSupport =
      counts[i] >= minCountThreshold &&
      gNorm > 0.14 &&
      Math.abs(r - peakR) <= fitWindowHalf + 0.06;
    const uPmf = hasSupport ? -kbtEffEv * Math.log(gNorm) - morse.De : null;
    points.push({
      r,
      gr: gNorm,
      uPmf,
      uMorse: evaluateMorseU(r, morse.r0, morse.De, morse.a),
      fMorse: evaluateMorseF(r, morse.r0, morse.De, morse.a),
      count: counts[i],
    });
  }

  return {
    label,
    pairType,
    morse,
    points,
    meanBondA,
    stdBondA,
    bucklingDzA,
  };
}
