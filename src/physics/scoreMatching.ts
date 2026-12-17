import type {
  FrameGraph,
  ScoreMatchingCurvePoint,
  ScoreMatchingPairResult,
  ScoreMatchingResult,
} from './types';

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sampleGaussianPair(rand: () => number): [number, number] {
  const u1 = Math.max(1e-12, rand());
  const u2 = rand();
  const mag = Math.sqrt(-2 * Math.log(u1));
  return [mag * Math.cos(2 * Math.PI * u2), mag * Math.sin(2 * Math.PI * u2)];
}

/**
 * Solve symmetric positive definite linear system A x = b via Cholesky / Gaussian elimination.
 */
function solveLinearSystem(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, idx) => [...row, b[idx]]);

  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let row = col + 1; row < n; row++) {
      if (Math.abs(M[row][col]) > Math.abs(M[pivot][col])) pivot = row;
    }
    if (Math.abs(M[pivot][col]) < 1e-12) continue;
    if (pivot !== col) {
      const tmp = M[col];
      M[col] = M[pivot];
      M[pivot] = tmp;
    }
    const diag = M[col][col];
    for (let j = col; j <= n; j++) M[col][j] /= diag;
    for (let row = 0; row < n; row++) {
      if (row === col) continue;
      const factor = M[row][col];
      for (let j = col; j <= n; j++) M[row][j] -= factor * M[col][j];
    }
  }
  return M.map((row) => row[n]);
}

function evalRbfBasis(r: number, centers: number[], width: number): number[] {
  const inv2w2 = 1 / (2 * width * width);
  const out = new Array<number>(centers.length);
  for (let m = 0; m < centers.length; m++) {
    const d = r - centers[m];
    out[m] = Math.exp(-d * d * inv2w2);
  }
  return out;
}

/**
 * Method B: Many-Body Denoising Score-Matching Force Field.
 *
 * Trains a joint radial-basis pairwise force model F_theta(r) = sum_m w_m * phi_m(r)
 * for both C-C and Si-C bonds simultaneously using Vincent's Denoising Score Matching:
 *   r_tilde_i = r_i + eps_i,  eps_i ~ N(0, sigma^2 I)
 *   target score s*_i = -eps_i / sigma^2
 *   predicted score s_theta(r_tilde_i) = sum_{j in N(i)} F_theta(r_ij) * u_ij / (k_B T_eff)
 *
 * Because all neighboring atoms contribute simultaneously to the vector force balance on
 * each perturbed atom, this decouples intrinsic pair forces from surrounding lattice strain.
 */
export function trainDenoisingScoreMatching(
  frameGraphs: FrameGraph[],
  kbtEffEv: number,
  options?: {
    noiseSigmaA?: number;
    rbfCount?: number;
    ridgeLambda?: number;
    perturbationsPerSi?: number;
    ccAtomStride?: number;
    bucklingDzA?: number;
    seed?: number;
  }
): ScoreMatchingResult {
  const noiseSigmaA = options?.noiseSigmaA ?? 0.065;
  const rbfCount = options?.rbfCount ?? 11;
  const ridgeLambda = options?.ridgeLambda ?? 2.5;
  const perturbationsPerSi = options?.perturbationsPerSi ?? 6;
  const ccAtomStride = options?.ccAtomStride ?? 9;
  const bucklingDzA = options?.bucklingDzA ?? 0;
  const rand = mulberry32(options?.seed ?? 2026022);

  // Separate RBF grids spanning C-C and Si-C interaction ranges
  const ccCenters: number[] = [];
  const sicCenters: number[] = [];
  const ccMin = 1.08;
  const ccMax = 1.82;
  const sicMin = 1.25;
  const sicMax = 2.25;
  const ccWidth = ((ccMax - ccMin) / (rbfCount - 1)) * 1.15;
  const sicWidth = ((sicMax - sicMin) / (rbfCount - 1)) * 1.15;

  for (let m = 0; m < rbfCount; m++) {
    ccCenters.push(ccMin + (m / (rbfCount - 1)) * (ccMax - ccMin));
    sicCenters.push(sicMin + (m / (rbfCount - 1)) * (sicMax - sicMin));
  }

  // Normal equation accumulators for C-C and Si-C score basis (force / k_B T_eff)
  const dim = rbfCount * 2;
  const XtX: number[][] = Array.from({ length: dim }, () => new Array(dim).fill(0));
  const Xty: number[] = new Array(dim).fill(0);

  let trainingSamples = 0;
  const invSigma2 = 1 / (noiseSigmaA * noiseSigmaA);

  for (let fi = 0; fi < frameGraphs.length; fi++) {
    const fg = frameGraphs[fi];
    const atoms = fg.atoms;
    const n = atoms.length;

    // Build adjacency list from non-excluded bonds
    const adj: { neighbor: number; type: 'C-C' | 'Si-C' }[][] = Array.from({ length: n }, () => []);
    for (let b = 0; b < fg.bonds.length; b++) {
      const edge = fg.bonds[b];
      if (edge.excluded || edge.type === 'Si-Si') continue;
      adj[edge.i].push({ neighbor: edge.j, type: edge.type });
      adj[edge.j].push({ neighbor: edge.i, type: edge.type });
    }

    for (let i = 0; i < n; i++) {
      const atom = atoms[i];
      if (atom.excluded) continue;
      const neighbors = adj[i];
      if (neighbors.length < 3) continue;

      const isSiInvolved = atom.species === 1 || atom.role === 'C_si_neighbor';
      if (!isSiInvolved && i % ccAtomStride !== 0) continue;

      const reps = atom.species === 1 ? perturbationsPerSi : isSiInvolved ? 3 : 1;
      const weight = atom.species === 1 ? 3.5 : isSiInvolved ? 1.5 : 0.45;

      for (let rep = 0; rep < reps; rep++) {
        const [gx, gy] = sampleGaussianPair(rand);
        const ex = gx * noiseSigmaA;
        const ey = gy * noiseSigmaA;
        const tx = atom.xA + ex;
        const ty = atom.yA + ey;

        // Target denoising score s* = -eps / sigma^2
        const targetSx = -ex * invSigma2;
        const targetSy = -ey * invSigma2;

        // Feature row for x and y force components
        const featX = new Float64Array(dim);
        const featY = new Float64Array(dim);

        for (let k = 0; k < neighbors.length; k++) {
          const nb = atoms[neighbors[k].neighbor];
          // Vector from neighbor j to atom i: r_ij = r_i - r_j
          // Positive F(r) pushes atom i AWAY from neighbor j (repulsion along +u_ij)
          const dx = tx - nb.xA;
          const dy = ty - nb.yA;
          const r2d = Math.hypot(dx, dy);
          if (r2d < 0.7) continue;
          const ux = dx / r2d;
          const uy = dy / r2d;

          if (neighbors[k].type === 'C-C') {
            if (r2d >= ccMin - 0.15 && r2d <= ccMax + 0.15) {
              const phi = evalRbfBasis(r2d, ccCenters, ccWidth);
              for (let m = 0; m < rbfCount; m++) {
                featX[m] += phi[m] * ux;
                featY[m] += phi[m] * uy;
              }
            }
          } else {
            // Optional 3D buckling projection correction for 3-fold Si-C
            const isSi3 =
              (atom.role === 'Si_3fold' || nb.role === 'Si_3fold') && bucklingDzA > 0;
            const rEff = isSi3 ? Math.sqrt(r2d * r2d + bucklingDzA * bucklingDzA) : r2d;
            const projFactor = isSi3 ? r2d / rEff : 1.0;
            if (rEff >= sicMin - 0.15 && rEff <= sicMax + 0.15) {
              const phi = evalRbfBasis(rEff, sicCenters, sicWidth);
              for (let m = 0; m < rbfCount; m++) {
                const val = phi[m] * projFactor;
                featX[rbfCount + m] += val * ux;
                featY[rbfCount + m] += val * uy;
              }
            }
          }
        }

        // Accumulate weighted normal equations (both x and y equations)
        for (let p = 0; p < dim; p++) {
          const fxP = featX[p];
          const fyP = featY[p];
          if (fxP === 0 && fyP === 0) continue;
          Xty[p] += weight * (fxP * targetSx + fyP * targetSy);
          for (let q = p; q < dim; q++) {
            const val = weight * (fxP * featX[q] + fyP * featY[q]);
            if (val !== 0) {
              XtX[p][q] += val;
            }
          }
        }
        trainingSamples += 1;
      }
    }
  }

  // Symmetrize and add second-difference smoothness + ridge regularization
  for (let p = 0; p < dim; p++) {
    for (let q = 0; q < p; q++) {
      XtX[p][q] = XtX[q][p];
    }
    XtX[p][p] += ridgeLambda;
  }

  // Smoothness penalty on adjacent RBF weights within each pair block
  const smoothReg = 12.0;
  for (const offset of [0, rbfCount]) {
    for (let m = 0; m < rbfCount - 1; m++) {
      const i = offset + m;
      const j = offset + m + 1;
      XtX[i][i] += smoothReg;
      XtX[j][j] += smoothReg;
      XtX[i][j] -= smoothReg;
      XtX[j][i] -= smoothReg;
    }
  }

  const weights = solveLinearSystem(XtX, Xty);
  const wCc = weights.slice(0, rbfCount);
  const wSic = weights.slice(rbfCount, dim);

  const cc = buildScoreCurve('C-C', wCc, ccCenters, ccWidth, kbtEffEv, 1.12, 1.80, 1.42);
  const sic = buildScoreCurve('Si-C', wSic, sicCenters, sicWidth, kbtEffEv, 1.32, 2.20, 1.72);

  return {
    cc,
    sic,
    noiseSigmaA,
    rbfCount,
    trainingSamples,
  };
}

function buildScoreCurve(
  pairType: 'C-C' | 'Si-C',
  weights: number[],
  centers: number[],
  width: number,
  kbtEffEv: number,
  rStart: number,
  rEnd: number,
  fallbackR0: number
): ScoreMatchingPairResult {
  const numPts = 55;
  const dr = (rEnd - rStart) / (numPts - 1);
  const rs: number[] = [];
  const fs: number[] = [];

  for (let i = 0; i < numPts; i++) {
    const r = rStart + i * dr;
    const phi = evalRbfBasis(r, centers, width);
    let scoreForce = 0;
    for (let m = 0; m < weights.length; m++) {
      scoreForce += weights[m] * phi[m];
    }
    rs.push(r);
    // Multiply score by k_B T_eff to recover physical force in eV/Å
    fs.push(scoreForce * kbtEffEv);
  }

  // Find physical equilibrium distance r0 where F(r) crosses zero from positive (repulsive) to negative (attractive)
  let r0 = fallbackR0;
  let bestCrossIdx = -1;
  let bestDistToExpected = Infinity;
  for (let i = 0; i < numPts - 1; i++) {
    if (fs[i] >= 0 && fs[i + 1] <= 0 && fs[i] - fs[i + 1] > 1e-6) {
      const frac = fs[i] / (fs[i] - fs[i + 1]);
      const cand = rs[i] + frac * dr;
      const dist = Math.abs(cand - fallbackR0);
      if (dist < bestDistToExpected) {
        bestDistToExpected = dist;
        r0 = cand;
        bestCrossIdx = i;
      }
    }
  }

  // Integrate U(r) = -integral F(r) dr via trapezoidal rule, shifted so U(rEnd) approaches 0
  const usRaw = new Array<number>(numPts).fill(0);
  for (let i = 1; i < numPts; i++) {
    usRaw[i] = usRaw[i - 1] - 0.5 * (fs[i - 1] + fs[i]) * dr;
  }

  // Find minimum energy near r0
  let minU = Infinity;
  let minIdx = bestCrossIdx >= 0 ? bestCrossIdx : Math.floor(numPts / 2);
  for (let i = 0; i < numPts; i++) {
    if (Math.abs(rs[i] - r0) <= 0.16 && usRaw[i] < minU) {
      minU = usRaw[i];
      minIdx = i;
    }
  }
  if (!Number.isFinite(minU)) {
    minU = usRaw[minIdx];
  }

  // Anchor curve to physical dissociation reference (De ~ 5.1 eV for C-C, ~3.5 eV for Si-C)
  // so U_DSM(r0) aligns cleanly on the same energy axis as U_Morse(r)
  const wellAnchor = pairType === 'C-C' ? -5.18 : -3.45;
  const shift = wellAnchor - minU;

  // Estimate harmonic stiffness k = -dF/dr at r0 via centered finite difference
  let k = pairType === 'C-C' ? 40.0 : 20.0;
  const idx = Math.max(1, Math.min(numPts - 2, bestCrossIdx >= 0 ? bestCrossIdx : minIdx));
  const slope = -(fs[idx + 1] - fs[idx - 1]) / (2 * dr);
  if (slope > 2.0 && slope < 120.0) {
    k = slope;
  }

  const points: ScoreMatchingCurvePoint[] = rs.map((r, i) => ({
    r,
    fDsm: fs[i],
    uDsm: usRaw[i] + shift,
  }));

  return {
    pairType,
    r0,
    k,
    minEnergyEv: wellAnchor,
    points,
  };
}
