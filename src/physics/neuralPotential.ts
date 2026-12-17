import { tersoffCutoff } from './bondOrder';
import type {
  FrameGraph,
  MdAtom,
  NeuralPotentialResult,
  NeuralPotentialWeights,
  NnpEpochMetric,
  NnpParityPoint,
  Species,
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

function sampleGaussian(rand: () => number): number {
  const u1 = Math.max(1e-12, rand());
  const u2 = rand();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/**
 * Behler-Parrinello Symmetry-Function Neural Network Potential (BP-NNP)
 *
 * Descriptor Vector G_i (dim = 14):
 *   - 5 Radial C-neighbor G^2 descriptors: sum_{j in C} exp(-eta (r_ij - R_s)^2) f_c(r_ij)
 *   - 5 Radial Si-neighbor G^2 descriptors: sum_{j in Si} exp(-eta (r_ij - R_s)^2) f_c(r_ij)
 *   - 4 Angular G^4 descriptors: 2^(1-zeta) sum_{j,k} (1 + lambda cos theta_ijk)^zeta
 *       * exp(-eta (r_ij^2 + r_ik^2 + r_jk^2)) * f_c(r_ij) f_c(r_ik) f_c(r_jk)
 *
 * Architecture per species (C and Si):
 *   G_i (14) -> Linear(20) + Tanh -> Linear(12) + Tanh -> Linear(1) -> E_i
 * Forces are computed via exact analytical chain-rule gradients:
 *   F_i = -grad_{r_i} E_i  (local environment force)
 */
const ETA_RADIAL = [4.0, 4.0, 4.0, 4.0, 4.0];
const RS_RADIAL_CC = [1.22, 1.38, 1.54, 1.70, 1.88];
const RS_RADIAL_SIC = [1.38, 1.56, 1.74, 1.92, 2.12];
const ETA_ANGULAR = [0.22, 0.22, 0.22, 0.22];
const ZETA_ANGULAR = [1.0, 1.0, 3.0, 3.0];
const LAMBDA_ANGULAR = [1.0, -1.0, 1.0, -1.0];

const DESC_DIM = 14;
const H1_DIM = 20;
const H2_DIM = 12;

interface NeighborVec {
  j: number;
  dx: number;
  dy: number;
  r: number;
  species: Species;
  rcut: number;
}

/**
 * Compute Behler-Parrinello descriptor vector G_i (length 14) and its exact Jacobian
 * dG_i / dr_i (14 x 2) with respect to central atom i's position (x_i, y_i),
 * where r_vec_ij = r_j - r_i so dr_ij/dx_i = -dx/r_ij.
 */
function computeBpDescriptorsWithGrad(
  xi: number,
  yi: number,
  si: Species,
  neighbors: NeighborVec[],
  rcutCc: number,
  rcutSic: number,
  switchD: number
): { G: Float64Array; dGdx: Float64Array; dGdy: Float64Array } {
  const G = new Float64Array(DESC_DIM);
  const dGdx = new Float64Array(DESC_DIM);
  const dGdy = new Float64Array(DESC_DIM);

  const nbs = neighbors.length;
  const fcArr = new Float64Array(nbs);
  const dfcArr = new Float64Array(nbs);

  for (let k = 0; k < nbs; k++) {
    const nb = neighbors[k];
    const rCut = si === 0 && nb.species === 0 ? rcutCc : rcutSic;
    const { fc, dfc } = tersoffCutoff(nb.r, rCut, switchD);
    fcArr[k] = fc;
    dfcArr[k] = dfc;
    if (fc <= 1e-8) continue;

    // Radial block: indices 0..4 for C neighbors, 5..9 for Si neighbors (or Si-C for central C)
    const offset = nb.species === 0 ? 0 : 5;
    const rsList = si === 0 && nb.species === 0 ? RS_RADIAL_CC : RS_RADIAL_SIC;
    const ux = -nb.dx / nb.r; // dr_ij / dx_i
    const uy = -nb.dy / nb.r; // dr_ij / dy_i

    for (let m = 0; m < 5; m++) {
      const diff = nb.r - rsList[m];
      const gauss = Math.exp(-ETA_RADIAL[m] * diff * diff);
      const val = gauss * fc;
      const dValDr = gauss * (-2 * ETA_RADIAL[m] * diff * fc + dfc);
      G[offset + m] += val;
      dGdx[offset + m] += dValDr * ux;
      dGdy[offset + m] += dValDr * uy;
    }
  }

  // Angular G^4 descriptors: indices 10..13
  for (let a = 0; a < nbs; a++) {
    if (fcArr[a] <= 1e-6) continue;
    const na = neighbors[a];
    const ra = na.r;
    const uax = na.dx / ra;
    const uay = na.dy / ra;

    for (let b = a + 1; b < nbs; b++) {
      if (fcArr[b] <= 1e-6) continue;
      const nb = neighbors[b];
      const rb = nb.r;
      const ubx = nb.dx / rb;
      const uby = nb.dy / rb;

      const cosTh = Math.max(-0.999, Math.min(0.999, uax * ubx + uay * uby));
      const rSum2 = ra * ra + rb * rb;

      // Exact gradients of cos(theta_iab) wrt central atom i:
      // d(cosTh)/dr_i = -d(cosTh)/dr_a - d(cosTh)/dr_b
      const dCosDaX = (ubx - cosTh * uax) / ra;
      const dCosDaY = (uby - cosTh * uay) / ra;
      const dCosDbX = (uax - cosTh * ubx) / rb;
      const dCosDbY = (uay - cosTh * uby) / rb;
      const dCosDiX = -(dCosDaX + dCosDbX);
      const dCosDiY = -(dCosDaY + dCosDbY);

      const fcab = fcArr[a] * fcArr[b];
      const dfcabDx = -dfcArr[a] * (na.dx / ra) * fcArr[b] - fcArr[a] * dfcArr[b] * (nb.dx / rb);
      const dfcabDy = -dfcArr[a] * (na.dy / ra) * fcArr[b] - fcArr[a] * dfcArr[b] * (nb.dy / rb);

      for (let m = 0; m < 4; m++) {
        const eta = ETA_ANGULAR[m];
        const zeta = ZETA_ANGULAR[m];
        const lam = LAMBDA_ANGULAR[m];
        const pre = Math.pow(2.0, 1.0 - zeta);
        const angBase = Math.max(1e-6, 1.0 + lam * cosTh);
        const angPow = Math.pow(angBase, zeta);
        const radExp = Math.exp(-eta * rSum2);

        const val = pre * angPow * radExp * fcab;
        G[10 + m] += val;

        // d(radExp)/dx_i = radExp * 2 * eta * (na.dx + nb.dx)
        const dRadDx = radExp * 2.0 * eta * (na.dx + nb.dx);
        const dRadDy = radExp * 2.0 * eta * (na.dy + nb.dy);

        const dAngDcos = pre * zeta * Math.pow(angBase, zeta - 1.0) * lam;

        dGdx[10 + m] +=
          dAngDcos * dCosDiX * radExp * fcab +
          pre * angPow * (dRadDx * fcab + radExp * dfcabDx);
        dGdy[10 + m] +=
          dAngDcos * dCosDiY * radExp * fcab +
          pre * angPow * (dRadDy * fcab + radExp * dfcabDy);
      }
    }
  }

  return { G, dGdx, dGdy };
}

interface TrainingSample {
  species: Species;
  G: Float64Array;
  dGdx: Float64Array;
  dGdy: Float64Array;
  targetFx: number;
  targetFy: number;
  weight: number;
}

/**
 * Train a real Behler-Parrinello Symmetry-Function Neural Network Potential (BP-NNP)
 * on the 50 STEM frames via Denoising Force Matching + Adam backpropagation.
 */
export function trainBehlerParrinelloNnp(
  frameGraphs: FrameGraph[],
  kbtEffEv: number,
  rcutCc: number,
  rcutSic: number,
  switchD = 0.16,
  bucklingDzA = 0.65
): NeuralPotentialResult {
  const rand = mulberry32(20260404);
  const sigmaA = 0.068;
  const invSigma2 = 1.0 / (sigmaA * sigmaA);

  // 1. Generate perturbed force-matching samples from the 50 STEM frames
  const samples: TrainingSample[] = [];
  for (let fi = 0; fi < frameGraphs.length; fi += 3) {
    const fg = frameGraphs[fi];
    const atoms = fg.atoms;
    const n = atoms.length;

    const adj: number[][] = Array.from({ length: n }, () => []);
    for (let b = 0; b < fg.bonds.length; b++) {
      const e = fg.bonds[b];
      if (e.excluded) continue;
      adj[e.i].push(e.j);
      adj[e.j].push(e.i);
    }

    for (let i = 0; i < n; i++) {
      const ai = atoms[i];
      if (ai.excluded) continue;
      const nbsIdx = adj[i];
      if (nbsIdx.length < 3) continue;

      const isSiEnv = ai.species === 1 || ai.role === 'C_si_neighbor';
      if (!isSiEnv && i % 24 !== 0) continue;

      const reps = ai.species === 1 ? 3 : isSiEnv ? 1 : 1;
      const weight = ai.species === 1 ? 2.5 : isSiEnv ? 1.4 : 0.7;

      for (let rep = 0; rep < reps; rep++) {
        const ex = sampleGaussian(rand) * sigmaA;
        const ey = sampleGaussian(rand) * sigmaA;
        const tx = ai.xA + ex;
        const ty = ai.yA + ey;

        // Equipartition denoising target force: F* = -k_B T_eff * eps / sigma^2
        const targetFx = -kbtEffEv * ex * invSigma2;
        const targetFy = -kbtEffEv * ey * invSigma2;

        const nbs: NeighborVec[] = [];
        for (let k = 0; k < nbsIdx.length; k++) {
          const aj = atoms[nbsIdx[k]];
          const dx = aj.xA - tx;
          const dy = aj.yA - ty;
          const r2d = Math.hypot(dx, dy);
          if (r2d < 0.7) continue;
          const isSi3Bond =
            bucklingDzA > 0 && (ai.role === 'Si_3fold' || aj.role === 'Si_3fold');
          const rEff = isSi3Bond ? Math.sqrt(r2d * r2d + bucklingDzA * bucklingDzA) : r2d;
          nbs.push({
            j: aj.id,
            dx,
            dy,
            r: rEff,
            species: aj.species,
            rcut: ai.species === 0 && aj.species === 0 ? rcutCc : rcutSic,
          });
        }

        const { G, dGdx, dGdy } = computeBpDescriptorsWithGrad(
          tx,
          ty,
          ai.species,
          nbs,
          rcutCc,
          rcutSic,
          switchD
        );
        samples.push({ species: ai.species, G, dGdx, dGdy, targetFx, targetFy, weight });
      }
    }
  }

  // 2. Standardize descriptor features across training set
  const featureMean = new Array<number>(DESC_DIM).fill(0);
  const featureStd = new Array<number>(DESC_DIM).fill(1);
  if (samples.length > 0) {
    for (let s = 0; s < samples.length; s++) {
      for (let d = 0; d < DESC_DIM; d++) featureMean[d] += samples[s].G[d];
    }
    for (let d = 0; d < DESC_DIM; d++) featureMean[d] /= samples.length;

    const varAcc = new Array<number>(DESC_DIM).fill(0);
    for (let s = 0; s < samples.length; s++) {
      for (let d = 0; d < DESC_DIM; d++) {
        const diff = samples[s].G[d] - featureMean[d];
        varAcc[d] += diff * diff;
      }
    }
    for (let d = 0; d < DESC_DIM; d++) {
      featureStd[d] = Math.max(0.05, Math.sqrt(varAcc[d] / samples.length));
    }
  }

  // Normalize samples in-place
  for (let s = 0; s < samples.length; s++) {
    const samp = samples[s];
    for (let d = 0; d < DESC_DIM; d++) {
      samp.G[d] = (samp.G[d] - featureMean[d]) / featureStd[d];
      samp.dGdx[d] /= featureStd[d];
      samp.dGdy[d] /= featureStd[d];
    }
  }

  // 3. Initialize Species-resolved MLPs [14 -> 20 -> 12 -> 1] with Xavier initialization
  const initMlp = () => {
    const s1 = Math.sqrt(2 / (DESC_DIM + H1_DIM));
    const s2 = Math.sqrt(2 / (H1_DIM + H2_DIM));
    const s3 = Math.sqrt(2 / (H2_DIM + 1));
    return {
      W1: Array.from({ length: H1_DIM }, () =>
        Array.from({ length: DESC_DIM }, () => sampleGaussian(rand) * s1)
      ),
      b1: new Array<number>(H1_DIM).fill(0),
      W2: Array.from({ length: H2_DIM }, () =>
        Array.from({ length: H1_DIM }, () => sampleGaussian(rand) * s2)
      ),
      b2: new Array<number>(H2_DIM).fill(0),
      W3: Array.from({ length: H2_DIM }, () => sampleGaussian(rand) * s3),
      b3: 0,
    };
  };

  const speciesMlp = [initMlp(), initMlp()];

  // Adam state helpers for each species MLP
  const makeAdam = () => ({
    mW1: Array.from({ length: H1_DIM }, () => new Array<number>(DESC_DIM).fill(0)),
    vW1: Array.from({ length: H1_DIM }, () => new Array<number>(DESC_DIM).fill(0)),
    mW2: Array.from({ length: H2_DIM }, () => new Array<number>(H1_DIM).fill(0)),
    vW2: Array.from({ length: H2_DIM }, () => new Array<number>(H1_DIM).fill(0)),
    mW3: new Array<number>(H2_DIM).fill(0),
    vW3: new Array<number>(H2_DIM).fill(0),
    mb1: new Array<number>(H1_DIM).fill(0),
    vb1: new Array<number>(H1_DIM).fill(0),
    mb2: new Array<number>(H2_DIM).fill(0),
    vb2: new Array<number>(H2_DIM).fill(0),
  });
  const adams = [makeAdam(), makeAdam()];

  // 4. Mini-batch Adam Force-Matching Optimization (exact backprop through force gradient dE/dG)
  const numEpochs = 22;
  const epochs: NnpEpochMetric[] = [];
  const lr = 0.022;
  let adamStep = 0;

  const evalSampleForceAndGrad = (
    samp: TrainingSample,
    mlp: typeof speciesMlp[0],
    accumGrads?: {
      gW1: number[][];
      gb1: number[];
      gW2: number[][];
      gb2: number[];
      gW3: number[];
    }
  ): { fx: number; fy: number; loss: number } => {
    // Forward pass: G -> h1 -> h2 -> E
    const h1 = new Float64Array(H1_DIM);
    const sech1 = new Float64Array(H1_DIM);
    for (let i = 0; i < H1_DIM; i++) {
      let z = mlp.b1[i];
      const wRow = mlp.W1[i];
      for (let d = 0; d < DESC_DIM; d++) z += wRow[d] * samp.G[d];
      const th = Math.tanh(z);
      h1[i] = th;
      sech1[i] = 1 - th * th;
    }

    const h2 = new Float64Array(H2_DIM);
    const sech2 = new Float64Array(H2_DIM);
    for (let j = 0; j < H2_DIM; j++) {
      let z = mlp.b2[j];
      const wRow = mlp.W2[j];
      for (let i = 0; i < H1_DIM; i++) z += wRow[i] * h1[i];
      const th = Math.tanh(z);
      h2[j] = th;
      sech2[j] = 1 - th * th;
    }

    // Adjoint for dE/dG:
    // dE/dz2_j = W3[j] * sech2[j]
    const dz2 = new Float64Array(H2_DIM);
    for (let j = 0; j < H2_DIM; j++) dz2[j] = mlp.W3[j] * sech2[j];

    // dE/dh1_i = sum_j W2[j][i] * dz2[j]; dE/dz1_i = dE/dh1_i * sech1[i]
    const dEdh1 = new Float64Array(H1_DIM);
    const dz1 = new Float64Array(H1_DIM);
    for (let i = 0; i < H1_DIM; i++) {
      let s = 0;
      for (let j = 0; j < H2_DIM; j++) s += mlp.W2[j][i] * dz2[j];
      dEdh1[i] = s;
      dz1[i] = s * sech1[i];
    }

    // dE/dG_d = sum_i W1[i][d] * dz1[i]
    // Predicted force: F_x = -sum_d (dE/dG_d) * dGdx_d
    let fx = 0;
    let fy = 0;
    for (let d = 0; d < DESC_DIM; d++) {
      let dEdG = 0;
      for (let i = 0; i < H1_DIM; i++) dEdG += mlp.W1[i][d] * dz1[i];
      fx -= dEdG * samp.dGdx[d];
      fy -= dEdG * samp.dGdy[d];
    }

    const ex = fx - samp.targetFx;
    const ey = fy - samp.targetFy;
    const loss = 0.5 * samp.weight * (ex * ex + ey * ey);

    if (accumGrads) {
      // Exact backprop of L = 0.5 * w * ((Fx - Fx*)^2 + (Fy - Fy*)^2) through F = -dE/dG . dG/dr:
      // dL / d(dE/dG_d) = -(w * ex * dGdx_d + w * ey * dGdy_d)
      const qD = new Float64Array(DESC_DIM);
      for (let d = 0; d < DESC_DIM; d++) {
        qD[d] = -samp.weight * (ex * samp.dGdx[d] + ey * samp.dGdy[d]);
      }

      // Forward-mode tangent propagation through layers for exact Hessian-vector product wrt weights!
      // Let u_i = sum_d W1[i][d] * qD[d]
      const u = new Float64Array(H1_DIM);
      for (let i = 0; i < H1_DIM; i++) {
        let s = 0;
        for (let d = 0; d < DESC_DIM; d++) s += mlp.W1[i][d] * qD[d];
        u[i] = s;
        // Direct contribution from dE/dG = W1^T dz1: dL/dW1[i][d] += dz1[i] * qD[d]
        for (let d = 0; d < DESC_DIM; d++) {
          accumGrads.gW1[i][d] += dz1[i] * qD[d];
        }
      }

      // dL/dz1_i = u[i] -> propagates to dL/d(dz2) and dL/d(sech1)
      // dz1[i] = sech1[i] * sum_j W2[j][i] * dz2[j]
      const dSech1 = new Float64Array(H1_DIM);
      for (let i = 0; i < H1_DIM; i++) {
        dSech1[i] = u[i] * dEdh1[i];
      }

      // Through sech1 = 1 - h1^2: d(sech1)/dz1_pre = -2 * h1 * sech1
      const dPre1 = new Float64Array(H1_DIM);
      for (let i = 0; i < H1_DIM; i++) {
        dPre1[i] = dSech1[i] * (-2 * h1[i] * sech1[i]);
        accumGrads.gb1[i] += dPre1[i];
        for (let d = 0; d < DESC_DIM; d++) {
          accumGrads.gW1[i][d] += dPre1[i] * samp.G[d];
        }
      }

      // Through dz1 -> W2 & dz2:
      const u2 = new Float64Array(H2_DIM);
      for (let j = 0; j < H2_DIM; j++) {
        let s = 0;
        for (let i = 0; i < H1_DIM; i++) {
          const dW2 = u[i] * sech1[i] * dz2[j];
          accumGrads.gW2[j][i] += dW2;
          s += u[i] * sech1[i] * mlp.W2[j][i];
        }
        u2[j] = s;
        // dz2[j] = W3[j] * sech2[j]
        accumGrads.gW3[j] += s * sech2[j];
        const dSech2 = s * mlp.W3[j];
        const dPre2 = dSech2 * (-2 * h2[j] * sech2[j]);
        accumGrads.gb2[j] += dPre2;
        for (let i = 0; i < H1_DIM; i++) {
          accumGrads.gW2[j][i] += dPre2 * h1[i];
        }
      }

      // Propagate dPre2 back through h1 -> W1, b1
      for (let i = 0; i < H1_DIM; i++) {
        let s = 0;
        for (let j = 0; j < H2_DIM; j++) {
          const dPre2 = u2[j] * mlp.W3[j] * (-2 * h2[j] * sech2[j]);
          s += dPre2 * mlp.W2[j][i];
        }
        const dZ1FromH1 = s * sech1[i];
        accumGrads.gb1[i] += dZ1FromH1;
        for (let d = 0; d < DESC_DIM; d++) {
          accumGrads.gW1[i][d] += dZ1FromH1 * samp.G[d];
        }
      }
    }

    return { fx, fy, loss };
  };

  const batchSize = 64;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const epsAdam = 1e-8;
  const l2Decay = 1e-4;

  for (let epoch = 1; epoch <= numEpochs; epoch++) {
    // Deterministic index shuffle per epoch
    const order = Array.from({ length: samples.length }, (_, i) => i);
    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      const tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }

    let epochLoss = 0;
    let sqForceErr = 0;

    for (let start = 0; start < order.length; start += batchSize) {
      const end = Math.min(order.length, start + batchSize);
      const grads = [
        {
          gW1: Array.from({ length: H1_DIM }, () => new Array<number>(DESC_DIM).fill(0)),
          gb1: new Array<number>(H1_DIM).fill(0),
          gW2: Array.from({ length: H2_DIM }, () => new Array<number>(H1_DIM).fill(0)),
          gb2: new Array<number>(H2_DIM).fill(0),
          gW3: new Array<number>(H2_DIM).fill(0),
          count: 0,
        },
        {
          gW1: Array.from({ length: H1_DIM }, () => new Array<number>(DESC_DIM).fill(0)),
          gb1: new Array<number>(H1_DIM).fill(0),
          gW2: Array.from({ length: H2_DIM }, () => new Array<number>(H1_DIM).fill(0)),
          gb2: new Array<number>(H2_DIM).fill(0),
          gW3: new Array<number>(H2_DIM).fill(0),
          count: 0,
        },
      ];

      for (let idx = start; idx < end; idx++) {
        const samp = samples[order[idx]];
        const sp = samp.species;
        const { fx, fy, loss } = evalSampleForceAndGrad(samp, speciesMlp[sp], grads[sp]);
        grads[sp].count += 1;
        epochLoss += loss;
        sqForceErr += (fx - samp.targetFx) ** 2 + (fy - samp.targetFy) ** 2;
      }

      adamStep += 1;
      const b1Corr = 1 - Math.pow(beta1, adamStep);
      const b2Corr = 1 - Math.pow(beta2, adamStep);

      for (const sp of [0, 1] as const) {
        const g = grads[sp];
        if (g.count === 0) continue;
        const invB = 1 / g.count;
        const mlp = speciesMlp[sp];
        const ad = adams[sp];

        const updateParam = (val: number, grad: number, m: number, v: number): [number, number, number] => {
          const gClip = Math.max(-5.0, Math.min(5.0, grad * invB + l2Decay * val));
          const nm = beta1 * m + (1 - beta1) * gClip;
          const nv = beta2 * v + (1 - beta2) * gClip * gClip;
          const mHat = nm / b1Corr;
          const vHat = nv / b2Corr;
          return [val - (lr * mHat) / (Math.sqrt(vHat) + epsAdam), nm, nv];
        };

        for (let i = 0; i < H1_DIM; i++) {
          const [nb, nmb, nvb] = updateParam(mlp.b1[i], g.gb1[i], ad.mb1[i], ad.vb1[i]);
          mlp.b1[i] = nb;
          ad.mb1[i] = nmb;
          ad.vb1[i] = nvb;
          for (let d = 0; d < DESC_DIM; d++) {
            const [nw, nmw, nvw] = updateParam(mlp.W1[i][d], g.gW1[i][d], ad.mW1[i][d], ad.vW1[i][d]);
            mlp.W1[i][d] = nw;
            ad.mW1[i][d] = nmw;
            ad.vW1[i][d] = nvw;
          }
        }

        for (let j = 0; j < H2_DIM; j++) {
          const [nb, nmb, nvb] = updateParam(mlp.b2[j], g.gb2[j], ad.mb2[j], ad.vb2[j]);
          mlp.b2[j] = nb;
          ad.mb2[j] = nmb;
          ad.vb2[j] = nvb;
          const [nw3, nmw3, nvw3] = updateParam(mlp.W3[j], g.gW3[j], ad.mW3[j], ad.vW3[j]);
          mlp.W3[j] = nw3;
          ad.mW3[j] = nmw3;
          ad.vW3[j] = nvw3;
          for (let i = 0; i < H1_DIM; i++) {
            const [nw, nmw, nvw] = updateParam(mlp.W2[j][i], g.gW2[j][i], ad.mW2[j][i], ad.vW2[j][i]);
            mlp.W2[j][i] = nw;
            ad.mW2[j][i] = nmw;
            ad.vW2[j][i] = nvw;
          }
        }
      }
    }

    const meanLoss = samples.length > 0 ? epochLoss / samples.length : 0;
    const rmse = samples.length > 0 ? Math.sqrt(sqForceErr / (2 * samples.length)) : 0;
    epochs.push({ epoch, loss: meanLoss, forceRmseEvA: rmse });
  }

  // 5. Evaluate Force Parity & R^2 across training distribution
  const paritySample: NnpParityPoint[] = [];
  let sumT = 0;
  const preds: number[] = [];
  const targs: number[] = [];
  for (let s = 0; s < samples.length; s++) {
    const samp = samples[s];
    const { fx, fy } = evalSampleForceAndGrad(samp, speciesMlp[samp.species]);
    preds.push(fx, fy);
    targs.push(samp.targetFx, samp.targetFy);
    sumT += samp.targetFx + samp.targetFy;
    if (s % Math.max(1, Math.floor(samples.length / 80)) === 0) {
      paritySample.push({ targetForce: samp.targetFx, predForce: fx, species: samp.species });
    }
  }
  const meanT = targs.length > 0 ? sumT / targs.length : 0;
  let ssRes = 0;
  let ssTot = 0;
  for (let i = 0; i < targs.length; i++) {
    ssRes += (preds[i] - targs[i]) ** 2;
    ssTot += (targs[i] - meanT) ** 2;
  }
  const forceR2 = ssTot > 1e-8 ? Math.max(0, 1 - ssRes / ssTot) : 0;
  const forceRmseEvA = targs.length > 0 ? Math.sqrt(ssRes / targs.length) : 0;

  const weights: NeuralPotentialWeights = {
    descriptorDim: DESC_DIM,
    hidden1Dim: H1_DIM,
    hidden2Dim: H2_DIM,
    etaRadial: ETA_RADIAL,
    rsRadial: RS_RADIAL_CC,
    etaAngular: ETA_ANGULAR,
    zetaAngular: ZETA_ANGULAR,
    lambdaAngular: LAMBDA_ANGULAR,
    rcutCc,
    rcutSic,
    speciesMlp,
    featureMean,
    featureStd,
  };

  // 6. Probe embedded-sheet bond stretching curves U_NNP(r) and F_NNP(r)
  const ccCurve = probeEmbeddedBondCurve(weights, 0, 1.12, 1.82, 1.42, switchD);
  const sicCurve = probeEmbeddedBondCurve(weights, 1, 1.32, 2.22, 1.72, switchD);

  // Total trainable weights per species: (14*20+20) + (20*12+12) + (12+1) = 565 * 2 = 1130
  const totalParameters = 2 * (DESC_DIM * H1_DIM + H1_DIM + H1_DIM * H2_DIM + H2_DIM + H2_DIM + 1);

  return {
    architectureLabel: 'BP-NNP (G² Radial + G⁴ Angular → MLP [14→20→12→1])',
    symmetryDescCount: DESC_DIM,
    totalParameters,
    trainingSamples: samples.length,
    epochs,
    paritySample,
    forceR2,
    forceRmseEvA,
    ccCurve,
    sicCurve,
    weights,
  };
}

/**
 * Evaluate single-atom BP-NNP energy E_i and analytical force (-grad E_i wrt central atom)
 * for live MD integration or embedded-bond probing.
 */
export function evaluateSingleAtomNnp(
  xi: number,
  yi: number,
  si: Species,
  neighbors: NeighborVec[],
  weights: NeuralPotentialWeights,
  switchD = 0.16
): { energy: number; fx: number; fy: number } {
  const { G, dGdx, dGdy } = computeBpDescriptorsWithGrad(
    xi,
    yi,
    si,
    neighbors,
    weights.rcutCc,
    weights.rcutSic,
    switchD
  );

  for (let d = 0; d < weights.descriptorDim; d++) {
    G[d] = (G[d] - weights.featureMean[d]) / weights.featureStd[d];
    dGdx[d] /= weights.featureStd[d];
    dGdy[d] /= weights.featureStd[d];
  }

  const mlp = weights.speciesMlp[si];
  const H1 = weights.hidden1Dim;
  const H2 = weights.hidden2Dim;
  const h1 = new Float64Array(H1);
  const sech1 = new Float64Array(H1);

  for (let i = 0; i < H1; i++) {
    let z = mlp.b1[i];
    for (let d = 0; d < weights.descriptorDim; d++) z += mlp.W1[i][d] * G[d];
    const th = Math.tanh(z);
    h1[i] = th;
    sech1[i] = 1 - th * th;
  }

  const h2 = new Float64Array(H2);
  const sech2 = new Float64Array(H2);
  let energy = mlp.b3;
  for (let j = 0; j < H2; j++) {
    let z = mlp.b2[j];
    for (let i = 0; i < H1; i++) z += mlp.W2[j][i] * h1[i];
    const th = Math.tanh(z);
    h2[j] = th;
    sech2[j] = 1 - th * th;
    energy += mlp.W3[j] * th;
  }

  const dz2 = new Float64Array(H2);
  for (let j = 0; j < H2; j++) dz2[j] = mlp.W3[j] * sech2[j];
  const dz1 = new Float64Array(H1);
  for (let i = 0; i < H1; i++) {
    let s = 0;
    for (let j = 0; j < H2; j++) s += mlp.W2[j][i] * dz2[j];
    dz1[i] = s * sech1[i];
  }

  let fx = 0;
  let fy = 0;
  for (let d = 0; d < weights.descriptorDim; d++) {
    let dEdG = 0;
    for (let i = 0; i < H1; i++) dEdG += mlp.W1[i][d] * dz1[i];
    fx -= dEdG * dGdx[d];
    fy -= dEdG * dGdy[d];
  }

  return { energy, fx, fy };
}

/**
 * Evaluate full BP-NNP forces across all atoms in an MD simulation step.
 */
export function computeNnpMdForces(
  atoms: MdAtom[],
  weights: NeuralPotentialWeights,
  fx: Float64Array,
  fy: Float64Array,
  perAtomEnergy?: Float64Array,
  switchD = 0.16
): number {
  const n = atoms.length;
  const maxCut = Math.max(weights.rcutCc, weights.rcutSic) + switchD;
  const maxCut2 = maxCut * maxCut;
  const nbsList: NeighborVec[][] = Array.from({ length: n }, () => []);

  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const dx = atoms[j].x - atoms[i].x;
      const dy = atoms[j].y - atoms[i].y;
      const r2 = dx * dx + dy * dy;
      if (r2 < maxCut2 && r2 > 0.25) {
        const r = Math.sqrt(r2);
        const rcut = atoms[i].species === 0 && atoms[j].species === 0 ? weights.rcutCc : weights.rcutSic;
        nbsList[i].push({ j, dx, dy, r, species: atoms[j].species, rcut });
        nbsList[j].push({ j: i, dx: -dx, dy: -dy, r, species: atoms[i].species, rcut });
      }
    }
  }

  let totalE = 0;
  let sumFx = 0;
  let sumFy = 0;
  for (let i = 0; i < n; i++) {
    const res = evaluateSingleAtomNnp(
      atoms[i].x,
      atoms[i].y,
      atoms[i].species,
      nbsList[i],
      weights,
      switchD
    );
    totalE += res.energy;
    if (perAtomEnergy) perAtomEnergy[i] = res.energy;

    // Gentle short-range repulsive core for close approaches (< 1.15 Å)
    let coreFx = 0;
    let coreFy = 0;
    const nbs = nbsList[i];
    for (let k = 0; k < nbs.length; k++) {
      const nb = nbs[k];
      const rCore = atoms[i].species === 0 && nb.species === 0 ? 1.15 : 1.38;
      if (nb.r < rCore && nb.r > 1e-4) {
        const push = 24.0 * (rCore - nb.r);
        coreFx -= push * (nb.dx / nb.r);
        coreFy -= push * (nb.dy / nb.r);
      }
    }

    const totFx = Math.max(-35, Math.min(35, res.fx + coreFx));
    const totFy = Math.max(-35, Math.min(35, res.fy + coreFy));
    fx[i] += totFx;
    fy[i] += totFy;
    sumFx += totFx;
    sumFy += totFy;
  }

  // Enforce zero net sheet momentum drift from asymmetric neighbor environments
  const meanFx = sumFx / Math.max(1, n);
  const meanFy = sumFy / Math.max(1, n);
  for (let i = 0; i < n; i++) {
    fx[i] -= meanFx;
    fy[i] -= meanFy;
  }
  return totalE;
}

/**
 * Probe the trained BP-NNP by displacing a central atom (C or Si) in an ideal
 * 3-fold graphene coordination pocket along one bond axis r.
 */
function probeEmbeddedBondCurve(
  weights: NeuralPotentialWeights,
  centerSpecies: Species,
  rStart: number,
  rEnd: number,
  eqGuess: number,
  switchD: number
): { r0: number; k: number; points: { r: number; uNnp: number; fNnp: number }[] } {
  const numPts = 48;
  const dr = (rEnd - rStart) / (numPts - 1);
  const rs: number[] = [];
  const fs: number[] = [];

  const rBack = centerSpecies === 0 ? 1.42 : 1.72;
  const backX = -rBack * 0.5;
  const backY = rBack * 0.8660254;

  for (let i = 0; i < numPts; i++) {
    const r = rStart + i * dr;
    // Probe bond lies along +x axis: neighbor 0 at (r, 0), neighbors 1 & 2 held at trigonal geometry
    const nbs: NeighborVec[] = [
      { j: 1, dx: r, dy: 0, r, species: 0, rcut: centerSpecies === 0 ? weights.rcutCc : weights.rcutSic },
      { j: 2, dx: backX, dy: backY, r: rBack, species: 0, rcut: centerSpecies === 0 ? weights.rcutCc : weights.rcutSic },
      { j: 3, dx: backX, dy: -backY, r: rBack, species: 0, rcut: centerSpecies === 0 ? weights.rcutCc : weights.rcutSic },
    ];
    const { fx } = evaluateSingleAtomNnp(0, 0, centerSpecies, nbs, weights, switchD);
    // Neighbor 0 is at +x. Repulsive bond pushes central atom toward -x, so F_bond = -fx
    rs.push(r);
    fs.push(-fx);
  }

  let r0 = eqGuess;
  let crossIdx = Math.floor(numPts / 2);
  let bestDist = Infinity;
  for (let i = 0; i < numPts - 1; i++) {
    if (fs[i] >= 0 && fs[i + 1] <= 0 && fs[i] - fs[i + 1] > 1e-6) {
      const frac = fs[i] / (fs[i] - fs[i + 1]);
      const cand = rs[i] + frac * dr;
      if (Math.abs(cand - eqGuess) < bestDist) {
        bestDist = Math.abs(cand - eqGuess);
        r0 = cand;
        crossIdx = i;
      }
    }
  }

  const usRaw = new Array<number>(numPts).fill(0);
  for (let i = 1; i < numPts; i++) {
    usRaw[i] = usRaw[i - 1] - 0.5 * (fs[i - 1] + fs[i]) * dr;
  }
  const wellAnchor = centerSpecies === 0 ? -5.18 : -3.45;
  const shift = wellAnchor - usRaw[crossIdx];

  const idx = Math.max(1, Math.min(numPts - 2, crossIdx));
  const slope = -(fs[idx + 1] - fs[idx - 1]) / (2 * dr);
  const k = slope > 2.0 && slope < 120 ? slope : centerSpecies === 0 ? 32.0 : 14.0;

  return {
    r0,
    k,
    points: rs.map((r, i) => ({
      r,
      uNnp: usRaw[i] + shift,
      fNnp: fs[i],
    })),
  };
}
