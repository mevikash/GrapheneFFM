import { computeNnpMdForces } from './neuralPotential';
import { evaluateMorseF, evaluateMorseU, KB_EV_PER_K } from './pmfMorse';
import { computeLindsayBroidoForces } from './bondOrder';
import type {
  HistogramBin,
  MdAngleTriplet,
  MdAtom,
  MdBond,
  MdForceEngine,
  MdSimulationState,
  MorseParams,
  NeuralPotentialWeights,
} from './types';

// Conversion factor: 1 eV / (amu * Å^2) = 0.009648533 Å^2 / fs^2
const EV_PER_AMU_TO_A2_FS2 = 0.00964853321;
const MASS_C = 12.011;
const MASS_SI = 28.085;

export const MD_HIST_R_MIN = 1.05;
export const MD_HIST_R_MAX = 2.35;
export const MD_HIST_BINS = 44;
export const MD_ANGLE_MIN = 60;
export const MD_ANGLE_MAX = 160;
export const MD_ANGLE_BINS = 25;

// Sliding history buffer for VACF, VDOS (0-65 THz), and MSD(lag)
const MAX_VEL_HISTORY = 110;
const HISTORY_STRIDE_STEPS = 3; // sample every 3 steps (1.35 fs at dt=0.45 fs -> Nyquist 370 THz)
const posHistoryMap = new WeakMap<MdSimulationState, { x: Float64Array; y: Float64Array }[]>();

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

function sampleNormal(rand: () => number): number {
  const u1 = Math.max(1e-12, rand());
  const u2 = rand();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/**
 * Build a realistic hexagonal Si-doped graphene sheet containing both
 * 3-fold pyramidal substitutional Si (Si@C3, Δz ≈ 0.65 Å) and 4-fold
 * planar divacancy Si (Si@C4, Δz = 0) defects.
 */
export function createSiGrapheneMdState(
  ccMorse: MorseParams,
  sicMorse: MorseParams,
  targetTempK: number,
  seed = 42,
  si3BucklingDzA = 0.65
): MdSimulationState {
  const rand = mulberry32(seed);
  const aCC = Math.max(1.36, Math.min(1.48, ccMorse.r0));
  const dxHex = aCC * Math.sqrt(3);
  const dyHex = aCC * 1.5;

  const cols = 10;
  const rows = 8;

  const rawPoints: { x: number; y: number; gx: number; gy: number; sub: number }[] = [];
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const xOffset = (r % 2) * (dxHex * 0.5);
      const xA = c * dxHex + xOffset;
      const yA = r * dyHex;
      rawPoints.push({ x: xA, y: yA, gx: c, gy: r, sub: 0 });
      rawPoints.push({ x: xA, y: yA + aCC, gx: c, gy: r, sub: 1 });
    }
  }

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const p of rawPoints) {
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }

  const pad = 2.6;
  const boxWidthA = maxX - minX + 2 * pad;
  const boxHeightA = maxY - minY + 2 * pad;

  const atoms: MdAtom[] = [];
  const removedIndices = new Set<number>();

  let divacA = -1;
  let divacB = -1;
  for (let i = 0; i < rawPoints.length; i++) {
    const p = rawPoints[i];
    if (p.gx === 6 && p.gy === 4 && p.sub === 0) divacA = i;
    if (p.gx === 6 && p.gy === 4 && p.sub === 1) divacB = i;
  }
  if (divacA >= 0 && divacB >= 0) {
    removedIndices.add(divacA);
    removedIndices.add(divacB);
  }

  const si3Sites = [
    { gx: 3, gy: 3, sub: 0 },
    { gx: 4, gy: 5, sub: 1 },
    { gx: 7, gy: 2, sub: 0 },
  ];

  const margin = 1.65;
  for (let i = 0; i < rawPoints.length; i++) {
    if (removedIndices.has(i)) continue;
    const p = rawPoints[i];
    const x = p.x - minX + pad;
    const y = p.y - minY + pad;
    const isSi3 = si3Sites.some((s) => s.gx === p.gx && s.gy === p.gy && s.sub === p.sub);
    const fixed =
      x < pad + margin ||
      x > boxWidthA - pad - margin ||
      y < pad + margin ||
      y > boxHeightA - pad - margin;

    atoms.push({
      id: atoms.length,
      x,
      y,
      z: isSi3 ? si3BucklingDzA : 0,
      vx: 0,
      vy: 0,
      x0: x,
      y0: y,
      species: isSi3 ? 1 : 0,
      fixed: isSi3 ? false : fixed,
      defectRole: isSi3 ? 'Si@C3' : 'bulk',
      localEnergyEv: 0,
      localStressMag: 0,
    });
  }

  if (divacA >= 0 && divacB >= 0) {
    const cx = 0.5 * (rawPoints[divacA].x + rawPoints[divacB].x) - minX + pad;
    const cy = 0.5 * (rawPoints[divacA].y + rawPoints[divacB].y) - minY + pad;
    atoms.push({
      id: atoms.length,
      x: cx,
      y: cy,
      z: 0,
      vx: 0,
      vy: 0,
      x0: cx,
      y0: cy,
      species: 1,
      fixed: false,
      defectRole: 'Si@C4',
      localEnergyEv: 0,
      localStressMag: 0,
    });
  }

  const bonds: MdBond[] = [];
  const adj: number[][] = Array.from({ length: atoms.length }, () => []);
  for (let i = 0; i < atoms.length; i++) {
    for (let j = i + 1; j < atoms.length; j++) {
      const d = Math.hypot(atoms[j].x - atoms[i].x, atoms[j].y - atoms[i].y);
      const isSic = atoms[i].species !== atoms[j].species;
      const isSi4 = atoms[i].defectRole === 'Si@C4' || atoms[j].defectRole === 'Si@C4';
      const cut = isSi4 ? aCC * 1.65 : isSic ? aCC * 1.28 : aCC * 1.22;
      if (d <= cut) {
        bonds.push({ i, j, type: isSic ? 'Si-C' : 'C-C' });
        adj[i].push(j);
        adj[j].push(i);
      }
    }
  }

  const angles: MdAngleTriplet[] = [];
  for (let center = 0; center < atoms.length; center++) {
    const nbs = adj[center];
    if (nbs.length < 2) continue;
    const sorted = nbs
      .map((nb) => ({
        nb,
        ang: Math.atan2(atoms[nb].y - atoms[center].y, atoms[nb].x - atoms[center].x),
      }))
      .sort((a, b) => a.ang - b.ang);

    const isSi4 = atoms[center].defectRole === 'Si@C4';
    const kTheta = atoms[center].species === 1 ? 1.85 : 2.6;

    for (let k = 0; k < sorted.length; k++) {
      const a = sorted[k];
      const b = sorted[(k + 1) % sorted.length];
      let diff = b.ang - a.ang;
      if (diff <= 0) diff += 2 * Math.PI;
      if (diff < Math.PI * 0.95) {
        const theta0Rad = isSi4 ? diff : (2 * Math.PI) / 3;
        angles.push({ center, a: a.nb, b: b.nb, theta0Rad, kTheta });
      }
    }
  }

  // Slight steepest-descent pre-relaxation
  for (let relax = 0; relax < 25; relax++) {
    const fx = new Float64Array(atoms.length);
    const fy = new Float64Array(atoms.length);
    computeMorseMdForces(atoms, bonds, angles, ccMorse, sicMorse, fx, fy);
    for (let i = 0; i < atoms.length; i++) {
      if (atoms[i].fixed) continue;
      atoms[i].x += Math.max(-0.04, Math.min(0.04, fx[i] * 0.008));
      atoms[i].y += Math.max(-0.04, Math.min(0.04, fy[i] * 0.008));
      atoms[i].x0 = atoms[i].x;
      atoms[i].y0 = atoms[i].y;
    }
  }

  const kbt = Math.max(0.01, targetTempK * KB_EV_PER_K);
  for (let i = 0; i < atoms.length; i++) {
    if (atoms[i].fixed) continue;
    const mass = atoms[i].species === 1 ? MASS_SI : MASS_C;
    const vSigma = Math.sqrt((kbt / mass) * EV_PER_AMU_TO_A2_FS2);
    atoms[i].vx = sampleNormal(rand) * vSigma;
    atoms[i].vy = sampleNormal(rand) * vSigma;
  }

  const state: MdSimulationState = {
    atoms,
    bonds,
    angles,
    step: 0,
    timeFs: 0,
    temperatureK: targetTempK,
    potentialEnergyEv: 0,
    kineticEnergyEv: 0,
    virialStressEvA2: 0,
    boxWidthA,
    boxHeightA,
    ccHist: new Array(MD_HIST_BINS).fill(0),
    sicHist: new Array(MD_HIST_BINS).fill(0),
    angleHist: new Array(MD_ANGLE_BINS).fill(0),
    sampleFrames: 0,
    energyTrace: [],
    velHistory: [],
    msdTrace: [],
    vacfTrace: [],
    vdosSpectrum: [],
    diffusivityA2PerPs: 0,
    lindemannIndex: 0,
  };
  posHistoryMap.set(state, []);
  return state;
}

function computeMorseMdForces(
  atoms: MdAtom[],
  bonds: MdBond[],
  angles: MdAngleTriplet[],
  ccMorse: MorseParams,
  sicMorse: MorseParams,
  fx: Float64Array,
  fy: Float64Array,
  perAtomEnergy?: Float64Array,
  perAtomStress?: Float64Array
): number {
  let uPot = 0;

  for (let b = 0; b < bonds.length; b++) {
    const { i, j, type } = bonds[b];
    const ai = atoms[i];
    const aj = atoms[j];
    const dx = aj.x - ai.x;
    const dy = aj.y - ai.y;
    const dz = aj.z - ai.z;
    const r = Math.max(0.6, Math.hypot(dx, dy, dz));

    const p = type === 'C-C' ? ccMorse : sicMorse;
    const u = evaluateMorseU(r, p.r0, p.De, p.a);
    const fMag = Math.max(-45, Math.min(45, evaluateMorseF(r, p.r0, p.De, p.a)));
    const fpx = (fMag * dx) / r;
    const fpy = (fMag * dy) / r;

    fx[j] += fpx;
    fy[j] += fpy;
    fx[i] -= fpx;
    fy[i] -= fpy;
    uPot += u;

    if (perAtomEnergy) {
      perAtomEnergy[i] += 0.5 * u;
      perAtomEnergy[j] += 0.5 * u;
    }
    if (perAtomStress) {
      const vir = Math.abs(fMag * r);
      perAtomStress[i] += 0.5 * vir;
      perAtomStress[j] += 0.5 * vir;
    }
  }

  for (let t = 0; t < angles.length; t++) {
    const { center, a, b, theta0Rad, kTheta } = angles[t];
    const ac = atoms[center];
    const aa = atoms[a];
    const ab = atoms[b];

    const v1x = aa.x - ac.x;
    const v1y = aa.y - ac.y;
    const v2x = ab.x - ac.x;
    const v2y = ab.y - ac.y;

    const r1 = Math.max(0.6, Math.hypot(v1x, v1y));
    const r2 = Math.max(0.6, Math.hypot(v2x, v2y));
    const cosTh = Math.max(-0.999, Math.min(0.999, (v1x * v2x + v1y * v2y) / (r1 * r2)));
    const theta = Math.acos(cosTh);
    const dTh = theta - theta0Rad;
    const eAng = 0.5 * kTheta * dTh * dTh;
    uPot += eAng;
    if (perAtomEnergy) perAtomEnergy[center] += eAng;

    const sinTh = Math.max(0.05, Math.sqrt(1 - cosTh * cosTh));
    const dUdCos = (-kTheta * dTh) / sinTh;

    const invR1 = 1 / r1;
    const invR2 = 1 / r2;
    const u1x = v1x * invR1;
    const u1y = v1y * invR1;
    const u2x = v2x * invR2;
    const u2y = v2y * invR2;

    const faX = -dUdCos * (u2x - cosTh * u1x) * invR1;
    const faY = -dUdCos * (u2y - cosTh * u1y) * invR1;
    const fbX = -dUdCos * (u1x - cosTh * u2x) * invR2;
    const fbY = -dUdCos * (u1y - cosTh * u2y) * invR2;

    fx[a] += faX;
    fy[a] += faY;
    fx[b] += fbX;
    fy[b] += fbY;
    fx[center] -= faX + fbX;
    fy[center] -= faY + fbY;
  }

  return uPot;
}

/**
 * Dispatch force computation for the selected Force-Field Engine:
 *   - 'nnp': Trained Behler-Parrinello Symmetry-Function Neural Network Potential (G^2 + G^4)
 *   - 'lindsay2010': Lindsay & Broido (2010) Graphene-Optimized Tersoff + Erhart-Albe (2005) Si-C/Si-Si
 *   - 'morse': Boltzmann PMF Morse + 3-body angular bending
 */
function evaluateEngineForces(
  state: MdSimulationState,
  ccMorse: MorseParams,
  sicMorse: MorseParams,
  engine: MdForceEngine,
  nnpWeights: NeuralPotentialWeights | undefined,
  fx: Float64Array,
  fy: Float64Array,
  perAtomE: Float64Array,
  perAtomStress: Float64Array
): number {
  perAtomE.fill(0);
  perAtomStress.fill(0);

  let uPot = 0;
  if (engine === 'nnp' && nnpWeights) {
    uPot = computeNnpMdForces(state.atoms, nnpWeights, fx, fy, perAtomE);
    // Soft restoring tether prevents unvisited edge-defect drift under pure BP-NNP MD
    for (let i = 0; i < state.atoms.length; i++) {
      const a = state.atoms[i];
      if (!a.fixed) {
        const dx = a.x - a.x0;
        const dy = a.y - a.y0;
        const d2 = dx * dx + dy * dy;
        if (d2 > 0.0625) {
          fx[i] -= 4.5 * dx;
          fy[i] -= 4.5 * dy;
        }
      }
      perAtomStress[i] = Math.hypot(fx[i], fy[i]);
    }
  } else if (engine === 'lindsay2010') {
    uPot = computeLindsayBroidoForces(state.atoms, fx, fy, perAtomE);
    for (let i = 0; i < state.atoms.length; i++) {
      perAtomStress[i] = Math.hypot(fx[i], fy[i]);
    }
  } else {
    uPot = computeMorseMdForces(
      state.atoms,
      state.bonds,
      state.angles,
      ccMorse,
      sicMorse,
      fx,
      fy,
      perAtomE,
      perAtomStress
    );
  }

  for (let i = 0; i < state.atoms.length; i++) {
    state.atoms[i].localEnergyEv = perAtomE[i];
    state.atoms[i].localStressMag = perAtomStress[i];
  }
  return uPot;
}

function updateMdTimeSeriesAnalytics(state: MdSimulationState, dtFs: number): void {
  const atoms = state.atoms;
  const n = atoms.length;

  // Record velocity & position snapshot
  const vxSnap = new Float64Array(n);
  const vySnap = new Float64Array(n);
  const xSnap = new Float64Array(n);
  const ySnap = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    vxSnap[i] = atoms[i].vx;
    vySnap[i] = atoms[i].vy;
    xSnap[i] = atoms[i].x;
    ySnap[i] = atoms[i].y;
  }

  state.velHistory.push({ vx: vxSnap, vy: vySnap });
  if (state.velHistory.length > MAX_VEL_HISTORY) {
    state.velHistory.shift();
  }

  let posHist = posHistoryMap.get(state);
  if (!posHist) {
    posHist = [];
    posHistoryMap.set(state, posHist);
  }
  posHist.push({ x: xSnap, y: ySnap });
  if (posHist.length > MAX_VEL_HISTORY) {
    posHist.shift();
  }

  const m = state.velHistory.length;
  if (m < 8) return;

  const sampleDtFs = HISTORY_STRIDE_STEPS * dtFs;
  const maxLag = Math.min(72, m - 2);

  // 1. Normalized VACF(lag) and MSD(lag) over sliding origins
  let v0SqSum = 0;
  let freeCount = 0;
  for (let t0 = 0; t0 < m; t0++) {
    const snap = state.velHistory[t0];
    for (let i = 0; i < n; i++) {
      if (atoms[i].fixed) continue;
      v0SqSum += snap.vx[i] * snap.vx[i] + snap.vy[i] * snap.vy[i];
      if (t0 === 0) freeCount += 1;
    }
  }
  const denomV = Math.max(1e-12, v0SqSum / m);

  const vacfTrace: { lagFs: number; vacf: number }[] = [];
  const msdTrace: { lagFs: number; msdA2: number }[] = [];

  for (let lag = 0; lag <= maxLag; lag++) {
    let dotAcc = 0;
    let msdAcc = 0;
    const origins = m - lag;
    for (let t0 = 0; t0 < origins; t0++) {
      const s0 = state.velHistory[t0];
      const s1 = state.velHistory[t0 + lag];
      const p0 = posHist[t0];
      const p1 = posHist[t0 + lag];
      for (let i = 0; i < n; i++) {
        if (atoms[i].fixed) continue;
        dotAcc += s0.vx[i] * s1.vx[i] + s0.vy[i] * s1.vy[i];
        const dx = p1.x[i] - p0.x[i];
        const dy = p1.y[i] - p0.y[i];
        msdAcc += dx * dx + dy * dy;
      }
    }
    const lagFs = lag * sampleDtFs;
    vacfTrace.push({
      lagFs,
      vacf: dotAcc / (origins * denomV),
    });
    msdTrace.push({
      lagFs,
      msdA2: msdAcc / Math.max(1, origins * freeCount),
    });
  }

  state.vacfTrace = vacfTrace;
  state.msdTrace = msdTrace;

  // Estimate effective Einstein diffusivity D = d(MSD)/d(4 t) over upper half of lag window
  const i1 = Math.floor(msdTrace.length * 0.45);
  const i2 = msdTrace.length - 1;
  if (i2 > i1) {
    const dtPs = (msdTrace[i2].lagFs - msdTrace[i1].lagFs) * 1e-3;
    const dMsd = msdTrace[i2].msdA2 - msdTrace[i1].msdA2;
    state.diffusivityA2PerPs = dtPs > 1e-6 ? Math.max(0, dMsd / (4 * dtPs)) : 0;
  }

  // Lindemann vibrational parameter (COM-drift subtracted): sqrt(<(r - r0 - dR_com)^2>) / a_CC
  let comDx = 0;
  let comDy = 0;
  for (let i = 0; i < n; i++) {
    if (atoms[i].fixed) continue;
    comDx += atoms[i].x - atoms[i].x0;
    comDy += atoms[i].y - atoms[i].y0;
  }
  const invFree = 1 / Math.max(1, freeCount);
  comDx *= invFree;
  comDy *= invFree;

  let r2Sum = 0;
  for (let i = 0; i < n; i++) {
    if (atoms[i].fixed) continue;
    const dx = atoms[i].x - atoms[i].x0 - comDx;
    const dy = atoms[i].y - atoms[i].y0 - comDy;
    r2Sum += dx * dx + dy * dy;
  }
  state.lindemannIndex = Math.sqrt(r2Sum * invFree) / 1.42;

  // 2. Vibrational Density of States (VDOS) via Hann-windowed cosine transform of VACF (0..65 THz)
  // Note: freq in THz = 10^12 s^-1, time in fs = 10^-15 s -> freqThz * lagFs * 1e-3 = cycles!
  const vdosSpectrum: { freqThz: number; intensity: number }[] = [];
  const L = vacfTrace.length;
  let maxI = 1e-9;
  for (let f = 1.0; f <= 64.0; f += 1.5) {
    let re = 0;
    for (let k = 0; k < L; k++) {
      const hann = 0.5 * (1 + Math.cos((Math.PI * k) / Math.max(1, L - 1)));
      const weight = k === 0 ? 0.5 : 1.0;
      const phase = 2 * Math.PI * f * vacfTrace[k].lagFs * 1e-3;
      re += weight * hann * vacfTrace[k].vacf * Math.cos(phase) * sampleDtFs;
    }
    const val = Math.max(0, re);
    if (val > maxI) maxI = val;
    vdosSpectrum.push({ freqThz: f, intensity: val });
  }
  for (let i = 0; i < vdosSpectrum.length; i++) {
    vdosSpectrum[i].intensity /= maxI;
  }
  state.vdosSpectrum = vdosSpectrum;
}

/**
 * Advance the NVT Langevin MD system by `nSteps` using BAOAB Velocity-Verlet splitting.
 */
export function stepLangevinMd(
  state: MdSimulationState,
  ccMorse: MorseParams,
  sicMorse: MorseParams,
  options: {
    nSteps: number;
    dtFs?: number;
    targetTempK: number;
    gammaPerFs?: number;
    recordHistograms?: boolean;
    seedOffset?: number;
    engine?: MdForceEngine;
    nnpWeights?: NeuralPotentialWeights;
  }
): void {
  const dt = options.dtFs ?? 0.45;
  const gamma = options.gammaPerFs ?? 0.045;
  const engine: MdForceEngine = options.engine ?? 'morse';
  const kbt = Math.max(0.01, options.targetTempK * KB_EV_PER_K);
  const rand = mulberry32((options.seedOffset ?? 1337) + state.step * 7919);

  const atoms = state.atoms;
  const n = atoms.length;
  const fx = new Float64Array(n);
  const fy = new Float64Array(n);
  const perAtomE = new Float64Array(n);
  const perAtomStress = new Float64Array(n);

  const c1 = Math.exp(-gamma * dt);
  const c2 = Math.sqrt(Math.max(0, 1 - c1 * c1));

  let lastPot = 0;

  for (let s = 0; s < options.nSteps; s++) {
    fx.fill(0);
    fy.fill(0);
    evaluateEngineForces(
      state,
      ccMorse,
      sicMorse,
      engine,
      options.nnpWeights,
      fx,
      fy,
      perAtomE,
      perAtomStress
    );

    // B: half-step velocity kick
    for (let i = 0; i < n; i++) {
      if (atoms[i].fixed) continue;
      const invMass = EV_PER_AMU_TO_A2_FS2 / (atoms[i].species === 1 ? MASS_SI : MASS_C);
      atoms[i].vx += 0.5 * dt * fx[i] * invMass;
      atoms[i].vy += 0.5 * dt * fy[i] * invMass;
    }

    // A: half-step drift
    for (let i = 0; i < n; i++) {
      if (atoms[i].fixed) continue;
      atoms[i].x += 0.5 * dt * atoms[i].vx;
      atoms[i].y += 0.5 * dt * atoms[i].vy;
    }

    // O: Ornstein-Uhlenbeck Langevin thermostat
    for (let i = 0; i < n; i++) {
      if (atoms[i].fixed) continue;
      const mass = atoms[i].species === 1 ? MASS_SI : MASS_C;
      const vSigma = Math.sqrt((kbt / mass) * EV_PER_AMU_TO_A2_FS2);
      atoms[i].vx = c1 * atoms[i].vx + c2 * vSigma * sampleNormal(rand);
      atoms[i].vy = c1 * atoms[i].vy + c2 * vSigma * sampleNormal(rand);
    }

    // A: half-step drift
    for (let i = 0; i < n; i++) {
      if (atoms[i].fixed) continue;
      atoms[i].x += 0.5 * dt * atoms[i].vx;
      atoms[i].y += 0.5 * dt * atoms[i].vy;
    }

    // Recompute forces and finish B half-step
    fx.fill(0);
    fy.fill(0);
    lastPot = evaluateEngineForces(
      state,
      ccMorse,
      sicMorse,
      engine,
      options.nnpWeights,
      fx,
      fy,
      perAtomE,
      perAtomStress
    );
    for (let i = 0; i < n; i++) {
      if (atoms[i].fixed) continue;
      const invMass = EV_PER_AMU_TO_A2_FS2 / (atoms[i].species === 1 ? MASS_SI : MASS_C);
      atoms[i].vx += 0.5 * dt * fx[i] * invMass;
      atoms[i].vy += 0.5 * dt * fy[i] * invMass;
    }

    state.step += 1;
    state.timeFs += dt;

    if (state.step % HISTORY_STRIDE_STEPS === 0) {
      updateMdTimeSeriesAnalytics(state, dt);
    }
  }

  let keEv = 0;
  let freeAtoms = 0;
  let stressSum = 0;
  for (let i = 0; i < n; i++) {
    if (atoms[i].fixed) continue;
    freeAtoms += 1;
    const mass = atoms[i].species === 1 ? MASS_SI : MASS_C;
    const v2 = atoms[i].vx * atoms[i].vx + atoms[i].vy * atoms[i].vy;
    keEv += (0.5 * mass * v2) / EV_PER_AMU_TO_A2_FS2;
    stressSum += atoms[i].localStressMag;
  }
  state.kineticEnergyEv = keEv;
  state.potentialEnergyEv = lastPot;
  state.temperatureK = freeAtoms > 0 ? keEv / (freeAtoms * KB_EV_PER_K) : options.targetTempK;
  state.virialStressEvA2 =
    stressSum / Math.max(1, state.boxWidthA * state.boxHeightA);

  state.energyTrace.push({
    timeFs: state.timeFs,
    uPot: lastPot,
    eKin: keEv,
    tempK: state.temperatureK,
  });
  if (state.energyTrace.length > 110) {
    state.energyTrace.shift();
  }

  if (options.recordHistograms !== false) {
    accumulateMdHistograms(state);
  }
}

export function accumulateMdHistograms(state: MdSimulationState): void {
  const dr = (MD_HIST_R_MAX - MD_HIST_R_MIN) / MD_HIST_BINS;
  const da = (MD_ANGLE_MAX - MD_ANGLE_MIN) / MD_ANGLE_BINS;

  for (let b = 0; b < state.bonds.length; b++) {
    const bond = state.bonds[b];
    const ai = state.atoms[bond.i];
    const aj = state.atoms[bond.j];
    if (ai.fixed && aj.fixed) continue;
    const d = Math.hypot(aj.x - ai.x, aj.y - ai.y);
    const idx = Math.floor((d - MD_HIST_R_MIN) / dr);
    if (idx >= 0 && idx < MD_HIST_BINS) {
      if (bond.type === 'C-C') state.ccHist[idx] += 1;
      else state.sicHist[idx] += 1;
    }
  }

  for (let t = 0; t < state.angles.length; t++) {
    const trip = state.angles[t];
    if (state.atoms[trip.center].species !== 1) continue;
    const ac = state.atoms[trip.center];
    const aa = state.atoms[trip.a];
    const ab = state.atoms[trip.b];
    const v1x = aa.x - ac.x;
    const v1y = aa.y - ac.y;
    const v2x = ab.x - ac.x;
    const v2y = ab.y - ac.y;
    const denom = Math.hypot(v1x, v1y) * Math.hypot(v2x, v2y);
    if (denom < 1e-6) continue;
    const cosTh = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / denom));
    const deg = (Math.acos(cosTh) * 180) / Math.PI;
    const idx = Math.floor((deg - MD_ANGLE_MIN) / da);
    if (idx >= 0 && idx < MD_ANGLE_BINS) {
      state.angleHist[idx] += 1;
    }
  }

  state.sampleFrames += 1;
}

export function normalizeHistogramBins(
  counts: number[],
  minVal: number,
  maxVal: number
): HistogramBin[] {
  const n = counts.length;
  const step = (maxVal - minVal) / n;
  let maxCount = 0;
  for (let i = 0; i < n; i++) {
    if (counts[i] > maxCount) maxCount = counts[i];
  }
  const denom = maxCount > 0 ? maxCount : 1;
  return counts.map((c, i) => ({
    center: minVal + (i + 0.5) * step,
    value: c / denom,
  }));
}

export function buildHistogramFromValues(
  values: number[],
  minVal: number,
  maxVal: number,
  numBins: number
): HistogramBin[] {
  const counts = new Array<number>(numBins).fill(0);
  const step = (maxVal - minVal) / numBins;
  for (let i = 0; i < values.length; i++) {
    const idx = Math.floor((values[i] - minVal) / step);
    if (idx >= 0 && idx < numBins) counts[idx] += 1;
  }
  return normalizeHistogramBins(counts, minVal, maxVal);
}
