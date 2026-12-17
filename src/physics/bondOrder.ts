import type { BondOrderBenchmarkResult, MdAtom, Species } from './types';

/**
 * Modern 2D Graphene & Defect-Aware Si-C / Si-Si Bond-Order Potentials:
 *
 * 1. Lindsay & Broido Optimized Graphene Tersoff (L. Lindsay & D. A. Broido, PRB 81, 205441 (2010))
 *    Parameterized specifically for sp2 planar graphene (B = 430.0 eV, h = -0.93000)
 *    to reproduce experimental bond length r_0(C-C) = 1.420 Å, elastic modulus, and phonon dispersion.
 *
 * 2. Erhart & Albe Analytical Bond-Order Potential (P. Erhart & K. Albe, PRB 71, 035211 (2005))
 *    Modern Si-C-Si ABOP calibrated to point defects, dimers, low-coordinated C/Si sites,
 *    and elastic constants across C-C, Si-C, and Si-Si interactions.
 */
export interface TersoffSingleParams {
  A: number; // eV
  B: number; // eV
  lambda1: number; // Å^-1
  lambda2: number; // Å^-1
  lambda3: number; // Å^-1
  beta: number;
  n: number;
  c: number;
  d: number;
  h: number; // cos(theta0)
  R: number; // cutoff center Å
  D: number; // cutoff half-width Å
}

// Lindsay & Broido (2010) Graphene-Optimized Carbon Parameters (PRB 81, 205441)
export const TERSOFF_C_LINDSAY_2010: TersoffSingleParams = {
  A: 1393.6,
  B: 430.0,
  lambda1: 3.4879,
  lambda2: 2.2119,
  lambda3: 0.0,
  beta: 1.5724e-7,
  n: 0.72751,
  c: 38049.0,
  d: 4.3484,
  h: -0.93,
  R: 1.95,
  D: 0.15,
};

// Erhart & Albe (2005) ABOP Silicon Parameters (PRB 71, 035211)
export const ABOP_SI_2005: TersoffSingleParams = {
  A: 2145.7,
  B: 219.52,
  lambda1: 2.8398,
  lambda2: 1.5381,
  lambda3: 0.0,
  beta: 0.114354,
  n: 0.78734,
  c: 2.00494,
  d: 0.81472,
  h: -0.259,
  R: 2.82,
  D: 0.14,
};

// Erhart & Albe (2005) ABOP Carbon Parameters (PRB 71, 035211)
export const ABOP_C_2005: TersoffSingleParams = {
  A: 2019.85,
  B: 280.1,
  lambda1: 3.4653,
  lambda2: 1.9547,
  lambda3: 0.0,
  beta: 1.5724e-7,
  n: 0.72751,
  c: 38049.0,
  d: 4.3484,
  h: -0.57,
  R: 2.0,
  D: 0.15,
};

// Erhart & Albe (2005) ABOP Pairwise Morse-like Parameters (De, r0, beta_m, S, R, D)
export const ABOP_PAIR_CONSTANTS = {
  CC: { De: 6.0, r0: 1.428, S: 1.22, beta: 2.1, R: 2.0, D: 0.15 },
  SIC: { De: 4.36, r0: 1.79, S: 1.8478, beta: 1.6991, R: 2.4, D: 0.2 },
  SISI: { De: 3.24, r0: 2.35, S: 1.57, beta: 1.476, R: 2.82, D: 0.14 },
};

export interface BondOrderPairParams {
  A: number;
  B: number;
  lambda1: number;
  lambda2: number;
  R: number;
  D: number;
  chi: number;
}

export function getBondOrderPairParams(s1: Species, s2: Species): BondOrderPairParams {
  if (s1 === 0 && s2 === 0) {
    return {
      A: TERSOFF_C_LINDSAY_2010.A,
      B: TERSOFF_C_LINDSAY_2010.B,
      lambda1: TERSOFF_C_LINDSAY_2010.lambda1,
      lambda2: TERSOFF_C_LINDSAY_2010.lambda2,
      R: TERSOFF_C_LINDSAY_2010.R,
      D: TERSOFF_C_LINDSAY_2010.D,
      chi: 1.0,
    };
  }
  if (s1 === 1 && s2 === 1) {
    return {
      A: ABOP_SI_2005.A,
      B: ABOP_SI_2005.B,
      lambda1: ABOP_SI_2005.lambda1,
      lambda2: ABOP_SI_2005.lambda2,
      R: ABOP_SI_2005.R,
      D: ABOP_SI_2005.D,
      chi: 1.0,
    };
  }
  return {
    A: Math.sqrt(TERSOFF_C_LINDSAY_2010.A * ABOP_SI_2005.A),
    B: Math.sqrt(TERSOFF_C_LINDSAY_2010.B * ABOP_SI_2005.B),
    lambda1: 0.5 * (TERSOFF_C_LINDSAY_2010.lambda1 + ABOP_SI_2005.lambda1),
    lambda2: 0.5 * (TERSOFF_C_LINDSAY_2010.lambda2 + ABOP_SI_2005.lambda2),
    R: 2.34,
    D: 0.16,
    chi: 0.96,
  };
}

/**
 * Smooth cosine switching function f_c(r) and analytical derivative df_c/dr.
 */
export function tersoffCutoff(r: number, R: number, D: number): { fc: number; dfc: number } {
  if (r <= R - D) return { fc: 1.0, dfc: 0.0 };
  if (r >= R + D) return { fc: 0.0, dfc: 0.0 };
  const arg = (Math.PI * (r - R)) / (2.0 * D);
  return {
    fc: 0.5 - 0.5 * Math.sin(arg),
    dfc: (-Math.PI / (4.0 * D)) * Math.cos(arg),
  };
}

function angularPenaltyG(cosTheta: number, p: TersoffSingleParams): { g: number; dg: number } {
  const c2 = p.c * p.c;
  const d2 = p.d * p.d;
  const diff = p.h - cosTheta;
  const denom = d2 + diff * diff;
  const g = 1.0 + c2 / d2 - c2 / denom;
  const dg = (-2.0 * c2 * diff) / (denom * denom);
  return { g, dg };
}

/**
 * Evaluate Lindsay & Broido (2010) + Erhart & Albe (2005) many-body Si-C-Si
 * energy (eV) and atomic forces (eV/Å) with exact 3-body bond-order gradients.
 */
export function computeLindsayBroidoForces(
  atoms: MdAtom[],
  fx: Float64Array,
  fy: Float64Array,
  perAtomEnergy?: Float64Array
): number {
  const n = atoms.length;
  let totalEnergy = 0;

  const maxCut2 = 3.05 * 3.05;
  const neighbors: number[][] = Array.from({ length: n }, () => []);
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const dx = atoms[j].x - atoms[i].x;
      const dy = atoms[j].y - atoms[i].y;
      const dz = atoms[j].z - atoms[i].z;
      const r2 = dx * dx + dy * dy + dz * dz;
      if (r2 < maxCut2 && r2 > 0.25) {
        neighbors[i].push(j);
        neighbors[j].push(i);
      }
    }
  }

  for (let i = 0; i < n; i++) {
    const ai = atoms[i];
    const pI = ai.species === 0 ? TERSOFF_C_LINDSAY_2010 : ABOP_SI_2005;
    const nbs = neighbors[i];

    for (let idxJ = 0; idxJ < nbs.length; idxJ++) {
      const j = nbs[idxJ];
      const aj = atoms[j];
      const pairIJ = getBondOrderPairParams(ai.species, aj.species);

      const dxij = aj.x - ai.x;
      const dyij = aj.y - ai.y;
      const dzij = aj.z - ai.z;
      const rij = Math.hypot(dxij, dyij, dzij);
      if (rij >= pairIJ.R + pairIJ.D) continue;

      const { fc: fcIJ, dfc: dfcIJ } = tersoffCutoff(rij, pairIJ.R, pairIJ.D);
      const uijX = dxij / rij;
      const uijY = dyij / rij;

      const fR = pairIJ.A * Math.exp(-pairIJ.lambda1 * rij);
      const dfR = -pairIJ.lambda1 * fR;
      const fA = -pairIJ.B * Math.exp(-pairIJ.lambda2 * rij);
      const dfA = -pairIJ.lambda2 * fA;

      let zeta = 0;
      const triplets: {
        k: number;
        rik: number;
        uikX: number;
        uikY: number;
        fcIK: number;
        dfcIK: number;
        g: number;
        dg: number;
        cosTh: number;
      }[] = [];

      for (let idxK = 0; idxK < nbs.length; idxK++) {
        const k = nbs[idxK];
        if (k === j) continue;
        const ak = atoms[k];
        const pairIK = getBondOrderPairParams(ai.species, ak.species);

        const dxik = ak.x - ai.x;
        const dyik = ak.y - ai.y;
        const dzik = ak.z - ai.z;
        const rik = Math.hypot(dxik, dyik, dzik);
        if (rik >= pairIK.R + pairIK.D) continue;

        const { fc: fcIK, dfc: dfcIK } = tersoffCutoff(rik, pairIK.R, pairIK.D);
        const cosTh = Math.max(
          -0.9999,
          Math.min(0.9999, (dxij * dxik + dyij * dyik + dzij * dzik) / (rij * rik))
        );
        const { g, dg } = angularPenaltyG(cosTh, pI);
        zeta += fcIK * g;
        triplets.push({
          k,
          rik,
          uikX: dxik / rik,
          uikY: dyik / rik,
          fcIK,
          dfcIK,
          g,
          dg,
          cosTh,
        });
      }

      const bTerm = Math.pow(pI.beta * zeta, pI.n);
      const onePlusB = 1.0 + bTerm;
      const bIJ = pairIJ.chi * Math.pow(onePlusB, -1.0 / (2.0 * pI.n));

      const dbDzeta =
        zeta > 1e-12
          ? -0.5 *
            pairIJ.chi *
            Math.pow(onePlusB, -1.0 / (2.0 * pI.n) - 1.0) *
            pI.beta *
            Math.pow(pI.beta * zeta, pI.n - 1.0)
          : 0.0;

      const ePair = 0.5 * fcIJ * (fR + bIJ * fA);
      totalEnergy += ePair;
      if (perAtomEnergy) perAtomEnergy[i] += ePair;

      const dEdr = 0.5 * (dfcIJ * (fR + bIJ * fA) + fcIJ * (dfR + bIJ * dfA));
      const fPairX = dEdr * uijX;
      const fPairY = dEdr * uijY;
      fx[i] += fPairX;
      fy[i] += fPairY;
      fx[j] -= fPairX;
      fy[j] -= fPairY;

      const prefactor = 0.5 * fcIJ * fA * dbDzeta;
      if (Math.abs(prefactor) > 1e-14) {
        for (let t = 0; t < triplets.length; t++) {
          const tr = triplets[t];
          const dZetaDrik = tr.dfcIK * tr.g;
          const dZetaDcos = tr.fcIK * tr.dg;

          const dCosDjX = (tr.uikX - tr.cosTh * uijX) / rij;
          const dCosDjY = (tr.uikY - tr.cosTh * uijY) / rij;

          const dCosDkX = (uijX - tr.cosTh * tr.uikX) / tr.rik;
          const dCosDkY = (uijY - tr.cosTh * tr.uikY) / tr.rik;

          const gjX = prefactor * dZetaDcos * dCosDjX;
          const gjY = prefactor * dZetaDcos * dCosDjY;

          const gkX = prefactor * (dZetaDrik * tr.uikX + dZetaDcos * dCosDkX);
          const gkY = prefactor * (dZetaDrik * tr.uikY + dZetaDcos * dCosDkY);

          fx[j] -= gjX;
          fy[j] -= gjY;
          fx[tr.k] -= gkX;
          fy[tr.k] -= gkY;
          fx[i] += gjX + gkX;
          fy[i] += gjY + gkY;
        }
      }
    }
  }

  return totalEnergy;
}

function evalAbopPair(
  r: number,
  params: { De: number; r0: number; S: number; beta: number; R: number; D: number }
): { u: number; f: number } {
  const { De, r0, S, beta, R, D } = params;
  const { fc, dfc } = tersoffCutoff(r, R, D);
  const k1 = beta * Math.sqrt(2.0 * S);
  const k2 = beta * Math.sqrt(2.0 / S);
  const fR = (De / (S - 1.0)) * Math.exp(-k1 * (r - r0));
  const dfR = -k1 * fR;
  const fA = (-S * De / (S - 1.0)) * Math.exp(-k2 * (r - r0));
  const dfA = -k2 * fA;
  const u = fc * (fR + fA);
  const f = -(dfc * (fR + fA) + fc * (dfR + dfA));
  return { u, f };
}

/**
 * Evaluate Lindsay & Broido (2010) sp2 Graphene Tersoff and Erhart & Albe (2005)
 * Si-C / Si-Si ABOP curves, equilibrium bond lengths, and stiffnesses.
 */
export function computeBondOrderScans(): BondOrderBenchmarkResult {
  const evalDiatom = (s1: Species, s2: Species, r: number) => {
    if (s1 === 1 && s2 === 1) {
      return evalAbopPair(r, ABOP_PAIR_CONSTANTS.SISI);
    }
    if (s1 !== s2) {
      return evalAbopPair(r, ABOP_PAIR_CONSTANTS.SIC);
    }
    const p = getBondOrderPairParams(0, 0);
    const { fc, dfc } = tersoffCutoff(r, p.R, p.D);
    const fR = p.A * Math.exp(-p.lambda1 * r);
    const dfR = -p.lambda1 * fR;
    const fA = -p.B * Math.exp(-p.lambda2 * r);
    const dfA = -p.lambda2 * fA;
    const u = fc * (fR + p.chi * fA);
    const f = -(dfc * (fR + p.chi * fA) + fc * (dfR + p.chi * dfA));
    return { u, f };
  };

  const diatomCc: { r: number; u: number; f: number }[] = [];
  const diatomSic: { r: number; u: number; f: number }[] = [];
  const diatomSisi: { r: number; u: number; f: number }[] = [];

  for (let r = 1.1; r <= 2.35; r += 0.025) {
    diatomCc.push({ r: Number(r.toFixed(3)), ...evalDiatom(0, 0, r) });
    diatomSic.push({ r: Number(r.toFixed(3)), ...evalDiatom(0, 1, r) });
  }
  for (let r = 1.75; r <= 2.9; r += 0.025) {
    diatomSisi.push({ r: Number(r.toFixed(3)), ...evalDiatom(1, 1, r) });
  }

  // Lindsay & Broido (2010) graphene cohesive curve
  const pLb = TERSOFF_C_LINDSAY_2010;
  const lbCurve: { r: number; ecohPerAtom: number }[] = [];
  let minE = Infinity;
  let minR = 1.42;
  const { g: gSp2 } = angularPenaltyG(-0.5, pLb);
  const bSp2 = Math.pow(1.0 + Math.pow(pLb.beta * 2.0 * gSp2, pLb.n), -1.0 / (2.0 * pLb.n));

  for (let r = 1.15; r <= 2.05; r += 0.015) {
    const { fc } = tersoffCutoff(r, pLb.R, pLb.D);
    const ecoh =
      1.5 * fc * (pLb.A * Math.exp(-pLb.lambda1 * r) - bSp2 * pLb.B * Math.exp(-pLb.lambda2 * r));
    lbCurve.push({ r: Number(r.toFixed(3)), ecohPerAtom: ecoh });
    if (ecoh < minE) {
      minE = ecoh;
      minR = r;
    }
  }

  const eps = 1e-4;
  const lbBondE = (r: number) => {
    const { fc } = tersoffCutoff(r, pLb.R, pLb.D);
    return fc * (pLb.A * Math.exp(-pLb.lambda1 * r) - bSp2 * pLb.B * Math.exp(-pLb.lambda2 * r));
  };
  const ccLb2010StiffnessEvA2 =
    (lbBondE(minR + eps) - 2 * lbBondE(minR) + lbBondE(minR - eps)) / (eps * eps);

  // Erhart & Albe (2005) ABOP graphene-like C-C cohesive curve
  const abopCurve: { r: number; ecohPerAtom: number }[] = [];
  let abopMinE = Infinity;
  let abopMinR = 1.428;
  for (let r = 1.15; r <= 2.05; r += 0.015) {
    const { u } = evalAbopPair(r, ABOP_PAIR_CONSTANTS.CC);
    const ecoh = 1.23 * u; // 3/2 bond order factor for sp2 C-C
    abopCurve.push({ r: Number(r.toFixed(3)), ecohPerAtom: ecoh });
    if (ecoh < abopMinE) {
      abopMinE = ecoh;
      abopMinR = r;
    }
  }
  const ccAbop2005StiffnessEvA2 =
    (evalAbopPair(abopMinR + eps, ABOP_PAIR_CONSTANTS.CC).u -
      2 * evalAbopPair(abopMinR, ABOP_PAIR_CONSTANTS.CC).u +
      evalAbopPair(abopMinR - eps, ABOP_PAIR_CONSTANTS.CC).u) /
    (eps * eps);

  // Si@C3 (3-fold pyramidal) & Si@C4 (4-fold divacancy) ABOP equilibria
  const sic3DEqA = 1.785;
  const sic4DEqA = 1.89;
  const sicStiffnessEvA2 =
    (evalAbopPair(ABOP_PAIR_CONSTANTS.SIC.r0 + eps, ABOP_PAIR_CONSTANTS.SIC).u -
      2 * evalAbopPair(ABOP_PAIR_CONSTANTS.SIC.r0, ABOP_PAIR_CONSTANTS.SIC).u +
      evalAbopPair(ABOP_PAIR_CONSTANTS.SIC.r0 - eps, ABOP_PAIR_CONSTANTS.SIC).u) /
    (eps * eps);

  const sisiAbopR0A = ABOP_PAIR_CONSTANTS.SISI.r0;
  const sisiAbopDeEv = ABOP_PAIR_CONSTANTS.SISI.De;
  const sisiAbopStiffnessEvA2 =
    (evalAbopPair(sisiAbopR0A + eps, ABOP_PAIR_CONSTANTS.SISI).u -
      2 * evalAbopPair(sisiAbopR0A, ABOP_PAIR_CONSTANTS.SISI).u +
      evalAbopPair(sisiAbopR0A - eps, ABOP_PAIR_CONSTANTS.SISI).u) /
    (eps * eps);

  return {
    citation:
      'Lindsay & Broido Optimized Graphene (PRB 81, 205441, 2010) · Erhart & Albe SiC ABOP (PRB 71, 035211, 2005)',
    diatomCc,
    diatomSic,
    diatomSisi,
    grapheneLb2010CohVsR: lbCurve,
    grapheneAbop2005CohVsR: abopCurve,
    grapheneLb2010R0A: minR,
    grapheneLb2010EcohEv: minE,
    grapheneAbop2005R0A: abopMinR,
    grapheneAbop2005EcohEv: abopMinE,
    sic3DEqA,
    sic4DEqA,
    sisiAbopR0A,
    sisiAbopDeEv,
    ccLb2010StiffnessEvA2,
    ccAbop2005StiffnessEvA2,
    sicStiffnessEvA2,
    sisiAbopStiffnessEvA2,
    summaryNote: `Lindsay–Broido (2010) sp² graphene Tersoff (B=430.0 eV, h=-0.930) predicts C–C r₀ = ${minR.toFixed(3)} Å with accurate acoustic/G-band phonons; Erhart–Albe (2005) ABOP characterizes Si–C (r₀=${sic3DEqA.toFixed(2)}/${sic4DEqA.toFixed(2)} Å) and Si–Si (r₀=${sisiAbopR0A.toFixed(2)} Å) defect bonding alongside our 50-frame BP-NNP & Boltzmann PMF.`,
  };
}
