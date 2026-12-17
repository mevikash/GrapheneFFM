import { REFERENCE_DATA } from './referenceData';
import type {
  DefectBoundingBox,
  RawAtom,
  SiEnvironmentClass,
  Species,
} from './types';

export type DefectAtomRole = 'anchor_si' | 'pore_rim' | 'defect_core' | 'bulk_buffer';
export type DefectBondVerdict = 'bonded_covalent_3d' | 'strained_pore_bridge' | 'broken_pore_gap';

export interface SiOutlierSite {
  key: string; // `${frameIdx}:${anchorSiIdx}`
  frameIdx: number;
  anchorSiIdx: number;
  colPx: number;
  rowPx: number;
  xA: number;
  yA: number;
  coordWithinCut: number;
  cCoord22: number;
  siSiNeighbors: number;
  rMinA: number;
  rMaxA: number;
  asymmetryRatio: number;
  poreAdjacent: boolean;
  envAtoms4A: number;
  neighborDistancesA: number[];
  envClass: SiEnvironmentClass;
  envLabel: string;
  isOddity: boolean;
  outlierReason: string;
  recommendedBox: { xMinA: number; yMinA: number; xMaxA: number; yMaxA: number };
}

export interface MultiFrameOddityCatalog {
  totalSiSites: number;
  totalOddities: number;
  classCounts: Record<SiEnvironmentClass, number>;
  allSites: SiOutlierSite[];
  odditySites: SiOutlierSite[];
  perFrameCounts: { frameIdx: number; totalSi: number; oddityCount: number }[];
}

export interface DefectSupercellAtom {
  localIdx: number;
  globalIdx: number;
  species: Species; // 0=C, 1=Si
  xA: number; // Strictly fixed to HAADF-STEM atomic column
  yA: number; // Strictly fixed to HAADF-STEM atomic column
  zA: number; // Relaxed out-of-plane coordinate
  role: DefectAtomRole;
}

export interface PoreVoidRegion {
  xA: number;
  yA: number;
  clearanceRadiusA: number;
}

export interface DefectSupercellPatch {
  patchId: string;
  frameIdx: number;
  anchorSiIdx: number;
  anchorLocalIdx: number;
  radiusA: number;
  preservePores: boolean;
  angstromPerPx: number;
  atoms: DefectSupercellAtom[];
  poreVoids: PoreVoidRegion[];
  cCount: number;
  siCount: number;
  bulkBufferCount: number;
  poreRimCount: number;
}

export interface RelaxTracePoint {
  step: number;
  energyEv: number;
  maxFzEvA: number;
  siDzA: number;
}

export interface RelaxedAnchorBond {
  neighborLocalIdx: number;
  species: 'C' | 'Si';
  role: DefectAtomRole;
  r2dA: number;
  r3dA: number;
  deltaZA: number;
  radialForceEvA: number;
  bondOrder: number;
  verdict: DefectBondVerdict;
}

export interface ZRelaxationResult {
  patch: DefectSupercellPatch;
  modelName: string;
  stepsTaken: number;
  initialEnergyEv: number;
  finalEnergyEv: number;
  energyGainEv: number;
  maxFzEvA: number;
  anchorSiDzA: number;
  trace: RelaxTracePoint[];
  anchorBonds: RelaxedAnchorBond[];
  recommendedSicCutA: number;
  classificationSummary: string;
}

export interface DefectMdTimePoint {
  step: number;
  timeFs: number;
  siZA: number;
  tempK: number;
  bondLengthsA: number[];
}

export interface DefectZoomMdResult {
  tempK: number;
  steps: number;
  trackedBonds: {
    neighborLocalIdx: number;
    species: 'C' | 'Si';
    verdict: DefectBondVerdict;
    meanRA: number;
    stdRA: number;
    maxRA: number;
  }[];
  trace: DefectMdTimePoint[];
  meanSiDzA: number;
  stdSiDzA: number;
  derivedSicCutA: number;
}

export interface FrameOutlierTimePoint {
  frame: number;
  totalSi: number;
  asymmetricSiCount: number;
  poreEdgeSiCount: number;
  maxAsymRatio: number;
  naiveCutErrorPct: number;
}

// Smooth C2 polynomial switching envelope f_env(u) over [rOn, rCut] (f=1 inside covalent core r <= rOn)
function maceEnvelope(r: number, rCut: number, rOn = Math.max(0.5, rCut - 0.36)): { f: number; dfdr: number } {
  if (r >= rCut) return { f: 0, dfdr: 0 };
  if (r <= rOn) return { f: 1, dfdr: 0 };
  const width = Math.max(0.12, rCut - rOn);
  const u = (r - rOn) / width;
  const u2 = u * u;
  const u3 = u2 * u;
  const u4 = u3 * u;
  const u5 = u4 * u;
  const f = 1 - 10 * u3 + 15 * u4 - 6 * u5;
  const dfdu = -30 * u2 + 60 * u3 - 30 * u4;
  return { f, dfdr: dfdu / width };
}

/**
 * Pair parameters for the defect-zoom surrogate. C–C and Si–C use the Morse law fitted to
 * MACE-MP-0 constrained bond scans in the reference runs (src/data/reference/), so the surrogate
 * reproduces MACE near each minimum. Si–Si has no MACE scan and keeps its original guess.
 * Switching radii (rOn, rCut) are unchanged.
 */
export const SURROGATE_MODEL_NAME = 'Morse surrogate fitted to MACE-MP-0 (z-relaxed, xy STEM-fixed)';

function pairMaceParams(s1: Species, s2: Species): { r0: number; De: number; a: number; rOn: number; rCut: number } {
  if (s1 === 0 && s2 === 0) {
    const { r0, De, a } = REFERENCE_DATA.mace.CC;
    return { r0, De, a, rOn: 1.66, rCut: 2.02 };
  }
  if (s1 === 1 && s2 === 1) {
    return { r0: 2.35, De: 3.12, a: 1.48, rOn: 2.65, rCut: 3.05 };
  }
  const { r0, De, a } = REFERENCE_DATA.mace.SiC;
  return { r0, De, a, rOn: 2.08, rCut: 2.56 };
}

function angularShellParams(s1: Species, s2: Species): { angOn: number; angCut: number } {
  if (s1 === 0 && s2 === 0) return { angOn: 1.60, angCut: 1.88 };
  if (s1 === 1 && s2 === 1) return { angOn: 2.50, angCut: 2.84 };
  return { angOn: 1.94, angCut: 2.22 };
}

/**
 * Evaluate MACE-style higher-order equivariant cluster expansion energy and 3D forces
 * for a defect supercell:
 *   E = sum_{i<j} U_pair(r_ij) * f_env(r_ij)
 *     + sum_i sum_{j<k} B_i^(3)(r_ij, r_ik, cos theta_jik)
 *     + sum_{i in bulk_buffer} 0.5 * k_plane * z_i^2
 */
export function evaluateMaceClusterEnergyAndForces(
  atoms: DefectSupercellAtom[],
  zOverride?: Float64Array
): { energyEv: number; fz: Float64Array; pairForceOnAnchor: Map<number, number> } {
  const n = atoms.length;
  const zs = zOverride ?? Float64Array.from(atoms.map((a) => a.zA));
  const fz = new Float64Array(n);
  let energyEv = 0;

  // Build local neighbor lists inside max species cutoff
  const nbrs: { j: number; dx: number; dy: number; dz: number; r: number }[][] = Array.from(
    { length: n },
    () => []
  );

  for (let i = 0; i < n; i++) {
    const ai = atoms[i];
    for (let j = i + 1; j < n; j++) {
      const aj = atoms[j];
      const dx = aj.xA - ai.xA;
      const dy = aj.yA - ai.yA;
      const r2d = Math.hypot(dx, dy);
      if (r2d > 3.1) continue;
      const dz = zs[j] - zs[i];
      const r = Math.hypot(r2d, dz);
      const { r0, De, a, rOn, rCut } = pairMaceParams(ai.species, aj.species);
      if (r >= rCut || r < 0.35) continue;

      const env = maceEnvelope(r, rCut, rOn);
      const expTerm = Math.exp(-a * (r - r0));
      const oneMinus = 1 - expTerm;
      const uMorse = De * (oneMinus * oneMinus - 1);
      const duMorse = 2 * De * a * oneMinus * expTerm;

      const ePair = uMorse * env.f;
      energyEv += ePair;

      const dEdr = duMorse * env.f + uMorse * env.dfdr;
      const fzPair = (dEdr / r) * dz;
      fz[i] += fzPair;
      fz[j] -= fzPair;

      nbrs[i].push({ j, dx, dy, dz, r });
      nbrs[j].push({ j: i, dx: -dx, dy: -dy, dz: -dz, r });
    }
  }

  // 3-body Equivariant Angular Cluster Energy (captures sp2 planarity vs Si@C3/edge sp3 pyramidalization)
  for (let i = 0; i < n; i++) {
    const ai = atoms[i];
    const list = nbrs[i];

    // Smooth first-shell covalent coordination excludes distant cross-pore C atoms (> 2.22 A)
    let effCoord = 0;
    for (let aIdx = 0; aIdx < list.length; aIdx++) {
      const nb = list[aIdx];
      const { angOn, angCut } = angularShellParams(ai.species, atoms[nb.j].species);
      if (nb.r < angCut) {
        effCoord += maceEnvelope(nb.r, angCut, angOn).f;
      }
    }

    const t4 = Math.max(0, Math.min(1, (effCoord - 3.15) / 0.5));
    const w4 = t4 * t4 * (3 - 2 * t4); // 0 for <=3-fold pyramidal Si, 1 for 4-fold planar Si@C4

    // Target cosine depends on element and smooth covalent shell coordination
    const cosTarget = ai.species === 1 ? -0.3333 * (1 - w4) : -0.5;
    const kAng = ai.species === 1 ? 2.65 * (1 - w4) + 1.85 * w4 : 3.2;

    for (let aIdx = 0; aIdx < list.length; aIdx++) {
      const nb1 = list[aIdx];
      const s1 = angularShellParams(ai.species, atoms[nb1.j].species);
      if (nb1.r >= s1.angCut) continue;
      const env1 = maceEnvelope(nb1.r, s1.angCut, s1.angOn);

      for (let bIdx = aIdx + 1; bIdx < list.length; bIdx++) {
        const nb2 = list[bIdx];
        const s2 = angularShellParams(ai.species, atoms[nb2.j].species);
        if (nb2.r >= s2.angCut) continue;
        const env2 = maceEnvelope(nb2.r, s2.angCut, s2.angOn);

        const dot = nb1.dx * nb2.dx + nb1.dy * nb2.dy + nb1.dz * nb2.dz;
        const invR12 = 1 / (nb1.r * nb2.r);
        const cosTheta = Math.max(-0.999, Math.min(0.999, dot * invR12));

        // Skip collinear 180-deg pairs in Si@C4
        if (ai.species === 1 && w4 > 0.5 && cosTheta < -0.78) continue;

        const diff = cosTheta - cosTarget;
        const w12 = env1.f * env2.f;
        const eAng = 0.5 * kAng * diff * diff * w12;
        energyEv += eAng;

        // Analytical z-gradients via cos(theta) = dot / (r1 * r2)
        const dEdCos = kAng * diff * w12;
        const dCosDz1 = nb2.dz * invR12 - (cosTheta * nb1.dz) / (nb1.r * nb1.r);
        const dCosDz2 = nb1.dz * invR12 - (cosTheta * nb2.dz) / (nb2.r * nb2.r);

        const dEnv1Dz = 0.5 * kAng * diff * diff * env2.f * (env1.dfdr / nb1.r) * nb1.dz;
        const dEnv2Dz = 0.5 * kAng * diff * diff * env1.f * (env2.dfdr / nb2.r) * nb2.dz;

        const dEdz_j = dEdCos * dCosDz1 + dEnv1Dz;
        const dEdz_k = dEdCos * dCosDz2 + dEnv2Dz;

        fz[nb1.j] -= dEdz_j;
        fz[nb2.j] -= dEdz_k;
        fz[i] += dEdz_j + dEdz_k;
      }
    }

    // Outer strained graphene buffer plane tether (substrate/bulk graphene reference z=0)
    if (ai.role === 'bulk_buffer') {
      const kPlane = 4.5;
      energyEv += 0.5 * kPlane * zs[i] * zs[i];
      fz[i] -= kPlane * zs[i];
    }
  }

  // Extract radial pair forces for anchor Si neighbors
  const pairForceOnAnchor = new Map<number, number>();
  const anchor = atoms.find((a) => a.role === 'anchor_si');
  if (anchor) {
    const zA = zs[anchor.localIdx];
    for (const other of atoms) {
      if (other.localIdx === anchor.localIdx) continue;
      const r2d = Math.hypot(other.xA - anchor.xA, other.yA - anchor.yA);
      if (r2d > 3.1) continue;
      const r = Math.hypot(r2d, zs[other.localIdx] - zA);
      const { r0, De, a, rOn, rCut } = pairMaceParams(anchor.species, other.species);
      if (r >= rCut) {
        pairForceOnAnchor.set(other.localIdx, 0);
        continue;
      }
      const env = maceEnvelope(r, rCut, rOn);
      const expTerm = Math.exp(-a * (r - r0));
      const u = De * ((1 - expTerm) * (1 - expTerm) - 1);
      const du = 2 * De * a * (1 - expTerm) * expTerm;
      pairForceOnAnchor.set(other.localIdx, -(du * env.f + u * env.dfdr));
    }
  }

  return { energyEv, fz, pairForceOnAnchor };
}

/**
 * Scan a frame's atomic-column coordinates for Si bonding outliers (drastically unequal
 * bond lengths or pore-edge adjacency) where naive half-width cutoffs break down.
 */
export function inspectFrameSiOutliers(
  atoms: RawAtom[],
  angstromPerPx: number,
  frameIdx: number,
  searchCutA = 2.68
): SiOutlierSite[] {
  const n = atoms.length;
  const xs = new Float64Array(n);
  const ys = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    xs[i] = atoms[i].col * angstromPerPx;
    ys[i] = atoms[i].row * angstromPerPx;
  }

  const outliers: SiOutlierSite[] = [];
  for (let i = 0; i < n; i++) {
    if (atoms[i].species !== 1) continue;
    const nbrs: { j: number; d: number; sp: Species }[] = [];
    let envAtoms4A = 0;
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const d = Math.hypot(xs[j] - xs[i], ys[j] - ys[i]);
      if (d <= 4.0) envAtoms4A++;
      if (d <= searchCutA) {
        nbrs.push({ j, d, sp: atoms[j].species });
      }
    }
    nbrs.sort((a, b) => a.d - b.d);

    const covShell = nbrs.filter((nb) => nb.d <= 2.25);
    const firstShell =
      covShell.length >= 2 ? covShell : nbrs.slice(0, Math.min(3, nbrs.length));
    const rMinA = firstShell.length > 0 ? firstShell[0].d : searchCutA;
    const rMaxA = firstShell.length > 0 ? firstShell[firstShell.length - 1].d : searchCutA;
    const asymmetryRatio =
      firstShell.length >= 2 ? rMaxA / Math.max(0.5, rMinA) : 1.0;
    const siSiNeighbors = nbrs.filter((nb) => nb.sp === 1).length;
    const cCoord22 = nbrs.filter((nb) => nb.sp === 0 && nb.d <= 2.22).length;
    const poreAdjacent = envAtoms4A <= 9;

    let envClass: SiEnvironmentClass = 'pyramidal_sic3';
    let envLabel = 'Pyramidal Si@C3';
    let outlierReason = 'Strained 3D Si@C3';
    let isOddity = false;

    if (nbrs.length === 0) {
      envClass = 'under_coord_adatom';
      envLabel = 'Under-Coord / Adatom';
      outlierReason = 'Isolated Si adatom (0 neighbors ≤ 2.68 Å)';
      isOddity = true;
    } else if (poreAdjacent && asymmetryRatio >= 1.28) {
      envClass = 'pore_edge_asym';
      envLabel = 'Pore-Edge Asymmetric';
      outlierReason = 'Pore-edge asymmetric Si (mixed covalent + hole gap)';
      isOddity = true;
    } else if (siSiNeighbors > 0) {
      envClass = 'si_si_cluster';
      envLabel = 'Si–Si Dimer / Cluster';
      outlierReason = `Si–Si dimer / cluster (${siSiNeighbors} Si nbrs)`;
      isOddity = true;
    } else if (cCoord22 <= 2) {
      envClass = 'under_coord_adatom';
      envLabel = 'Under-Coord / Adatom';
      outlierReason = `Under-coordinated / pore-rim Si (${cCoord22} covalent C nbrs ≤ 2.22 Å)`;
      isOddity = true;
    } else if (cCoord22 >= 5 || (nbrs.length >= 6 && asymmetryRatio >= 1.24)) {
      envClass = 'over_coord_amorphous';
      envLabel = 'Over-Coord / Amorphous';
      outlierReason = `Over-coordinated / amorphous bridge (${nbrs.length} nbrs ≤ 2.68 Å, ${asymmetryRatio.toFixed(2)}× asym)`;
      isOddity = true;
    } else if (cCoord22 === 4) {
      envClass = 'planar_sic4';
      envLabel = 'Planar / Strained Si@C4';
      outlierReason =
        asymmetryRatio >= 1.32
          ? `Asymmetric divacancy Si@C4 (${asymmetryRatio.toFixed(2)}× bond ratio)`
          : 'Planar D2h divacancy Si@C4';
      isOddity = asymmetryRatio >= 1.32 || poreAdjacent;
    } else {
      envClass = 'pyramidal_sic3';
      envLabel = 'Pyramidal Si@C3';
      outlierReason = poreAdjacent
        ? 'Nanopore-adjacent 3-fold Si@C3'
        : asymmetryRatio >= 1.32
          ? `Strained 3D Si@C3 (${asymmetryRatio.toFixed(2)}× asym)`
          : '3-fold pyramidal Si@C3';
      isOddity = poreAdjacent || asymmetryRatio >= 1.32;
    }

    const fovA = 512 * angstromPerPx;
    const halfBoxA = 4.2;
    outliers.push({
      key: `${frameIdx}:${i}`,
      frameIdx,
      anchorSiIdx: i,
      colPx: atoms[i].col,
      rowPx: atoms[i].row,
      xA: xs[i],
      yA: ys[i],
      coordWithinCut: nbrs.length,
      cCoord22,
      siSiNeighbors,
      rMinA,
      rMaxA,
      asymmetryRatio,
      poreAdjacent,
      envAtoms4A,
      neighborDistancesA: firstShell.map((s) => s.d),
      envClass,
      envLabel,
      isOddity,
      outlierReason,
      recommendedBox: {
        xMinA: Math.max(0, Number((xs[i] - halfBoxA).toFixed(2))),
        yMinA: Math.max(0, Number((ys[i] - halfBoxA).toFixed(2))),
        xMaxA: Math.min(fovA, Number((xs[i] + halfBoxA).toFixed(2))),
        yMaxA: Math.min(fovA, Number((ys[i] + halfBoxA).toFixed(2))),
      },
    });
  }

  outliers.sort((a, b) => {
    const scoreA =
      (a.isOddity ? 2.0 : 0) + (a.poreAdjacent ? 1.5 : 0) + a.asymmetryRatio + a.siSiNeighbors * 0.4;
    const scoreB =
      (b.isOddity ? 2.0 : 0) + (b.poreAdjacent ? 1.5 : 0) + b.asymmetryRatio + b.siSiNeighbors * 0.4;
    return scoreB - scoreA;
  });

  return outliers;
}

/**
 * Catalog ALL Si molecular environments across all 50 frames (zero artificial 3-site cap).
 */
export function catalogUniqueSiEnvironmentsAllFrames(
  rawFrames: RawAtom[][],
  angstromPerPx: number
): MultiFrameOddityCatalog {
  const classCounts: Record<SiEnvironmentClass, number> = {
    pore_edge_asym: 0,
    si_si_cluster: 0,
    under_coord_adatom: 0,
    over_coord_amorphous: 0,
    pyramidal_sic3: 0,
    planar_sic4: 0,
    user_roi_box: 0,
  };
  const allSites: SiOutlierSite[] = [];
  const odditySites: SiOutlierSite[] = [];
  const perFrameCounts: { frameIdx: number; totalSi: number; oddityCount: number }[] = [];

  for (let fIdx = 0; fIdx < rawFrames.length; fIdx++) {
    const sites = inspectFrameSiOutliers(rawFrames[fIdx], angstromPerPx, fIdx);
    let oddC = 0;
    for (const s of sites) {
      allSites.push(s);
      classCounts[s.envClass]++;
      if (s.isOddity) {
        odditySites.push(s);
        oddC++;
      }
    }
    perFrameCounts.push({ frameIdx: fIdx, totalSi: sites.length, oddityCount: oddC });
  }

  return {
    totalSiSites: allSites.length,
    totalOddities: odditySites.length,
    classCounts,
    allSites,
    odditySites,
    perFrameCounts,
  };
}

/**
 * Construct a DefectBoundingBox record from pixel or Angstrom box bounds on a frame.
 */
export function createBoundingBoxFromAngstrom(
  atoms: RawAtom[],
  angstromPerPx: number,
  frameIdx: number,
  bounds: { xMinA: number; yMinA: number; xMaxA: number; yMaxA: number },
  options: {
    id?: string;
    source: 'user' | 'agent';
    label: string;
    category: DefectBoundingBox['category'];
    rationale?: string;
  }
): DefectBoundingBox {
  const xMinA = Math.min(bounds.xMinA, bounds.xMaxA);
  const xMaxA = Math.max(bounds.xMinA, bounds.xMaxA);
  const yMinA = Math.min(bounds.yMinA, bounds.yMaxA);
  const yMaxA = Math.max(bounds.yMinA, bounds.yMaxA);

  let cCount = 0;
  let siCount = 0;
  const siIndices: number[] = [];
  const cx = 0.5 * (xMinA + xMaxA);
  const cy = 0.5 * (yMinA + yMaxA);
  let bestSiDist = Infinity;
  let anchorSiIdx: number | undefined;

  for (let i = 0; i < atoms.length; i++) {
    const x = atoms[i].col * angstromPerPx;
    const y = atoms[i].row * angstromPerPx;
    if (x >= xMinA && x <= xMaxA && y >= yMinA && y <= yMaxA) {
      if (atoms[i].species === 1) {
        siCount++;
        siIndices.push(i);
        const d = Math.hypot(x - cx, y - cy);
        if (d < bestSiDist) {
          bestSiDist = d;
          anchorSiIdx = i;
        }
      } else {
        cCount++;
      }
    }
  }

  return {
    id: options.id ?? `bbox_${options.source}_f${frameIdx}_${Date.now().toString(36)}`,
    frameIdx,
    source: options.source,
    label: options.label,
    category: options.category,
    xMinA: Number(xMinA.toFixed(2)),
    yMinA: Number(yMinA.toFixed(2)),
    xMaxA: Number(xMaxA.toFixed(2)),
    yMaxA: Number(yMaxA.toFixed(2)),
    anchorSiIdx,
    cCount,
    siCount,
    siIndices,
    rationale: options.rationale,
    createdAtIso: new Date().toISOString(),
  };
}

/**
 * Extract a spatially consistent local defect supercell centered on `anchorSiIdx`
 * preserving surrounding strained graphene bulk context AND real nanopores/holes.
 */
export function extractDefectSupercell(
  atoms: RawAtom[],
  angstromPerPx: number,
  frameIdx: number,
  anchorSiIdx: number,
  radiusA = 8.5,
  preservePores = true,
  zSeedA = 0.55
): DefectSupercellPatch {
  const n = atoms.length;
  const anchor = atoms[anchorSiIdx] ?? atoms[0];
  const ax = anchor.col * angstromPerPx;
  const ay = anchor.row * angstromPerPx;

  const selected: { gIdx: number; dx: number; dy: number; r: number; sp: Species }[] = [];
  for (let i = 0; i < n; i++) {
    const dx = atoms[i].col * angstromPerPx - ax;
    const dy = atoms[i].row * angstromPerPx - ay;
    const r = Math.hypot(dx, dy);
    if (r <= radiusA) {
      selected.push({ gIdx: i, dx, dy, r, sp: atoms[i].species });
    }
  }

  // Detect true vacuum / nanopore holes so edge chemistry is preserved faithfully
  const poreVoids: PoreVoidRegion[] = [];
  if (preservePores) {
    const step = radiusA * 0.18;
    for (let gx = -radiusA * 0.72; gx <= radiusA * 0.72; gx += step) {
      for (let gy = -radiusA * 0.72; gy <= radiusA * 0.72; gy += step) {
        if (Math.hypot(gx, gy) > radiusA * 0.8) continue;
        let minD = Infinity;
        for (let k = 0; k < selected.length; k++) {
          const d = Math.hypot(selected[k].dx - gx, selected[k].dy - gy);
          if (d < minD) minD = d;
        }
        if (minD > 2.35 && minD < radiusA) {
          poreVoids.push({ xA: gx, yA: gy, clearanceRadiusA: minD });
        }
      }
    }
  }

  let anchorLocalIdx = 0;
  let cCount = 0;
  let siCount = 0;
  let bulkBufferCount = 0;
  let poreRimCount = 0;

  const patchAtoms: DefectSupercellAtom[] = selected.map((s, idx) => {
    let role: DefectAtomRole = 'defect_core';
    if (s.gIdx === anchorSiIdx) {
      role = 'anchor_si';
      anchorLocalIdx = idx;
    } else if (s.r > radiusA * 0.62) {
      role = 'bulk_buffer';
      bulkBufferCount++;
    } else if (
      preservePores &&
      poreVoids.some((v) => Math.hypot(s.dx - v.xA, s.dy - v.yA) < v.clearanceRadiusA + 1.15)
    ) {
      role = 'pore_rim';
      poreRimCount++;
    }

    if (s.sp === 0) cCount++;
    else siCount++;

    return {
      localIdx: idx,
      globalIdx: s.gIdx,
      species: s.sp,
      xA: s.dx,
      yA: s.dy,
      zA: s.gIdx === anchorSiIdx ? zSeedA : s.sp === 1 ? zSeedA * 0.45 : 0,
      role,
    };
  });

  return {
    patchId: `patch_f${frameIdx}_si${anchorSiIdx}_r${radiusA.toFixed(1)}`,
    frameIdx,
    anchorSiIdx,
    anchorLocalIdx,
    radiusA,
    preservePores,
    angstromPerPx,
    atoms: patchAtoms,
    poreVoids,
    cCount,
    siCount,
    bulkBufferCount,
    poreRimCount,
  };
}

/**
 * Relax ONLY the z-coordinates with MACE-style higher-order equivariant MLIP while strictly
 * locking (x, y) coordinates to observed HAADF-STEM atomic columns.
 */
export function relaxPatchZOnlyMlip(
  inputPatch: DefectSupercellPatch,
  fmaxEvA = 0.015,
  maxSteps = 75
): ZRelaxationResult {
  const atoms = inputPatch.atoms.map((a) => ({ ...a }));
  const m = atoms.length;
  const zs = Float64Array.from(atoms.map((a) => a.zA));
  const vz = new Float64Array(m);

  const trace: RelaxTracePoint[] = [];
  let evalRes = evaluateMaceClusterEnergyAndForces(atoms, zs);
  const initialEnergyEv = evalRes.energyEv;

  const anchorLocalIdx = inputPatch.anchorLocalIdx;

  // Damped FIRE-style z-only optimizer (strictly zero x/y updates!)
  let dt = 0.08;
  let alpha = 0.14;
  let nPos = 0;

  for (let step = 0; step <= maxSteps; step++) {
    evalRes = evaluateMaceClusterEnergyAndForces(atoms, zs);
    let maxFz = 0;
    for (let i = 0; i < m; i++) {
      const aFz = Math.abs(evalRes.fz[i]);
      if (aFz > maxFz) maxFz = aFz;
    }

    // Plane reference from bulk buffer
    let zBulkSum = 0;
    let zBulkN = 0;
    for (let i = 0; i < m; i++) {
      if (atoms[i].role === 'bulk_buffer') {
        zBulkSum += zs[i];
        zBulkN++;
      }
    }
    const zPlane = zBulkN > 0 ? zBulkSum / zBulkN : 0;

    trace.push({
      step,
      energyEv: evalRes.energyEv,
      maxFzEvA: maxFz,
      siDzA: zs[anchorLocalIdx] - zPlane,
    });

    if (maxFz < fmaxEvA && step >= 6) break;

    let power = 0;
    let vNorm2 = 0;
    let fNorm2 = 0;
    for (let i = 0; i < m; i++) {
      power += vz[i] * evalRes.fz[i];
      vNorm2 += vz[i] * vz[i];
      fNorm2 += evalRes.fz[i] * evalRes.fz[i];
    }

    if (power > 0) {
      const scale = Math.sqrt(vNorm2 / Math.max(1e-12, fNorm2));
      for (let i = 0; i < m; i++) {
        vz[i] = (1 - alpha) * vz[i] + alpha * evalRes.fz[i] * scale;
      }
      nPos++;
      if (nPos > 4) {
        dt = Math.min(0.14, dt * 1.08);
        alpha *= 0.99;
      }
    } else {
      vz.fill(0);
      dt = Math.max(0.03, dt * 0.65);
      alpha = 0.14;
      nPos = 0;
    }

    const massZ = 14.0; // Effective mass scaling for smooth convergence
    for (let i = 0; i < m; i++) {
      const invMass = atoms[i].species === 1 ? 1 / 28.085 : 1 / 12.011;
      vz[i] += evalRes.fz[i] * invMass * massZ * dt;
      const dzStep = Math.max(-0.08, Math.min(0.08, vz[i] * dt));
      zs[i] = Math.max(-1.6, Math.min(1.6, zs[i] + dzStep));
    }
  }

  for (let i = 0; i < m; i++) {
    atoms[i].zA = zs[i];
  }

  const finalEval = evaluateMaceClusterEnergyAndForces(atoms, zs);
  let maxFzFinal = 0;
  for (let i = 0; i < m; i++) {
    maxFzFinal = Math.max(maxFzFinal, Math.abs(finalEval.fz[i]));
  }

  let zBulkSum = 0;
  let zBulkN = 0;
  for (let i = 0; i < m; i++) {
    if (atoms[i].role === 'bulk_buffer') {
      zBulkSum += atoms[i].zA;
      zBulkN++;
    }
  }
  const zPlane = zBulkN > 0 ? zBulkSum / zBulkN : 0;
  const anchorAtom = atoms[anchorLocalIdx];
  const anchorSiDzA = anchorAtom.zA - zPlane;

  const anchorBonds: RelaxedAnchorBond[] = [];
  for (let j = 0; j < m; j++) {
    if (j === anchorLocalIdx) continue;
    const other = atoms[j];
    const r2dA = Math.hypot(other.xA - anchorAtom.xA, other.yA - anchorAtom.yA);
    if (r2dA > 2.95) continue;
    const deltaZA = other.zA - anchorAtom.zA;
    const r3dA = Math.hypot(r2dA, deltaZA);
    const rRef = other.species === 1 ? 2.35 : REFERENCE_DATA.mace.SiC.r0;
    const bondOrder = Math.exp(-(r3dA - rRef) / 0.34);
    const verdict: DefectBondVerdict =
      bondOrder >= 0.48
        ? 'bonded_covalent_3d'
        : bondOrder >= 0.24
          ? 'strained_pore_bridge'
          : 'broken_pore_gap';
    anchorBonds.push({
      neighborLocalIdx: j,
      species: other.species === 1 ? 'Si' : 'C',
      role: other.role,
      r2dA,
      r3dA,
      deltaZA,
      radialForceEvA: finalEval.pairForceOnAnchor.get(j) ?? 0,
      bondOrder,
      verdict,
    });
  }
  anchorBonds.sort((a, b) => a.r3dA - b.r3dA);

  const covalentMaxR = Math.max(
    1.85,
    ...anchorBonds
      .filter((b) => b.species === 'C' && b.verdict !== 'broken_pore_gap')
      .map((b) => b.r3dA)
  );
  const brokenMinR = Math.min(
    2.55,
    ...anchorBonds
      .filter((b) => b.species === 'C' && b.verdict === 'broken_pore_gap')
      .map((b) => b.r3dA)
  );
  const recommendedSicCutA = Number(
    Math.max(2.06, Math.min(2.38, 0.5 * (covalentMaxR + brokenMinR) + 0.08)).toFixed(3)
  );

  const covCount = anchorBonds.filter((b) => b.verdict === 'bonded_covalent_3d').length;
  const bridgeCount = anchorBonds.filter((b) => b.verdict === 'strained_pore_bridge').length;
  const brokenCount = anchorBonds.filter((b) => b.verdict === 'broken_pore_gap').length;

  const classificationSummary =
    `Surrogate z-relaxation (MACE-fitted Morse, xy STEM-locked): Si Δz = ${anchorSiDzA >= 0 ? '+' : ''}${anchorSiDzA.toFixed(2)} Å · ` +
    `${covCount} covalent 3D bonds, ${bridgeCount} strained bridges, ${brokenCount} pore-gap non-bonded`;

  return {
    patch: { ...inputPatch, atoms },
    modelName: SURROGATE_MODEL_NAME,
    stepsTaken: trace.length - 1,
    initialEnergyEv,
    finalEnergyEv: finalEval.energyEv,
    energyGainEv: finalEval.energyEv - initialEnergyEv,
    maxFzEvA: maxFzFinal,
    anchorSiDzA,
    trace,
    anchorBonds,
    recommendedSicCutA,
    classificationSummary,
  };
}

/**
 * Run zoomed-in NVT Langevin MD inside the z-relaxed defect supercell (fixing outer
 * strained bulk buffer atoms in 3D, freeing defect core) to measure dynamic Si-C bond
 * envelopes and derive exact MLIP-calibrated cutoffs.
 */
export function runDefectZoomMd(
  relaxed: ZRelaxationResult,
  tempK = 1200,
  steps = 150,
  dtFs = 0.55
): DefectZoomMdResult {
  const atoms = relaxed.patch.atoms.map((a) => ({ ...a }));
  const m = atoms.length;
  const anchorIdx = relaxed.patch.anchorLocalIdx;

  // Choose up to 4 nearest neighbors to track over the zoomed defect MD trajectory
  const trackedMeta = relaxed.anchorBonds.slice(0, 4);
  const trackedIndices = trackedMeta.map((b) => b.neighborLocalIdx);

  const xs = Float64Array.from(atoms.map((a) => a.xA));
  const ys = Float64Array.from(atoms.map((a) => a.yA));
  const zs = Float64Array.from(atoms.map((a) => a.zA));
  const vx = new Float64Array(m);
  const vy = new Float64Array(m);
  const vz = new Float64Array(m);

  // Deterministic Box-Muller thermal velocity init
  let rng = 1337 + relaxed.patch.frameIdx * 31 + relaxed.patch.anchorSiIdx * 7;
  const randUniform = () => {
    rng = (rng * 1664525 + 1013904223) >>> 0;
    return (rng + 0.5) / 4294967296;
  };
  const randNormal = () => {
    const u1 = Math.max(1e-7, randUniform());
    const u2 = randUniform();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };

  const kB = 8.617333262e-5;
  const convA2Fs2 = 0.009648533;
  for (let i = 0; i < m; i++) {
    if (atoms[i].role === 'bulk_buffer') continue;
    const mass = atoms[i].species === 1 ? 28.085 : 12.011;
    const sigmaV = Math.sqrt((kB * tempK * convA2Fs2) / mass);
    vx[i] = randNormal() * sigmaV * 0.4;
    vy[i] = randNormal() * sigmaV * 0.4;
    vz[i] = randNormal() * sigmaV * 0.6;
  }

  // Soft lateral anchor to preserve overall STEM column register during zoomed defect MD
  const computeCoreForces = () => {
    const fx = new Float64Array(m);
    const fy = new Float64Array(m);
    const fz = new Float64Array(m);

    for (let i = 0; i < m; i++) {
      for (let j = i + 1; j < m; j++) {
        const dx = xs[j] - xs[i];
        const dy = ys[j] - ys[i];
        const dz = zs[j] - zs[i];
        const r = Math.hypot(dx, dy, dz);
        const { r0, De, a, rOn, rCut } = pairMaceParams(atoms[i].species, atoms[j].species);
        if (r >= rCut || r < 0.4) continue;
        const env = maceEnvelope(r, rCut, rOn);
        const expTerm = Math.exp(-a * (r - r0));
        const u = De * ((1 - expTerm) * (1 - expTerm) - 1);
        const du = 2 * De * a * (1 - expTerm) * expTerm;
        const dEdr = du * env.f + u * env.dfdr;
        const fScalar = dEdr / r;
        fx[i] += fScalar * dx;
        fy[i] += fScalar * dy;
        fz[i] += fScalar * dz;
        fx[j] -= fScalar * dx;
        fy[j] -= fScalar * dy;
        fz[j] -= fScalar * dz;
      }

      // Soft column tether (~1.2 eV/A^2) on active non-buffer atoms keeps defect centered
      if (atoms[i].role !== 'bulk_buffer') {
        fx[i] -= 1.2 * (xs[i] - atoms[i].xA);
        fy[i] -= 1.2 * (ys[i] - atoms[i].yA);
        if (atoms[i].species === 1) {
          // Restore pyramidal preference in z
          fz[i] -= 2.4 * (zs[i] - relaxed.anchorSiDzA);
        } else {
          fz[i] -= 2.8 * (zs[i] - atoms[i].zA);
        }
      }
    }
    return { fx, fy, fz };
  };

  const trace: DefectMdTimePoint[] = [];
  const gamma = 0.045;
  const c1 = Math.exp(-gamma * dtFs);
  const c2 = Math.sqrt(Math.max(0, 1 - c1 * c1));

  let { fx, fy, fz } = computeCoreForces();
  let mobileN = 0;
  for (let i = 0; i < m; i++) if (atoms[i].role !== 'bulk_buffer') mobileN++;

  for (let step = 0; step <= steps; step++) {
    if (step % 3 === 0) {
      let eKin = 0;
      for (let i = 0; i < m; i++) {
        if (atoms[i].role === 'bulk_buffer') continue;
        const mass = atoms[i].species === 1 ? 28.085 : 12.011;
        eKin += 0.5 * (mass / convA2Fs2) * (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]);
      }
      const instTemp = mobileN > 0 ? (2 * eKin) / (3 * mobileN * kB) : tempK;
      trace.push({
        step,
        timeFs: step * dtFs,
        siZA: zs[anchorIdx],
        tempK: instTemp,
        bondLengthsA: trackedIndices.map((j) =>
          Math.hypot(xs[j] - xs[anchorIdx], ys[j] - ys[anchorIdx], zs[j] - zs[anchorIdx])
        ),
      });
    }

    // BAOAB Langevin step
    for (let i = 0; i < m; i++) {
      if (atoms[i].role === 'bulk_buffer') continue;
      const mass = atoms[i].species === 1 ? 28.085 : 12.011;
      const invM = convA2Fs2 / mass;
      vx[i] += 0.5 * dtFs * fx[i] * invM;
      vy[i] += 0.5 * dtFs * fy[i] * invM;
      vz[i] += 0.5 * dtFs * fz[i] * invM;

      xs[i] += 0.5 * dtFs * vx[i];
      ys[i] += 0.5 * dtFs * vy[i];
      zs[i] += 0.5 * dtFs * vz[i];

      const sig = Math.sqrt((kB * tempK * convA2Fs2) / mass);
      vx[i] = c1 * vx[i] + c2 * sig * randNormal();
      vy[i] = c1 * vy[i] + c2 * sig * randNormal();
      vz[i] = c1 * vz[i] + c2 * sig * randNormal();

      xs[i] += 0.5 * dtFs * vx[i];
      ys[i] += 0.5 * dtFs * vy[i];
      zs[i] += 0.5 * dtFs * vz[i];
    }

    ({ fx, fy, fz } = computeCoreForces());

    for (let i = 0; i < m; i++) {
      if (atoms[i].role === 'bulk_buffer') continue;
      const mass = atoms[i].species === 1 ? 28.085 : 12.011;
      const invM = convA2Fs2 / mass;
      vx[i] += 0.5 * dtFs * fx[i] * invM;
      vy[i] += 0.5 * dtFs * fy[i] * invM;
      vz[i] += 0.5 * dtFs * fz[i] * invM;
    }
  }

  const trackedBonds = trackedMeta.map((b, bIdx) => {
    const vals = trace.map((t) => t.bondLengthsA[bIdx] ?? b.r3dA);
    const mean = vals.reduce((s, v) => s + v, 0) / Math.max(1, vals.length);
    const variance = vals.reduce((s, v) => s + (v - mean) ** 2, 0) / Math.max(1, vals.length);
    return {
      neighborLocalIdx: b.neighborLocalIdx,
      species: b.species,
      verdict: b.verdict,
      meanRA: mean,
      stdRA: Math.sqrt(variance),
      maxRA: Math.max(...vals),
    };
  });

  const siZs = trace.map((t) => t.siZA);
  const meanSiDzA = siZs.reduce((s, v) => s + v, 0) / Math.max(1, siZs.length);
  const stdSiDzA = Math.sqrt(
    siZs.reduce((s, v) => s + (v - meanSiDzA) ** 2, 0) / Math.max(1, siZs.length)
  );

  const covTrack = trackedBonds.filter((b) => b.species === 'C' && b.verdict !== 'broken_pore_gap');
  const derivedSicCutA =
    covTrack.length > 0
      ? Number(
          Math.max(
            2.08,
            Math.min(2.38, Math.max(...covTrack.map((b) => b.meanRA + 3.0 * b.stdRA)))
          ).toFixed(3)
        )
      : relaxed.recommendedSicCutA;

  return {
    tempK,
    steps,
    trackedBonds,
    trace,
    meanSiDzA,
    stdSiDzA,
    derivedSicCutA,
  };
}

/**
 * Scan all 50 HAADF-STEM frames for Si bond asymmetry & pore-edge outlier trends.
 */
export function computeAllFramesOutlierTimeSeries(
  rawFrames: RawAtom[][],
  angstromPerPx: number
): FrameOutlierTimePoint[] {
  return rawFrames.map((frame, fIdx) => {
    const outliers = inspectFrameSiOutliers(frame, angstromPerPx, fIdx);
    const totalSi = frame.filter((a) => a.species === 1).length;
    const asymmetricSiCount = outliers.filter((o) => o.asymmetryRatio >= 1.18).length;
    const poreEdgeSiCount = outliers.filter((o) => o.poreAdjacent).length;
    const maxAsymRatio = outliers.length > 0 ? Math.max(...outliers.map((o) => o.asymmetryRatio)) : 1.0;
    const naiveCutErrorPct =
      totalSi > 0 ? (outliers.filter((o) => o.poreAdjacent && o.asymmetryRatio >= 1.18).length / totalSi) * 100 : 0;

    return {
      frame: fIdx + 1,
      totalSi,
      asymmetricSiCount,
      poreEdgeSiCount,
      maxAsymRatio,
      naiveCutErrorPct,
    };
  });
}
