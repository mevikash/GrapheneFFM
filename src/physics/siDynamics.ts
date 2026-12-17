import type {
  FrameGraph,
  MorseParams,
  SiDynamicsResult,
  SiJumpEvent,
  SiTrajectory,
} from './types';

/**
 * Exact Hungarian Algorithm (Munkres / Jonker-Volgenant style) for rectangular
 * cost matrices (rows <= cols or rows > cols). Returns array of [rowIdx, colIdx]
 * pairs minimizing total cost.
 */
export function linearSumAssignment(costMatrix: number[][]): [number, number][] {
  const numRows = costMatrix.length;
  if (numRows === 0) return [];
  const numCols = costMatrix[0].length;
  if (numCols === 0) return [];

  // Transpose if rows > cols so n <= m
  const transposed = numRows > numCols;
  const n = transposed ? numCols : numRows;
  const m = transposed ? numRows : numCols;

  const cost: number[][] = Array.from({ length: n + 1 }, (_, i) => {
    const row = new Array<number>(m + 1).fill(0);
    if (i > 0) {
      for (let j = 1; j <= m; j++) {
        row[j] = transposed ? costMatrix[j - 1][i - 1] : costMatrix[i - 1][j - 1];
      }
    }
    return row;
  });

  const u = new Float64Array(n + 1);
  const v = new Float64Array(m + 1);
  const p = new Int32Array(m + 1);
  const way = new Int32Array(m + 1);

  for (let i = 1; i <= n; i++) {
    p[0] = i;
    let j0 = 0;
    const minv = new Float64Array(m + 1).fill(Infinity);
    const used = new Uint8Array(m + 1);

    do {
      used[j0] = 1;
      const i0 = p[j0];
      let delta = Infinity;
      let j1 = 0;
      for (let j = 1; j <= m; j++) {
        if (used[j]) continue;
        const cur = cost[i0][j] - u[i0] - v[j];
        if (cur < minv[j]) {
          minv[j] = cur;
          way[j] = j0;
        }
        if (minv[j] < delta) {
          delta = minv[j];
          j1 = j;
        }
      }
      for (let j = 0; j <= m; j++) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }
      j0 = j1;
    } while (p[j0] !== 0);

    do {
      const j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 !== 0);
  }

  const assignment: [number, number][] = [];
  for (let j = 1; j <= m; j++) {
    if (p[j] > 0) {
      const r = p[j] - 1;
      const c = j - 1;
      assignment.push(transposed ? [c, r] : [r, c]);
    }
  }
  assignment.sort((a, b) => a[0] - b[0]);
  return assignment;
}

/**
 * Estimate rigid global stage drift (dx, dy in Å) between consecutive frames
 * from median nearest-neighbor displacement of bulk Carbon atoms.
 */
function estimateFrameDriftA(prev: FrameGraph, curr: FrameGraph): { dxA: number; dyA: number } {
  const prevC = prev.atoms.filter((a) => a.role === 'C_bulk');
  const currC = curr.atoms.filter((a) => a.role === 'C_bulk');
  if (prevC.length < 20 || currC.length < 20) return { dxA: 0, dyA: 0 };

  // Subsample ~120 bulk carbons for fast robust median drift estimation
  const stride = Math.max(1, Math.floor(prevC.length / 120));
  const dxs: number[] = [];
  const dys: number[] = [];

  for (let i = 0; i < prevC.length; i += stride) {
    const a = prevC[i];
    let bestD2 = 1.0; // Max 1.0 Å drift between consecutive frames
    let bestDx = 0;
    let bestDy = 0;
    let found = false;
    for (let j = 0; j < currC.length; j++) {
      const dx = currC[j].xA - a.xA;
      const dy = currC[j].yA - a.yA;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestDx = dx;
        bestDy = dy;
        found = true;
      }
    }
    if (found) {
      dxs.push(bestDx);
      dys.push(bestDy);
    }
  }

  if (dxs.length < 10) return { dxA: 0, dyA: 0 };
  dxs.sort((a, b) => a - b);
  dys.sort((a, b) => a - b);
  const mid = Math.floor(dxs.length / 2);
  return { dxA: dxs[mid], dyA: dys[mid] };
}

/**
 * Track Si dopants across the 50-frame HAADF-STEM video via Hungarian matching,
 * detect discrete hopping events, and compare Arrhenius/Kramers migration barrier
 * against the Morse C-C bridge barrier.
 */
export function analyzeSiDynamics(
  frameGraphs: FrameGraph[],
  kbtEffEv: number,
  sicMorse: MorseParams,
  options?: {
    frameIntervalSec?: number;
    maxTrackGateA?: number;
    jumpMinA?: number;
    jumpMaxA?: number;
  }
): SiDynamicsResult {
  const frameIntervalSec = options?.frameIntervalSec ?? 33.5; // Valleti et al. 2021 acquisition interval
  const maxTrackGateA = options?.maxTrackGateA ?? 3.6;
  const jumpMinA = options?.jumpMinA ?? 1.15;
  const jumpMaxA = options?.jumpMaxA ?? 2.85;

  const frameDriftA: { frame: number; dxA: number; dyA: number }[] = [{ frame: 0, dxA: 0, dyA: 0 }];
  const jumps: SiJumpEvent[] = [];

  // Active tracks map: trackId -> SiTrajectory
  const trajectories: SiTrajectory[] = [];
  let nextTrackId = 1;

  // Map from atom index in previous frame -> trackId
  let prevSiAtoms = frameGraphs[0]?.atoms.filter((a) => a.species === 1) ?? [];
  let prevTrackIds: number[] = prevSiAtoms.map((a) => {
    const id = nextTrackId++;
    trajectories.push({
      trackId: id,
      points: [
        {
          frame: 0,
          xA: a.xA,
          yA: a.yA,
          row: a.row,
          col: a.col,
          role: a.role,
        },
      ],
      totalPathA: 0,
      netDisplacementA: 0,
      maxStepA: 0,
      jumpCount: 0,
    });
    return id;
  });

  let totalSiFramePairs = 0;

  for (let f = 1; f < frameGraphs.length; f++) {
    const drift = estimateFrameDriftA(frameGraphs[f - 1], frameGraphs[f]);
    frameDriftA.push({ frame: f, dxA: drift.dxA, dyA: drift.dyA });

    const currSiAtoms = frameGraphs[f].atoms.filter((a) => a.species === 1);
    const currTrackIds = new Array<number>(currSiAtoms.length).fill(-1);

    if (prevSiAtoms.length > 0 && currSiAtoms.length > 0) {
      // Build drift-corrected Euclidean distance cost matrix
      const costMatrix: number[][] = prevSiAtoms.map((pa) =>
        currSiAtoms.map((ca) => {
          const dx = ca.xA - pa.xA - drift.dxA;
          const dy = ca.yA - pa.yA - drift.dyA;
          return Math.hypot(dx, dy);
        })
      );

      const matches = linearSumAssignment(costMatrix);
      for (const [rIdx, cIdx] of matches) {
        const stepA = costMatrix[rIdx][cIdx];
        if (stepA <= maxTrackGateA) {
          const trackId = prevTrackIds[rIdx];
          currTrackIds[cIdx] = trackId;
          totalSiFramePairs += 1;

          const traj = trajectories[trackId - 1];
          const pa = prevSiAtoms[rIdx];
          const ca = currSiAtoms[cIdx];

          traj.points.push({
            frame: f,
            xA: ca.xA,
            yA: ca.yA,
            row: ca.row,
            col: ca.col,
            role: ca.role,
          });
          traj.totalPathA += stepA;
          if (stepA > traj.maxStepA) traj.maxStepA = stepA;

          if (stepA >= jumpMinA && stepA <= jumpMaxA) {
            traj.jumpCount += 1;
            jumps.push({
              trackId,
              fromFrame: f - 1,
              toFrame: f,
              displacementA: stepA,
              fromX: pa.xA,
              fromY: pa.yA,
              toX: ca.xA,
              toY: ca.yA,
              fromRole: pa.role,
              toRole: ca.role,
            });
          }
        }
      }
    }

    // Spawn new tracks for unmatched Si atoms (entering FOV or newly detected)
    for (let j = 0; j < currSiAtoms.length; j++) {
      if (currTrackIds[j] === -1) {
        const ca = currSiAtoms[j];
        const id = nextTrackId++;
        currTrackIds[j] = id;
        trajectories.push({
          trackId: id,
          points: [
            {
              frame: f,
              xA: ca.xA,
              yA: ca.yA,
              row: ca.row,
              col: ca.col,
              role: ca.role,
            },
          ],
          totalPathA: 0,
          netDisplacementA: 0,
          maxStepA: 0,
          jumpCount: 0,
        });
      }
    }

    prevSiAtoms = currSiAtoms;
    prevTrackIds = currTrackIds;
  }

  for (const traj of trajectories) {
    if (traj.points.length >= 2) {
      const first = traj.points[0];
      const last = traj.points[traj.points.length - 1];
      traj.netDisplacementA = Math.hypot(last.xA - first.xA, last.yA - first.yA);
    }
  }

  // Sort trajectories by length and activity for clean UI presentation
  trajectories.sort((a, b) => b.points.length - a.points.length || b.jumpCount - a.jumpCount);

  // Kramers / Arrhenius migration barrier under 100 kV e-beam effective excitation:
  // Beam-induced attempt frequency nu_beam ~ 10^2 - 10^4 s^-1 (electron-impact rate per Si atom
  // at typical ~10^8 e^-/(nm^2 s) STEM dose rate), giving physically meaningful eV barrier scale.
  const totalExposureSec = Math.max(frameIntervalSec, totalSiFramePairs * frameIntervalSec);
  const effectiveJumps = Math.max(0.5, jumps.length);
  const hopRatePerSec = effectiveJumps / totalExposureSec;
  const attemptFreqHz = 1e4; // Effective STEM electron-impact excitation attempt rate (s^-1)
  const kramersBarrierEv = Math.max(
    0.4,
    -kbtEffEv * Math.log(Math.min(0.9, hopRatePerSec / attemptFreqHz))
  );

  // Compare with direct-exchange saddle barrier (stretching 2 Si-C bonds across the C-C bridge by ~0.55 Å)
  const stretchDistA = sicMorse.r0 + 0.55;
  const e = Math.exp(-sicMorse.a * (stretchDistA - sicMorse.r0));
  const morseBridgeBarrierEv = 2.0 * sicMorse.De * (1 - e) * (1 - e);

  return {
    trajectories,
    jumps,
    frameDriftA,
    totalSiFramePairs,
    hopRatePerSec,
    attemptFreqHz,
    kramersBarrierEv,
    morseBridgeBarrierEv,
    frameIntervalSec,
  };
}
