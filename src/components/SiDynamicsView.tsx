import { useEffect, useMemo, useRef, useState } from 'react';
import type { FullAnalysisResult } from '../physics/types';
import { MathFormula } from './MathFormula';

interface SiDynamicsViewProps {
  analysis: FullAnalysisResult;
}

export function SiDynamicsView({ analysis }: SiDynamicsViewProps) {
  const { siDynamics, calibration, frameGraphs } = analysis;
  const [selectedTrackId, setSelectedTrackId] = useState<number | null>(
    siDynamics.trajectories[0]?.trackId ?? null
  );
  const [onlyJumpingTracks, setOnlyJumpingTracks] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const visibleTracks = useMemo(() => {
    return onlyJumpingTracks
      ? siDynamics.trajectories.filter((t) => t.jumpCount > 0)
      : siDynamics.trajectories.filter((t) => t.points.length >= 2);
  }, [siDynamics.trajectories, onlyJumpingTracks]);

  const activeTrack = useMemo(
    () => siDynamics.trajectories.find((t) => t.trackId === selectedTrackId) ?? null,
    [siDynamics.trajectories, selectedTrackId]
  );

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = 512;
    const H = 512;
    ctx.fillStyle = '#090D14';
    ctx.fillRect(0, 0, W, H);

    const f0 = frameGraphs[0];
    if (f0) {
      ctx.fillStyle = 'rgba(148, 163, 184, 0.16)';
      for (let i = 0; i < f0.atoms.length; i++) {
        const a = f0.atoms[i];
        if (a.species === 0 && !a.excluded) {
          ctx.fillRect(a.col - 0.8, a.row - 0.8, 1.6, 1.6);
        }
      }
    }

    for (let t = 0; t < visibleTracks.length; t++) {
      const traj = visibleTracks[t];
      const isSelected = traj.trackId === selectedTrackId;
      const pts = traj.points;
      if (pts.length < 2) continue;

      ctx.beginPath();
      ctx.moveTo(pts[0].col, pts[0].row);
      for (let k = 1; k < pts.length; k++) {
        ctx.lineTo(pts[k].col, pts[k].row);
      }
      ctx.strokeStyle = isSelected
        ? '#F8FAFC'
        : traj.jumpCount > 0
          ? 'rgba(245, 158, 11, 0.65)'
          : 'rgba(56, 189, 248, 0.35)';
      ctx.lineWidth = isSelected ? 2.4 : traj.jumpCount > 0 ? 1.3 : 0.9;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(pts[0].col, pts[0].row, isSelected ? 4.2 : 2.2, 0, Math.PI * 2);
      ctx.fillStyle = isSelected ? '#38BDF8' : 'rgba(56, 189, 248, 0.55)';
      ctx.fill();

      const last = pts[pts.length - 1];
      ctx.beginPath();
      ctx.arc(last.col, last.row, isSelected ? 4.8 : 2.6, 0, Math.PI * 2);
      ctx.fillStyle = isSelected ? '#F59E0B' : 'rgba(245, 158, 11, 0.8)';
      ctx.fill();
    }

    const invScale = 1 / calibration.angstromPerPx;
    for (let j = 0; j < siDynamics.jumps.length; j++) {
      const ev = siDynamics.jumps[j];
      const isSel = ev.trackId === selectedTrackId;
      const x1 = ev.fromX * invScale;
      const y1 = ev.fromY * invScale;
      const x2 = ev.toX * invScale;
      const y2 = ev.toY * invScale;

      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.strokeStyle = isSel ? '#F43F5E' : 'rgba(244, 63, 94, 0.72)';
      ctx.lineWidth = isSel ? 2.6 : 1.4;
      ctx.stroke();
    }

    const oneNmPx = 10.0 / calibration.angstromPerPx;
    ctx.fillStyle = 'rgba(9, 13, 20, 0.76)';
    ctx.fillRect(W - oneNmPx - 24, H - 34, oneNmPx + 14, 22);
    ctx.fillStyle = '#F8FAFC';
    ctx.fillRect(W - oneNmPx - 17, H - 17, oneNmPx, 2);
    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.textAlign = 'center';
    ctx.fillText('1.0 nm', W - oneNmPx / 2 - 17, H - 21);
  }, [visibleTracks, selectedTrackId, siDynamics.jumps, calibration.angstromPerPx, frameGraphs]);

  const driftPlot = useMemo(() => {
    const W = 520;
    const H = 130;
    const padL = 40;
    const padR = 14;
    const padT = 14;
    const padB = 26;
    const pW = W - padL - padR;
    const pH = H - padT - padB;
    const pts = siDynamics.frameDriftA;
    const maxMag = Math.max(
      0.5,
      ...pts.map((d) => Math.max(Math.abs(d.dxA), Math.abs(d.dyA)))
    );
    const toX = (f: number) => padL + (f / Math.max(1, pts.length - 1)) * pW;
    const toY = (v: number) => padT + (0.5 - v / (2.2 * maxMag)) * pH;

    const pathDx = pts
      .map((p, i) => `${i === 0 ? 'M' : 'L'}${toX(p.frame).toFixed(1)},${toY(p.dxA).toFixed(1)}`)
      .join(' ');
    const pathDy = pts
      .map((p, i) => `${i === 0 ? 'M' : 'L'}${toX(p.frame).toFixed(1)},${toY(p.dyA).toFixed(1)}`)
      .join(' ');
    return { W, H, padL, padT, pW, pH, maxMag, toX, toY, pathDx, pathDy };
  }, [siDynamics.frameDriftA]);

  return (
    <div className="flex flex-col gap-10">
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <div className="border-t pt-3 border-slate-300">
          <div className="text-[10.5px] font-medium uppercase tracking-[0.06em] text-slate-600">
            Detected Hop Events
          </div>
          <div className="mt-1 flex items-baseline font-mono tabular-nums">
            <span className="text-2xl font-normal text-slate-900">
              {siDynamics.jumps.length}
            </span>
            <span className="ml-1.5 text-[11px] text-slate-500">jumps (1.15–2.85 Å)</span>
          </div>
          <div className="mt-0.5 font-mono text-[10.5px] text-slate-500 tabular-nums">
            {siDynamics.totalSiFramePairs} matched Si frame-pairs
          </div>
        </div>

        <div className="border-t pt-3 border-slate-300">
          <div className="text-[10.5px] font-medium uppercase tracking-[0.06em] text-slate-600">
            Observed Hop Rate Γ_hop
          </div>
          <div className="mt-1 flex items-baseline font-mono tabular-nums">
            <span className="text-2xl font-normal text-slate-900">
              {siDynamics.hopRatePerSec.toExponential(2)}
            </span>
            <span className="ml-1.5 text-[11px] text-slate-500">s⁻¹</span>
          </div>
          <div className="mt-0.5 font-mono text-[10.5px] text-slate-500 tabular-nums">
            Δt = {siDynamics.frameIntervalSec.toFixed(1)} s/frame (Valleti et al.)
          </div>
        </div>

        <div className="border-t pt-3 border-slate-300">
          <div className="text-[10.5px] font-medium uppercase tracking-[0.06em] text-slate-600">
            Kramers Migration Barrier
          </div>
          <div className="mt-1 flex items-baseline font-mono tabular-nums">
            <span className="text-2xl font-normal text-slate-900">
              {siDynamics.kramersBarrierEv.toFixed(2)}
            </span>
            <span className="ml-1.5 text-[11px] text-slate-500">eV</span>
          </div>
          <div className="mt-0.5 font-mono text-[10.5px] text-slate-500 tabular-nums">
            −k_B T_eff ln(Γ_hop / ν_beam)
          </div>
        </div>

        <div className="border-t pt-3 border-slate-300">
          <div className="text-[10.5px] font-medium uppercase tracking-[0.06em] text-slate-600">
            Morse 2-Bond Bridge Saddle
          </div>
          <div className="mt-1 flex items-baseline font-mono tabular-nums">
            <span className="text-2xl font-normal text-slate-900">
              {siDynamics.morseBridgeBarrierEv.toFixed(2)}
            </span>
            <span className="ml-1.5 text-[11px] text-slate-500">eV</span>
          </div>
          <div className="mt-0.5 font-mono text-[10.5px] text-slate-500 tabular-nums">
            Direct C–Si bond-exchange estimate
          </div>
        </div>
      </div>

      {/* LaTeX Kinetics Theory Banner */}
      <section className="grid grid-cols-1 gap-4 border-l px-4 py-3 md:grid-cols-2 border-slate-300">
        <div>
          <div className="text-[11px] font-medium uppercase tracking-[0.08em] text-slate-600">
            Kramers Beam-Activated Escape Law
          </div>
          <MathFormula
            displayMode
            latex={String.raw`\Delta E_{\mathrm{hop}} = -k_B T_{\mathrm{eff}} \ln\!\left(\frac{\Gamma_{\mathrm{hop}}}{\nu_{\mathrm{beam}}}\right), \qquad \Gamma_{\mathrm{hop}} = \frac{N_{\mathrm{jumps}}}{N_{\mathrm{pairs}}\,\Delta t_{\mathrm{frame}}}`}
          />
        </div>
        <div>
          <div className="text-[11px] font-medium uppercase tracking-[0.08em] text-slate-600">
            Hungarian Drift-Corrected Assignment
          </div>
          <MathFormula
            displayMode
            latex={String.raw`\pi^* = \arg\min_{\pi \in \mathcal{P}} \sum_i \left\| \mathbf{r}_i^{(t+1)} - \mathbf{r}_{\pi(i)}^{(t)} - \boldsymbol{\delta}_{\mathrm{med}}^{(t)} \right\|_2^2`}
          />
        </div>
      </section>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,520px)_minmax(0,1fr)]">
        <section className="border-t border-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 py-2.5">
            <div>
              <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
                50-Frame Hungarian Si Trajectory Map
              </h2>
              <p className="mt-0.5 text-[11px] text-slate-500">
                Drift-corrected Si tracks overlaid on Frame 1 bulk carbon lattice
              </p>
            </div>
            <label className="flex cursor-pointer items-center gap-1.5 text-xs text-slate-600">
              <input
                type="checkbox"
                checked={onlyJumpingTracks}
                onChange={(e) => setOnlyJumpingTracks(e.target.checked)}
              />
              <span>Hopping tracks only</span>
            </label>
          </div>

          <div className="py-3">
            <div className="border border-slate-800 bg-[#090D14]">
              <canvas
                ref={canvasRef}
                width={512}
                height={512}
                data-testid="si-trajectory-canvas"
                className="block aspect-square w-full"
              />
            </div>

            <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-600">
              <div className="flex items-center gap-3">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-0.5 w-3 bg-[#38BDF8]" /> Stationary track
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-0.5 w-3 bg-[#F59E0B]" /> Active hopping track
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-0.5 w-3 bg-[#F43F5E]" /> Discrete jump vector
                </span>
              </div>
              {activeTrack && (
                <span className="font-mono text-slate-900 tabular-nums">
                  Selected: Track #{activeTrack.trackId} ({activeTrack.points.length} fr ·{' '}
                  {activeTrack.jumpCount} jumps)
                </span>
              )}
            </div>
          </div>
        </section>

        <div className="flex flex-col gap-8">
          <figure className="sci-figure m-0 border-t border-slate-900 pt-3">
            <div className="flex items-center justify-end">
              <div className="flex items-center gap-3 text-[10px] text-slate-500">
                <span className="inline-flex items-center gap-1">
                  <span className="h-0.5 w-3 bg-blue-600" /> Δx (Å)
                </span>
                <span className="inline-flex items-center gap-1">
                  <span className="h-0.5 w-3 bg-amber-600" /> Δy (Å)
                </span>
              </div>
            </div>
            <div className="py-2">
              <svg
                viewBox={`0 0 ${driftPlot.W} ${driftPlot.H}`}
                className="h-auto w-full"
                role="img"
                aria-label="Frame to frame stage drift chart"
              >
                <rect
                  x={driftPlot.padL}
                  y={driftPlot.padT}
                  width={driftPlot.pW}
                  height={driftPlot.pH}
                  fill="none"
                  stroke="#E5E5E5"
                />
                <line
                  x1={driftPlot.padL}
                  y1={driftPlot.toY(0)}
                  x2={driftPlot.padL + driftPlot.pW}
                  y2={driftPlot.toY(0)}
                  stroke="#D4D0C8"
                  strokeDasharray="3 2"
                />
                <path d={driftPlot.pathDx} fill="none" stroke="#1E3A5F" strokeWidth="1.6" />
                <path d={driftPlot.pathDy} fill="none" stroke="#B4690E" strokeWidth="1.6" />
                <text
                  x={driftPlot.padL - 5}
                  y={driftPlot.padT + 8}
                  textAnchor="end"
                  className="fill-slate-400 font-mono text-[9px]"
                >
                  +{driftPlot.maxMag.toFixed(1)}
                </text>
                <text
                  x={driftPlot.padL - 5}
                  y={driftPlot.toY(0) + 3}
                  textAnchor="end"
                  className="fill-slate-400 font-mono text-[9px]"
                >
                  0.0
                </text>
                <text
                  x={driftPlot.padL - 5}
                  y={driftPlot.padT + driftPlot.pH}
                  textAnchor="end"
                  className="fill-slate-400 font-mono text-[9px]"
                >
                  −{driftPlot.maxMag.toFixed(1)}
                </text>
                {[0, 12, 25, 37, 49].map((fr) => (
                  <text
                    key={fr}
                    x={driftPlot.toX(fr)}
                    y={driftPlot.padT + driftPlot.pH + 12}
                    textAnchor="middle"
                    className="fill-slate-500 font-mono text-[9px]"
                  >
                    Fr {fr + 1}
                  </text>
                ))}
              </svg>
            </div>
            <figcaption className="fig-caption text-[13px]">
              <span className="fig-num" />
              <span className="fig-title">Frame-to-frame rigid stage drift.</span> Median displacement of
              bulk carbon between consecutive frames, resolved into Δx and Δy (Å).
            </figcaption>
          </figure>

          <section className="flex flex-1 flex-col border-t border-slate-900">
            <div className="flex items-center justify-between border-b border-slate-200 py-2.5">
              <h3 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
                Detected Si Hopping Events (Click Row to Highlight Track)
              </h3>
              <span className="font-mono text-[11px] text-slate-500 tabular-nums">
                Showing top {Math.min(25, siDynamics.jumps.length)} of {siDynamics.jumps.length}
              </span>
            </div>

            <div className="max-h-[340px] overflow-y-auto">
              <table className="booktabs">
                <thead className="sticky top-0 bg-[#FAF9F6]">
                  <tr className="border-b border-slate-200 text-[10.5px] uppercase tracking-wider text-slate-500">
                    <th className="px-3 py-2 font-medium">Track</th>
                    <th className="px-3 py-2 font-medium">Transition</th>
                    <th className="px-3 py-2 text-right font-medium">Δr (Å)</th>
                    <th className="px-3 py-2 font-medium">Coordination</th>
                    <th className="px-3 py-2 text-right font-medium">Position (Å)</th>
                  </tr>
                </thead>
                <tbody className=" font-mono text-[11px] tabular-nums">
                  {siDynamics.jumps.slice(0, 25).map((ev, idx) => {
                    const isSel = ev.trackId === selectedTrackId;
                    return (
                      <tr
                        key={`${ev.trackId}-${ev.fromFrame}-${idx}`}
                        onClick={() => setSelectedTrackId(ev.trackId)}
                        className={`cursor-pointer transition-colors ${
                          isSel ? 'bg-blue-50' : 'hover:bg-slate-50'
                        }`}
                      >
                        <td className="px-3 py-2 font-semibold text-slate-900">#{ev.trackId}</td>
                        <td className="px-3 py-2 text-slate-600">
                          Fr {ev.fromFrame + 1} → {ev.toFrame + 1}
                        </td>
                        <td className="px-3 py-2 text-right font-semibold text-rose-700">
                          {ev.displacementA.toFixed(2)}
                        </td>
                        <td className="px-3 py-2 font-sans text-slate-600">
                          {ev.fromRole.replace('_', ' ')} → {ev.toRole.replace('_', ' ')}
                        </td>
                        <td className="px-3 py-2 text-right text-slate-500">
                          ({ev.toX.toFixed(1)}, {ev.toY.toFixed(1)})
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
