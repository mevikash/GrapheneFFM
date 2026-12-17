import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Pause, Play, RotateCcw, SkipBack, SkipForward, ZoomIn, ZoomOut } from 'lucide-react';
import { tersoffCutoff } from '../physics/bondOrder';
import type {
  AgentSiteReview,
  AnalysisConfig,
  ClassifiedAtom,
  CutoffStrategy,
  DefectBoundingBox,
  FullAnalysisResult,
  ShellValleyInfo,
} from '../physics/types';
import { MathFormula } from './MathFormula';

interface StemLatticeViewProps {
  analysis: FullAnalysisResult;
  stemPixels: Uint8Array | null;
  imageSize: number;
  config: AnalysisConfig;
  onUpdateConfig: (partial: Partial<AnalysisConfig>) => void;
  boundingBoxes?: DefectBoundingBox[];
  reviewedSites?: Record<string, AgentSiteReview>;
}

type ViewportMode = 'zcontrast' | 'original';

function ShellCutoffSvg({
  title,
  shell,
  activeRCut,
  switchD,
  accentColor,
}: {
  title: string;
  shell: ShellValleyInfo;
  activeRCut: number;
  switchD: number;
  accentColor: string;
}) {
  const W = 380;
  const H = 148;
  const padL = 32;
  const padR = 14;
  const padT = 18;
  const padB = 28;
  const pW = W - padL - padR;
  const pH = H - padT - padB;

  const toX = (r: number) =>
    padL + ((r - shell.rMinA) / Math.max(0.2, shell.rMaxA - shell.rMinA)) * pW;
  const toY = (v: number) => padT + (1 - Math.max(0, Math.min(1.05, v)) / 1.05) * pH;

  const grPath = shell.histogram
    .map((pt, i) => `${i === 0 ? 'M' : 'L'}${toX(pt.rA).toFixed(1)},${toY(pt.grNorm).toFixed(1)}`)
    .join(' ');

  const fcPts = shell.histogram.map((pt) => {
    const { fc } = tersoffCutoff(pt.rA, activeRCut, switchD);
    return { rA: pt.rA, fc };
  });
  const fcPath = fcPts
    .map((pt, i) => `${i === 0 ? 'M' : 'L'}${toX(pt.rA).toFixed(1)},${toY(pt.fc).toFixed(1)}`)
    .join(' ');

  return (
    <figure className="sci-figure m-0">
      <div>
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full" role="img" aria-label={title}>
          <rect x={padL} y={padT} width={pW} height={pH} fill="none" stroke="#E5E5E5" />

          <rect
            x={Math.max(padL, toX(activeRCut - switchD))}
            y={padT}
            width={Math.max(
              2,
              Math.min(padL + pW, toX(activeRCut + switchD)) -
                Math.max(padL, toX(activeRCut - switchD))
            )}
            height={pH}
            fill="#EDF1F6"
            opacity="0.45"
          />

          <path d={grPath} fill="none" stroke={accentColor} strokeWidth="1.9" />
          <path d={fcPath} fill="none" stroke="#1A1A1A" strokeWidth="1.5" strokeDasharray="4 2.5" />

          <line
            x1={toX(activeRCut)}
            y1={padT}
            x2={toX(activeRCut)}
            y2={padT + pH}
            stroke="#1E3A5F"
            strokeWidth="1.2"
            strokeDasharray="2.5 2"
          />
          <text
            x={toX(activeRCut)}
            y={padT - 5}
            textAnchor="middle"
            className="fill-blue-700 font-mono text-[9px] font-semibold"
          >
            R={activeRCut.toFixed(2)}Å
          </text>

          {[shell.rMinA, (shell.rMinA + shell.rMaxA) * 0.5, shell.rMaxA].map((r) => (
            <text
              key={r}
              x={toX(r)}
              y={padT + pH + 12}
              textAnchor="middle"
              className="fill-slate-500 font-mono text-[9px]"
            >
              {r.toFixed(1)}
            </text>
          ))}

          <text
            x={padL + pW / 2}
            y={H - 3}
            textAnchor="middle"
            className="fill-slate-600 text-[9.5px]"
          >
            Pair distance r (Å)
          </text>
        </svg>
      </div>
      <figcaption className="fig-caption text-[13px]">
        <span className="fig-num" />
        <span className="fig-title">{title}.</span> Solid: 50-frame g(r); dashed: smooth cutoff
        f<sub>c</sub>(r). First peak{' '}
        <span className="font-mono text-[12px]">{shell.firstPeakA.toFixed(2)} Å</span>, valley{' '}
        <span className="font-mono text-[12px]">{shell.valleyCenterA.toFixed(2)} Å</span>, second peak{' '}
        <span className="font-mono text-[12px]">{shell.secondPeakA.toFixed(2)} Å</span>.
      </figcaption>
    </figure>
  );
}

export function StemLatticeView({
  analysis,
  stemPixels,
  imageSize,
  config,
  onUpdateConfig,
  boundingBoxes = [],
  reviewedSites = {},
}: StemLatticeViewProps) {
  const [frameIdx, setFrameIdx] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [fps, setFps] = useState(4);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isDragging, setIsDragging] = useState(false);
  const dragStartRef = useRef({ x: 0, y: 0, panX: 0, panY: 0 });

  const [viewMode, setViewMode] = useState<ViewportMode>('zcontrast');
  const [siIntensityBoost, setSiIntensityBoost] = useState(4.2); // Physical Z_Si/Z_C ^ 1.7 ~ 4.2x
  const [showRawBackground, setShowRawBackground] = useState(true);
  const [showBonds, setShowBonds] = useState(true);
  const [showBulkC, setShowBulkC] = useState(true);
  const [showEdgeC, setShowEdgeC] = useState(true);
  const [showSi, setShowSi] = useState(true);
  const [showBoundingBoxes, setShowBoundingBoxes] = useState(true);

  const [probeInfo, setProbeInfo] = useState<{
    colPx: number;
    rowPx: number;
    xA: number;
    yA: number;
    nearest: ClassifiedAtom | null;
  } | null>(null);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);

  const totalFrames = analysis.frameGraphs.length;
  const safeFrame = Math.min(frameIdx, Math.max(0, totalFrames - 1));
  const currentGraph = analysis.frameGraphs[safeFrame];
  const scale = analysis.calibration.angstromPerPx;

  useEffect(() => {
    if (!isPlaying || totalFrames <= 1) return;
    const id = window.setInterval(() => {
      setFrameIdx((prev) => (prev + 1) % totalFrames);
    }, Math.round(1000 / fps));
    return () => window.clearInterval(id);
  }, [isPlaying, fps, totalFrames]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !currentGraph) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = 512;
    const H = 512;
    ctx.save();
    ctx.fillStyle = '#090D14';
    ctx.fillRect(0, 0, W, H);

    ctx.translate(W / 2 + pan.x, H / 2 + pan.y);
    ctx.scale(zoom, zoom);
    ctx.translate(-W / 2, -H / 2);

    const drawRawStemFrame = (preserveOriginalGray: boolean) => {
      if (!stemPixels || stemPixels.length < (safeFrame + 1) * imageSize * imageSize) return;
      if (!offscreenRef.current) {
        offscreenRef.current = document.createElement('canvas');
        offscreenRef.current.width = imageSize;
        offscreenRef.current.height = imageSize;
      }
      const offCtx = offscreenRef.current.getContext('2d');
      if (!offCtx) return;
      const imgData = offCtx.createImageData(imageSize, imageSize);
      const dst = imgData.data;
      const base = safeFrame * imageSize * imageSize;
      for (let i = 0; i < imageSize * imageSize; i++) {
        const v = stemPixels[base + i];
        const p = i * 4;
        if (preserveOriginalGray) {
          dst[p] = v;
          dst[p + 1] = v;
          dst[p + 2] = v;
        } else {
          // Slightly cooled carbon background so high-Z Silicon pops vividly
          dst[p] = Math.min(255, Math.round(v * 0.86));
          dst[p + 1] = Math.min(255, Math.round(v * 0.91));
          dst[p + 2] = Math.min(255, Math.round(v * 0.98));
        }
        dst[p + 3] = 255;
      }
      offCtx.putImageData(imgData, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(offscreenRef.current, 0, 0, W, H);
    };

    if (viewMode === 'original') {
      // Unmodified raw 512x512 grayscale HAADF-STEM frame with ZERO overlays
      drawRawStemFrame(true);
    } else {
      // Z-Contrast Lattice (Silicon visually much more intense than Carbon)
      if (showRawBackground) {
        drawRawStemFrame(false);
      }

      if (showBonds) {
        const atoms = currentGraph.atoms;
        for (let b = 0; b < currentGraph.bonds.length; b++) {
          const edge = currentGraph.bonds[b];
          if (edge.excluded && !showEdgeC) continue;
          const a1 = atoms[edge.i];
          const a2 = atoms[edge.j];
          const alphaScale = Math.max(0.35, edge.weightFc);

          ctx.beginPath();
          ctx.moveTo(a1.col, a1.row);
          ctx.lineTo(a2.col, a2.row);

          if (edge.type === 'Si-Si') {
            ctx.strokeStyle = `rgba(244, 63, 94, ${(0.95 * alphaScale).toFixed(2)})`;
            ctx.lineWidth = 2.0 / Math.sqrt(zoom);
          } else if (edge.type === 'Si-C') {
            ctx.strokeStyle =
              edge.siRole === 'Si_4fold'
                ? `rgba(45, 212, 191, ${(0.95 * alphaScale).toFixed(2)})`
                : `rgba(251, 191, 36, ${(0.95 * alphaScale).toFixed(2)})`;
            ctx.lineWidth = 1.65 / Math.sqrt(zoom);
          } else if (edge.excluded) {
            ctx.strokeStyle = 'rgba(244, 63, 94, 0.25)';
            ctx.lineWidth = 0.65 / Math.sqrt(zoom);
          } else {
            ctx.strokeStyle = `rgba(56, 189, 248, ${(0.32 * alphaScale).toFixed(2)})`;
            ctx.lineWidth = 0.75 / Math.sqrt(zoom);
          }
          ctx.stroke();
        }
      }

      // Carbon atoms intentionally dimmer & smaller so Silicon Z^1.7 luminance dominates
      const rC = 1.55 / Math.sqrt(zoom);
      const rSiCore = (3.3 + siIntensityBoost * 0.45) / Math.sqrt(zoom);
      const rSiHalo = (6.0 + siIntensityBoost * 1.45) / Math.sqrt(zoom);

      for (let i = 0; i < currentGraph.atoms.length; i++) {
        const atom = currentGraph.atoms[i];
        if (atom.species !== 0) continue;

        if (atom.role === 'C_edge') {
          if (!showEdgeC) continue;
          ctx.beginPath();
          ctx.arc(atom.col, atom.row, rC, 0, Math.PI * 2);
          ctx.fillStyle = config.excludeEdgeAtoms
            ? 'rgba(244, 63, 94, 0.45)'
            : 'rgba(148, 163, 184, 0.50)';
          ctx.fill();
        } else {
          if (!showBulkC) continue;
          ctx.beginPath();
          ctx.arc(atom.col, atom.row, rC, 0, Math.PI * 2);
          ctx.fillStyle =
            atom.role === 'C_si_neighbor'
              ? 'rgba(186, 230, 253, 0.72)'
              : 'rgba(56, 189, 248, 0.48)';
          ctx.fill();
        }
      }

      // Silicon atoms: intense Z^1.7 HAADF radial bloom + hot incandescent core
      if (showSi) {
        for (let i = 0; i < currentGraph.atoms.length; i++) {
          const atom = currentGraph.atoms[i];
          if (atom.species !== 1) continue;

          const haloColor =
            atom.role === 'Si_4fold'
              ? 'rgba(45, 212, 191, 0.85)'
              : atom.role === 'Si_other'
                ? 'rgba(244, 63, 94, 0.85)'
                : 'rgba(251, 191, 36, 0.90)';

          const haloGrad = ctx.createRadialGradient(
            atom.col,
            atom.row,
            0.3,
            atom.col,
            atom.row,
            rSiHalo
          );
          haloGrad.addColorStop(0, '#FFFFFF');
          haloGrad.addColorStop(0.28, haloColor);
          haloGrad.addColorStop(1, 'rgba(251, 191, 36, 0)');
          ctx.fillStyle = haloGrad;
          ctx.beginPath();
          ctx.arc(atom.col, atom.row, rSiHalo, 0, Math.PI * 2);
          ctx.fill();

          ctx.beginPath();
          ctx.arc(atom.col, atom.row, rSiCore, 0, Math.PI * 2);
          ctx.fillStyle =
            atom.role === 'Si_4fold'
              ? '#2DD4BF'
              : atom.role === 'Si_other'
                ? '#FB7185'
                : '#FBBF24';
          ctx.fill();
          ctx.lineWidth = 1.25 / Math.sqrt(zoom);
          ctx.strokeStyle = '#FFFFFF';
          ctx.stroke();

          // Bright white Z-contrast center pin
          ctx.beginPath();
          ctx.arc(atom.col, atom.row, Math.max(1.1, rSiCore * 0.4), 0, Math.PI * 2);
          ctx.fillStyle = '#FFFFFF';
          ctx.fill();
        }
      }
    }

    if (showBoundingBoxes && viewMode !== 'original') {
      const frameBoxes = boundingBoxes.filter((b) => b.frameIdx === safeFrame);
      for (const box of frameBoxes) {
        const x0 = box.xMinA / scale;
        const y0 = box.yMinA / scale;
        const bw = (box.xMaxA - box.xMinA) / scale;
        const bh = (box.yMaxA - box.yMinA) / scale;
        ctx.save();
        ctx.strokeStyle = box.source === 'agent' ? '#34D399' : '#22D3EE';
        ctx.lineWidth = 1.6 / Math.sqrt(zoom);
        ctx.setLineDash(box.source === 'agent' ? [] : [4 / Math.sqrt(zoom), 3 / Math.sqrt(zoom)]);
        ctx.strokeRect(x0, y0, bw, bh);
        ctx.fillStyle = box.source === 'agent' ? 'rgba(52, 211, 153, 0.12)' : 'rgba(34, 211, 238, 0.10)';
        ctx.fillRect(x0, y0, bw, bh);
        ctx.font = `600 ${Math.max(8, Math.round(9 / Math.sqrt(zoom)))}px "IBM Plex Mono", monospace`;
        ctx.fillStyle = box.source === 'agent' ? '#6EE7B7' : '#67E8F9';
        ctx.fillText(box.label.slice(0, 22), x0 + 3, Math.max(10, y0 - 4));
        ctx.restore();
      }

      // Highlight Agent+MACE reviewed Si sites
      for (const atom of currentGraph.atoms) {
        if (atom.species !== 1) continue;
        if (reviewedSites[`${safeFrame}:${atom.id}`]) {
          ctx.beginPath();
          ctx.arc(atom.col, atom.row, 9.5 / Math.sqrt(zoom), 0, Math.PI * 2);
          ctx.strokeStyle = '#34D399';
          ctx.lineWidth = 1.5 / Math.sqrt(zoom);
          ctx.stroke();
        }
      }
    }

    if (probeInfo?.nearest && viewMode !== 'original') {
      const na = probeInfo.nearest;
      ctx.beginPath();
      ctx.arc(na.col, na.row, 8.0 / Math.sqrt(zoom), 0, Math.PI * 2);
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 1.6 / Math.sqrt(zoom);
      ctx.stroke();
    }

    ctx.restore();

    const oneNmPx = (10.0 / scale) * zoom;
    const nmLabel = oneNmPx > 180 ? '0.5 nm' : '1.0 nm';
    const actualBarW = oneNmPx > 180 ? oneNmPx * 0.5 : oneNmPx;

    ctx.save();
    ctx.fillStyle = 'rgba(9, 13, 20, 0.78)';
    ctx.fillRect(W - actualBarW - 24, H - 36, actualBarW + 14, 24);
    ctx.fillStyle = '#F8FAFC';
    ctx.fillRect(W - actualBarW - 17, H - 19, actualBarW, 2.5);
    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.textAlign = 'center';
    ctx.fillText(nmLabel, W - actualBarW / 2 - 17, H - 23);
    ctx.restore();
  }, [
    currentGraph,
    stemPixels,
    imageSize,
    safeFrame,
    zoom,
    pan,
    viewMode,
    siIntensityBoost,
    showRawBackground,
    showBonds,
    showBulkC,
    showEdgeC,
    showSi,
    showBoundingBoxes,
    boundingBoxes,
    reviewedSites,
    config.excludeEdgeAtoms,
    probeInfo,
    scale,
  ]);

  const screenToImageCoords = (clientX: number, clientY: number, rect: DOMRect) => {
    const cx = ((clientX - rect.left) / rect.width) * 512;
    const cy = ((clientY - rect.top) / rect.height) * 512;
    const colPx = (cx - 256 - pan.x) / zoom + 256;
    const rowPx = (cy - 256 - pan.y) / zoom + 256;
    return { colPx, rowPx };
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (isDragging) {
      const dx = ((e.clientX - dragStartRef.current.x) / rect.width) * 512;
      const dy = ((e.clientY - dragStartRef.current.y) / rect.height) * 512;
      setPan({ x: dragStartRef.current.panX + dx, y: dragStartRef.current.panY + dy });
      return;
    }

    const { colPx, rowPx } = screenToImageCoords(e.clientX, e.clientY, rect);
    if (colPx < 0 || colPx > 512 || rowPx < 0 || rowPx > 512) {
      setProbeInfo(null);
      return;
    }

    let nearest: ClassifiedAtom | null = null;
    let bestD = 9.0 / Math.sqrt(zoom);
    for (let i = 0; i < currentGraph.atoms.length; i++) {
      const a = currentGraph.atoms[i];
      const d = Math.hypot(a.col - colPx, a.row - rowPx);
      if (d < bestD) {
        bestD = d;
        nearest = a;
      }
    }

    setProbeInfo({
      colPx,
      rowPx,
      xA: colPx * scale,
      yA: rowPx * scale,
      nearest,
    });
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (zoom <= 1) return;
    setIsDragging(true);
    dragStartRef.current = { x: e.clientX, y: e.clientY, panX: pan.x, panY: pan.y };
  };

  const calHistSvg = useMemo(() => {
    const bins = analysis.calibration.histogram;
    const maxCount = Math.max(1, ...bins.map((b) => b.count));
    const minPx = 5.0;
    const maxPx = 19.0;
    const W = 540;
    const H = 138;
    const padL = 36;
    const padR = 14;
    const padT = 22;
    const padB = 26;
    const pW = W - padL - padR;
    const pH = H - padT - padB;
    const toX = (px: number) => padL + ((px - minPx) / (maxPx - minPx)) * pW;
    const toY = (c: number) => padT + (1 - c / maxCount) * pH;
    return { bins, maxCount, W, H, padL, padT, pW, pH, toX, toY };
  }, [analysis.calibration]);

  const frameEvolutionSvg = useMemo(() => {
    const W = 760;
    const H = 112;
    const padL = 32;
    const padR = 14;
    const padT = 14;
    const padB = 24;
    const pW = W - padL - padR;
    const pH = H - padT - padB;
    const maxSi = Math.max(
      14,
      ...analysis.frameGraphs.map((g) => Math.max(g.counts.si3Fold, g.counts.si4Fold, g.counts.totalSi))
    );
    const toX = (idx: number) =>
      padL + (idx / Math.max(1, analysis.frameGraphs.length - 1)) * pW;
    const toY = (val: number) => padT + (1 - val / maxSi) * pH;
    const pathSi3 = analysis.frameGraphs
      .map((g, i) => `${i === 0 ? 'M' : 'L'}${toX(i).toFixed(1)},${toY(g.counts.si3Fold).toFixed(1)}`)
      .join(' ');
    const pathSi4 = analysis.frameGraphs
      .map((g, i) => `${i === 0 ? 'M' : 'L'}${toX(i).toFixed(1)},${toY(g.counts.si4Fold).toFixed(1)}`)
      .join(' ');
    const pathSiTotal = analysis.frameGraphs
      .map((g, i) => `${i === 0 ? 'M' : 'L'}${toX(i).toFixed(1)},${toY(g.counts.totalSi).toFixed(1)}`)
      .join(' ');
    return { W, H, padL, padT, pW, pH, maxSi, toX, toY, pathSi3, pathSi4, pathSiTotal };
  }, [analysis.frameGraphs]);

  return (
    <div className="grid grid-cols-1 items-start gap-x-10 gap-y-8 lg:grid-cols-[300px_minmax(0,1fr)]">
      {/* Left Control & Parameter Console */}
      <aside className="flex flex-col gap-7 lg:border-r lg:border-slate-200 lg:pr-8">
        <section className="border-t pt-4 border-slate-900">
          <div className="flex items-center justify-between">
            <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
              STEM Sequence Transport
            </h2>
            <span className="font-mono text-xs font-semibold text-blue-700 tabular-nums">
              Frame {safeFrame + 1} / {totalFrames}
            </span>
          </div>

          <div className="mt-3 flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => {
                setIsPlaying(false);
                setFrameIdx((f) => (f - 1 + totalFrames) % totalFrames);
              }}
              aria-label="Previous STEM frame"
              className="flex h-8 w-8 items-center justify-center border border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100"
            >
              <SkipBack className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setIsPlaying((p) => !p)}
              aria-label={isPlaying ? 'Pause STEM playback' : 'Play STEM playback'}
              className="flex h-8 flex-1 items-center justify-center gap-1.5 border border-blue-600 bg-blue-600 text-xs font-medium text-white hover:bg-blue-700"
            >
              {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
              <span>{isPlaying ? 'Pause' : 'Play 50 Frames'}</span>
            </button>
            <button
              type="button"
              onClick={() => {
                setIsPlaying(false);
                setFrameIdx((f) => (f + 1) % totalFrames);
              }}
              aria-label="Next STEM frame"
              className="flex h-8 w-8 items-center justify-center border border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100"
            >
              <SkipForward className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="mt-3">
            <label htmlFor="stem-frame-slider" className="sr-only">
              Select STEM Frame
            </label>
            <input
              id="stem-frame-slider"
              type="range"
              min={0}
              max={Math.max(0, totalFrames - 1)}
              value={safeFrame}
              onChange={(e) => {
                setIsPlaying(false);
                setFrameIdx(Number(e.target.value));
              }}
              className="w-full"
            />
            <div className="mt-1 flex items-center justify-between font-mono text-[11px] text-slate-500 tabular-nums">
              <span>t = {(safeFrame * 33.5).toFixed(0)} s</span>
              <div className="flex items-center gap-1">
                <span>Speed:</span>
                {[2, 4, 8].map((rate) => (
                  <button
                    key={rate}
                    type="button"
                    onClick={() => setFps(rate)}
                    className={`px-1.5 py-0.5 text-[10px] ${
                      fps === rate
                        ? 'bg-blue-600 text-white'
                        : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                    }`}
                  >
                    {rate} fps
                  </button>
                ))}
              </div>
            </div>
          </div>
        </section>

        {/* Image Representation & Si Intensity Controls */}
        <section className="border-t pt-4 border-slate-900">
          <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
            Microscopy Display Mode
          </h2>
          <div className="mt-2.5 grid grid-cols-1 gap-1.5">
            {(
              [
                [
                  'zcontrast',
                  'Z-Contrast Lattice (Si > C Boosted)',
                  `HAADF Z¹·⁷ contrast: Si ${siIntensityBoost.toFixed(1)}× brighter than C`,
                ],
                [
                  'original',
                  'Original Image (Unmodified Raw STEM)',
                  'Pure 512×512 grayscale HAADF-STEM · Zero overlays',
                ],
              ] as [ViewportMode, string, string][]
            ).map(([id, label, sub]) => (
              <button
                key={id}
                type="button"
                onClick={() => setViewMode(id)}
                className={`border-l-2 py-1.5 pl-3 pr-2 text-left transition-colors ${
                  viewMode === id
                    ? 'border-blue-600 bg-blue-50/60 text-blue-900'
                    : 'border-transparent bg-transparent text-slate-700 hover:border-slate-300 hover:bg-slate-50'
                }`}
              >
                <div className="text-xs font-semibold">{label}</div>
                <div className="font-mono text-[10px] text-slate-500">{sub}</div>
              </button>
            ))}
          </div>

          <div className="mt-3 border-t border-slate-100 pt-2.5">
            <div className="flex justify-between text-xs">
              <label htmlFor="si-boost-slider" className="text-slate-600">
                Si Luminance Gain (Z¹·⁷)
              </label>
              <span className="font-mono font-semibold text-amber-700 tabular-nums">
                {siIntensityBoost.toFixed(1)}×
              </span>
            </div>
            <input
              id="si-boost-slider"
              type="range"
              min={1.5}
              max={5.0}
              step={0.1}
              value={siIntensityBoost}
              onChange={(e) => setSiIntensityBoost(Number(e.target.value))}
              className="mt-1 w-full"
            />
          </div>
        </section>

        {/* Smooth Multi-Frame Cutoff Strategy */}
        <section className="border-t pt-4 border-slate-900">
          <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
            50-Frame Smooth Cutoff Strategy
          </h2>
          <p className="mt-1 text-[11px] leading-relaxed text-slate-500">
            Empirical shell-valley detection across C–C, Si–C, and Si–Si pairs with smooth cosine switching.
          </p>

          <div className="mt-2.5 grid grid-cols-1 gap-1.5">
            {(
              [
                [
                  'adaptive',
                  'Adaptive 50-Frame Shell Gap',
                  `C–C ${analysis.calibration.ccShell.valleyCenterA.toFixed(2)}Å · Si–C ${analysis.calibration.sicShell.valleyCenterA.toFixed(2)}Å · Si–Si ${analysis.calibration.sisiShell.valleyCenterA.toFixed(2)}Å`,
                ],
                [
                  'lindsay2010',
                  'Lindsay–Broido (2010) + Erhart–Albe ABOP',
                  'R_CC=1.95Å · R_SiC=2.34Å · R_SiSi=2.82Å',
                ],
                [
                  'custom',
                  'Custom / LLM-Tuned Radii',
                  `C–C ${config.rCutCcA.toFixed(2)}Å · Si–C ${config.rCutSicA.toFixed(2)}Å · Si–Si ${config.rCutSisiA.toFixed(2)}Å`,
                ],
              ] as [CutoffStrategy, string, string][]
            ).map(([id, label, sub]) => (
              <button
                key={id}
                type="button"
                onClick={() => onUpdateConfig({ cutoffStrategy: id })}
                className={`border-l-2 py-2 pl-3 pr-2 text-left transition-colors ${
                  config.cutoffStrategy === id
                    ? 'border-blue-600 bg-blue-50/60 text-blue-900'
                    : 'border-transparent bg-transparent text-slate-700 hover:border-slate-300 hover:bg-slate-50'
                }`}
              >
                <div className="text-xs font-semibold">{label}</div>
                <div className="font-mono text-[10px] text-slate-500">{sub}</div>
              </button>
            ))}
          </div>

          <div className="mt-3 space-y-2.5 border-t border-slate-100 pt-3">
            <div>
              <div className="flex justify-between text-xs">
                <label htmlFor="switch-d-slider" className="text-slate-600">
                  Switching Half-Width (D)
                </label>
                <span className="font-mono font-medium text-slate-900 tabular-nums">
                  ±{config.cutoffSwitchDA.toFixed(2)} Å
                </span>
              </div>
              <input
                id="switch-d-slider"
                type="range"
                min={0.06}
                max={0.28}
                step={0.02}
                value={config.cutoffSwitchDA}
                onChange={(e) => onUpdateConfig({ cutoffSwitchDA: Number(e.target.value) })}
                className="mt-1 w-full"
              />
            </div>

            {config.cutoffStrategy === 'custom' && (
              <>
                <div>
                  <div className="flex justify-between text-xs">
                    <label htmlFor="rcut-cc-slider" className="text-slate-600">
                      C–C Cutoff Center (R_CC)
                    </label>
                    <span className="font-mono font-medium text-slate-900 tabular-nums">
                      {config.rCutCcA.toFixed(2)} Å
                    </span>
                  </div>
                  <input
                    id="rcut-cc-slider"
                    type="range"
                    min={1.65}
                    max={2.05}
                    step={0.01}
                    value={config.rCutCcA}
                    onChange={(e) => onUpdateConfig({ rCutCcA: Number(e.target.value) })}
                    className="mt-1 w-full"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-xs">
                    <label htmlFor="rcut-sic-slider" className="text-slate-600">
                      Si–C Cutoff Center (R_SiC)
                    </label>
                    <span className="font-mono font-medium text-slate-900 tabular-nums">
                      {config.rCutSicA.toFixed(2)} Å
                    </span>
                  </div>
                  <input
                    id="rcut-sic-slider"
                    type="range"
                    min={1.95}
                    max={2.45}
                    step={0.02}
                    value={config.rCutSicA}
                    onChange={(e) => onUpdateConfig({ rCutSicA: Number(e.target.value) })}
                    className="mt-1 w-full"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-xs">
                    <label htmlFor="rcut-sisi-slider" className="text-slate-600">
                      Si–Si Cutoff Center (R_SiSi)
                    </label>
                    <span className="font-mono font-medium text-slate-900 tabular-nums">
                      {config.rCutSisiA.toFixed(2)} Å
                    </span>
                  </div>
                  <input
                    id="rcut-sisi-slider"
                    type="range"
                    min={2.35}
                    max={3.05}
                    step={0.02}
                    value={config.rCutSisiA}
                    onChange={(e) => onUpdateConfig({ rCutSisiA: Number(e.target.value) })}
                    className="mt-1 w-full"
                  />
                </div>
              </>
            )}

            <label className="flex cursor-pointer items-center justify-between pt-1 text-xs text-slate-700">
              <span>Mask Under-Coordinated Edge C</span>
              <input
                type="checkbox"
                checked={config.excludeEdgeAtoms}
                onChange={(e) => onUpdateConfig({ excludeEdgeAtoms: e.target.checked })}
              />
            </label>
          </div>
        </section>

        {/* LaTeX Smooth Cutoff Formulation */}
        <section className="border-l pl-3.5 py-1 border-slate-300">
          <h3 className="text-[11px] font-medium uppercase tracking-[0.08em] text-slate-600">
            Smooth Cutoff &amp; Shell-Gap Theory
          </h3>
          <MathFormula
            displayMode
            className="[&_.katex]:!text-[0.76rem]"
            latex={String.raw`f_c(r) = \tfrac{1}{2} - \tfrac{1}{2}\sin\!\left(\tfrac{\pi(r-R)}{2D}\right)`}
          />
          <MathFormula
            displayMode
            className="[&_.katex]:!text-[0.74rem]"
            latex={String.raw`I_{\mathrm{HAADF}} \propto Z^{1.7} \implies \frac{I_{\mathrm{Si}}}{I_{\mathrm{C}}} \approx \left(\frac{14}{6}\right)^{1.7}\!\approx 4.2`}
          />
        </section>

        {/* Species & Bond Overlay Visibility (for Z-Contrast Mode) */}
        <section className="border-t pt-4 border-slate-900">
          <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
            Z-Contrast Overlays &amp; Counts (Fr {safeFrame + 1})
          </h2>
          <div className="mt-2.5 space-y-2 text-xs text-slate-700">
            <label className="flex cursor-pointer items-center justify-between">
              <span className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={showRawBackground}
                  onChange={(e) => setShowRawBackground(e.target.checked)}
                />
                <span>HAADF Grayscale Base</span>
              </span>
              <span className="font-mono text-[10px] text-slate-400">100 kV</span>
            </label>
            <label className="flex cursor-pointer items-center justify-between">
              <span className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={showBonds}
                  onChange={(e) => setShowBonds(e.target.checked)}
                />
                <span>Weighted Bond Graph</span>
              </span>
              <span className="font-mono text-[10px] text-slate-400">
                {currentGraph.bonds.filter((b) => !b.excluded).length}
              </span>
            </label>
            <label className="flex cursor-pointer items-center justify-between">
              <span className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={showBulkC}
                  onChange={(e) => setShowBulkC(e.target.checked)}
                />
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2 w-2 rounded-full bg-[#38BDF8]" />
                  Bulk + Nbr Carbon (C)
                </span>
              </span>
              <span className="font-mono text-[11px] tabular-nums text-slate-600">
                {currentGraph.counts.cBulk + currentGraph.counts.cSiNeighbor}
              </span>
            </label>
            <label className="flex cursor-pointer items-center justify-between">
              <span className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={showEdgeC}
                  onChange={(e) => setShowEdgeC(e.target.checked)}
                />
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2 w-2 rounded-full bg-[#FB7185]" />
                  Edge Carbon ({analysis.summaryCounts.edgeMaskedPct.toFixed(1)}%)
                </span>
              </span>
              <span className="font-mono text-[11px] tabular-nums text-slate-600">
                {currentGraph.counts.cEdge}
              </span>
            </label>
            <label className="flex cursor-pointer items-center justify-between">
              <span className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={showSi}
                  onChange={(e) => setShowSi(e.target.checked)}
                />
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full bg-[#FBBF24] ring-1 ring-[#B45309]" />
                  Silicon (Si@C3 / Si@C4)
                </span>
              </span>
              <span className="font-mono text-[11px] tabular-nums text-amber-800 font-semibold">
                {currentGraph.counts.si3Fold}/{currentGraph.counts.si4Fold}
              </span>
            </label>
            <label className="flex cursor-pointer items-center justify-between border-t border-slate-100 pt-2">
              <span className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={showBoundingBoxes}
                  onChange={(e) => setShowBoundingBoxes(e.target.checked)}
                />
                <span>Defect / Agent Bounding Boxes</span>
              </span>
              <span className="font-mono text-[10px] text-emerald-700">
                {boundingBoxes.filter((b) => b.frameIdx === safeFrame).length}
              </span>
            </label>
          </div>
        </section>
      </aside>

      {/* Main Microscopy Stage + 50-Frame Shell Valleys */}
      <div className="flex flex-col gap-8">
        <section className="border-t border-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 py-2.5">
            <div className="flex flex-wrap items-baseline gap-x-3 gap-y-0.5">
              <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
                HAADF-STEM Atomic Lattice Viewport
              </h2>
              <span className="font-mono text-[11px] text-slate-500 tabular-nums">
                Scale: {scale.toFixed(4)} Å/px · FOV: {analysis.calibration.fovNm.toFixed(2)} nm ·{' '}
                R_CC={analysis.effectiveRCutCcA.toFixed(2)} · R_SiC=
                {analysis.effectiveRCutSicA.toFixed(2)} · R_SiSi=
                {analysis.effectiveRCutSisiA.toFixed(2)} Å
              </span>
            </div>

            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={() => setZoom((z) => Math.max(1, Number((z - 0.5).toFixed(1))))}
                aria-label="Zoom out STEM canvas"
                className="flex h-7 w-7 items-center justify-center border border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100"
              >
                <ZoomOut className="h-3.5 w-3.5" />
              </button>
              <span className="min-w-[42px] text-center font-mono text-[11px] text-slate-700 tabular-nums">
                {zoom.toFixed(1)}×
              </span>
              <button
                type="button"
                onClick={() => setZoom((z) => Math.min(3.5, Number((z + 0.5).toFixed(1))))}
                aria-label="Zoom in STEM canvas"
                className="flex h-7 w-7 items-center justify-center border border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100"
              >
                <ZoomIn className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={() => {
                  setZoom(1);
                  setPan({ x: 0, y: 0 });
                }}
                aria-label="Reset zoom and pan"
                className="ml-1 flex h-7 items-center gap-1 border border-slate-200 bg-slate-50 px-2 text-[11px] text-slate-700 hover:bg-slate-100"
              >
                <RotateCcw className="h-3 w-3" />
                <span>Reset</span>
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-8 py-4 xl:grid-cols-[minmax(0,520px)_minmax(0,1fr)]">
            <div className="relative mx-auto w-full max-w-[520px] self-start border border-slate-800 bg-[#090D14]">
              <canvas
                ref={canvasRef}
                width={512}
                height={512}
                data-testid="stem-canvas"
                onMouseMove={handleMouseMove}
                onMouseDown={handleMouseDown}
                onMouseUp={() => setIsDragging(false)}
                onMouseLeave={() => {
                  setIsDragging(false);
                  setProbeInfo(null);
                }}
                className={`block aspect-square w-full ${
                  zoom > 1 ? 'cursor-grab active:cursor-grabbing' : 'cursor-crosshair'
                }`}
              />

              <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800 bg-[#0D131D] px-3 py-1.5 font-mono text-[11px] text-slate-300 tabular-nums">
                {probeInfo ? (
                  <>
                    <span>
                      x = {probeInfo.xA.toFixed(2)} Å · y = {probeInfo.yA.toFixed(2)} Å
                    </span>
                    <span className="text-sky-300">
                      {probeInfo.nearest
                        ? `${probeInfo.nearest.role.replace('_', ' ')} (z_eff=${probeInfo.nearest.effectiveCoord.toFixed(2)})`
                        : 'Hover atom to inspect'}
                    </span>
                  </>
                ) : (
                  <>
                    <span>
                      {viewMode === 'original'
                        ? 'Original Raw Grayscale · 512 × 512 px'
                        : `Z-Contrast (Si ${siIntensityBoost.toFixed(1)}× > C) · 100 kV`}
                    </span>
                    <span className="text-slate-400">
                      Fr {safeFrame + 1}: C={currentGraph.counts.totalC} · Si=
                      {currentGraph.counts.totalSi}
                    </span>
                  </>
                )}
              </div>
            </div>

            <div className="flex flex-col gap-6">
              {/* Explicit C & Si Atom Counts + Calibration KPIs */}
              <div className="grid grid-cols-2 gap-2.5">
                <div className="border-l pl-3 py-0.5 border-slate-300">
                  <div className="text-[10.5px] font-medium uppercase tracking-[0.06em] text-slate-600">
                    Carbon (C) Atom Count
                  </div>
                  <div className="mt-1 flex items-baseline font-mono tabular-nums">
                    <span className="text-xl font-normal text-slate-900">
                      {currentGraph.counts.totalC.toLocaleString()}
                    </span>
                    <span className="ml-1.5 text-[11px] text-slate-500">
                      (Fr {safeFrame + 1})
                    </span>
                  </div>
                  <div className="mt-0.5 font-mono text-[10.5px] text-slate-500 tabular-nums">
                    50-frame total: {analysis.summaryCounts.totalC.toLocaleString()} (μ=
                    {analysis.summaryCounts.meanCPerFrame.toFixed(0)}/fr)
                  </div>
                </div>

                <div className="border-l pl-3 py-0.5 border-slate-300">
                  <div className="text-[10.5px] font-medium uppercase tracking-[0.06em] text-slate-600">
                    Silicon (Si) Atom Count
                  </div>
                  <div className="mt-1 flex items-baseline font-mono tabular-nums">
                    <span className="text-xl font-normal text-slate-900">
                      {currentGraph.counts.totalSi}
                    </span>
                    <span className="ml-1.5 text-[11px] text-slate-500">
                      (Fr {safeFrame + 1})
                    </span>
                  </div>
                  <div className="mt-0.5 font-mono text-[10.5px] text-slate-500 tabular-nums">
                    50-frame total: {analysis.summaryCounts.totalSi} (μ=
                    {analysis.summaryCounts.meanSiPerFrame.toFixed(1)}/fr)
                  </div>
                </div>

                <div className="border-l pl-3 py-0.5 border-slate-300">
                  <div className="text-[10.5px] font-medium uppercase tracking-[0.06em] text-slate-600">
                    Si@C3 &amp; Si@C4 (50 Fr)
                  </div>
                  <div className="mt-1 flex items-baseline font-mono tabular-nums">
                    <span className="text-lg font-normal text-slate-900">
                      {analysis.summaryCounts.si3Count}
                    </span>
                    <span className="mx-1 text-slate-400">/</span>
                    <span className="text-lg font-normal text-slate-900">
                      {analysis.summaryCounts.si4Count}
                    </span>
                    <span className="ml-1.5 text-[11px] text-slate-500">sites</span>
                  </div>
                  <div className="mt-0.5 font-mono text-[10.5px] text-slate-500 tabular-nums">
                    Si–Si pairs: {analysis.summaryCounts.siSiPairCount} (r₀=
                    {analysis.sisiPmf.morse.r0.toFixed(2)} Å)
                  </div>
                </div>

                <div className="border-l pl-3 py-0.5 border-slate-300">
                  <div className="text-[10.5px] font-medium uppercase tracking-[0.06em] text-slate-600">
                    Empirical Pixel Scale
                  </div>
                  <div className="mt-1 flex items-baseline font-mono tabular-nums">
                    <span className="text-lg font-normal text-slate-900">
                      {scale.toFixed(4)}
                    </span>
                    <span className="ml-1 text-[11px] text-slate-500">Å/px</span>
                  </div>
                  <div className="mt-0.5 font-mono text-[10.5px] text-slate-500 tabular-nums">
                    Peak: {analysis.calibration.peakCcPx.toFixed(2)} px · r₂/r₁ ={' '}
                    {analysis.calibration.secondToFirstRatio.toFixed(3)}
                  </div>
                </div>
              </div>

              {/* Dual 50-Frame Shell Valley & Smooth f_c(r) Spectrum */}
              <div className="grid grid-cols-1 gap-6 2xl:grid-cols-2">
                <ShellCutoffSvg
                  title="C–C 50-Frame Shell Valley"
                  shell={analysis.calibration.ccShell}
                  activeRCut={analysis.effectiveRCutCcA}
                  switchD={config.cutoffSwitchDA}
                  accentColor="#1E3A5F"
                />
                <ShellCutoffSvg
                  title="Si–C 50-Frame Shell Valley"
                  shell={analysis.calibration.sicShell}
                  activeRCut={analysis.effectiveRCutSicA}
                  switchD={config.cutoffSwitchDA}
                  accentColor="#B4690E"
                />
              </div>

              {/* Calibration Histogram */}
              <figure className="sci-figure m-0">
                <div>
                  <svg
                    viewBox={`0 0 ${calHistSvg.W} ${calHistSvg.H}`}
                    className="h-auto w-full"
                    role="img"
                    aria-label="C-C pixel distance calibration histogram"
                  >
                    <rect
                      x={calHistSvg.padL}
                      y={calHistSvg.padT}
                      width={calHistSvg.pW}
                      height={calHistSvg.pH}
                      fill="none"
                      stroke="#E5E5E5"
                    />
                    {calHistSvg.bins.map((b, i) => {
                      const x = calHistSvg.toX(b.distPx) - 3;
                      const y = calHistSvg.toY(b.count);
                      const h = Math.max(0, calHistSvg.padT + calHistSvg.pH - y);
                      return (
                        <rect
                          key={i}
                          x={x}
                          y={y}
                          width={5.5}
                          height={h}
                          fill="#1E3A5F"
                          opacity="0.72"
                        />
                      );
                    })}
                    <line
                      x1={calHistSvg.toX(analysis.calibration.peakCcPx)}
                      y1={calHistSvg.padT}
                      x2={calHistSvg.toX(analysis.calibration.peakCcPx)}
                      y2={calHistSvg.padT + calHistSvg.pH}
                      stroke="#B4690E"
                      strokeWidth="1.4"
                      strokeDasharray="3 2"
                    />
                    <text
                      x={calHistSvg.toX(analysis.calibration.peakCcPx)}
                      y={calHistSvg.padT - 5}
                      textAnchor="middle"
                      className="fill-amber-700 font-mono text-[9.5px] font-semibold"
                    >
                      1st NN (1.42 Å)
                    </text>

                    <line
                      x1={calHistSvg.toX(analysis.calibration.secondPeakCcPx)}
                      y1={calHistSvg.padT}
                      x2={calHistSvg.toX(analysis.calibration.secondPeakCcPx)}
                      y2={calHistSvg.padT + calHistSvg.pH}
                      stroke="#0F766E"
                      strokeWidth="1.4"
                      strokeDasharray="3 2"
                    />
                    <text
                      x={calHistSvg.toX(analysis.calibration.secondPeakCcPx)}
                      y={calHistSvg.padT - 5}
                      textAnchor="middle"
                      className="fill-teal-700 font-mono text-[9.5px] font-semibold"
                    >
                      2nd NN (2.46 Å)
                    </text>

                    {[6, 9, 12, 15, 18].map((px) => (
                      <text
                        key={px}
                        x={calHistSvg.toX(px)}
                        y={calHistSvg.padT + calHistSvg.pH + 12}
                        textAnchor="middle"
                        className="fill-slate-500 font-mono text-[9.5px]"
                      >
                        {px} px
                      </text>
                    ))}
                  </svg>
                </div>
                <figcaption className="fig-caption text-[13px]">
                  <span className="fig-num" />
                  <span className="fig-title">C–C pixel calibration spectrum, all 50 frames.</span>{' '}
                  First and second neighbour peaks at{' '}
                  <span className="font-mono text-[12px]">r₁ = {analysis.calibration.peakCcPx.toFixed(2)} px</span> and{' '}
                  <span className="font-mono text-[12px]">r₂ = {analysis.calibration.secondPeakCcPx.toFixed(2)} px</span>; deviation of
                  r₂/r₁ from √3 is{' '}
                  <span className="font-mono text-[12px]">
                    {Math.abs(analysis.calibration.secondToFirstRatio - Math.sqrt(3)).toFixed(3)}
                  </span>.
                </figcaption>
              </figure>
            </div>
          </div>
        </section>

        {/* Full 50-Frame Si Coordination Stability Strip */}
        <figure className="sci-figure m-0 border-t border-slate-300 pt-4">
          <div className="flex items-center justify-end gap-4 text-[10.5px] text-slate-600">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-0.5 w-3 bg-rose-600" /> Total Si
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-0.5 w-3 bg-amber-600" /> Si@C3
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-0.5 w-3 bg-teal-600" /> Si@C4
              </span>
          </div>
          <div className="pt-1">
            <svg
              viewBox={`0 0 ${frameEvolutionSvg.W} ${frameEvolutionSvg.H}`}
              className="h-auto w-full"
              role="img"
              aria-label="50-frame Si coordination population"
            >
              <rect
                x={frameEvolutionSvg.padL}
                y={frameEvolutionSvg.padT}
                width={frameEvolutionSvg.pW}
                height={frameEvolutionSvg.pH}
                fill="none"
                stroke="#E5E5E5"
              />
              <line
                x1={frameEvolutionSvg.toX(safeFrame)}
                y1={frameEvolutionSvg.padT}
                x2={frameEvolutionSvg.toX(safeFrame)}
                y2={frameEvolutionSvg.padT + frameEvolutionSvg.pH}
                stroke="#1E3A5F"
                strokeWidth="1.2"
                strokeDasharray="2 2"
              />
              <path
                d={frameEvolutionSvg.pathSiTotal}
                fill="none"
                stroke="#A04020"
                strokeWidth="1.4"
                strokeDasharray="3 2"
              />
              <path d={frameEvolutionSvg.pathSi3} fill="none" stroke="#B4690E" strokeWidth="1.7" />
              <path d={frameEvolutionSvg.pathSi4} fill="none" stroke="#0F766E" strokeWidth="1.7" />
              {[0, 12, 24, 36, 49].map((fr) => (
                <text
                  key={fr}
                  x={frameEvolutionSvg.toX(fr)}
                  y={frameEvolutionSvg.padT + frameEvolutionSvg.pH + 13}
                  textAnchor="middle"
                  className="fill-slate-500 font-mono text-[9.5px]"
                >
                  Fr {fr + 1}
                </text>
              ))}
              <text
                x={frameEvolutionSvg.padL - 5}
                y={frameEvolutionSvg.padT + 8}
                textAnchor="end"
                className="fill-slate-400 font-mono text-[9px]"
              >
                {frameEvolutionSvg.maxSi}
              </text>
              <text
                x={frameEvolutionSvg.padL - 5}
                y={frameEvolutionSvg.padT + frameEvolutionSvg.pH}
                textAnchor="end"
                className="fill-slate-400 font-mono text-[9px]"
              >
                0
              </text>
            </svg>
          </div>
          <figcaption className="fig-caption">
            <span className="fig-num" />
            <span className="fig-title">Silicon population across the 50-frame sequence.</span> Total Si
            count together with three-fold (Si@C3) and four-fold (Si@C4) coordinated sites; the vertical
            rule marks the frame shown in the viewport.
          </figcaption>
        </figure>
      </div>
    </div>
  );
}
