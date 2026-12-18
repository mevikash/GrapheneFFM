import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Box, Check, Copy, Download, Lock, Terminal, Trash2 } from 'lucide-react';
import atomicMcpServerPy from '../../python/atomic_mcp_server.py?raw';
import agenticMaceLoopPy from '../../python/agentic_mace_loop.py?raw';
import {
  buildBoundingBoxesCsv,
  buildSiObjectsCsv,
  buildTracesJson,
} from '../physics/exportCode';
import {
  computeAllFramesOutlierTimeSeries,
  createBoundingBoxFromAngstrom,
  extractDefectSupercell,
  inspectFrameSiOutliers,
  relaxPatchZOnlyMlip,
  runDefectZoomMd,
  type DefectBondVerdict,
  type MultiFrameOddityCatalog,
} from '../physics/maceDefectEngine';
import type {
  AgentRunRecord,
  AgentSiteReview,
  AnalysisConfig,
  DefectBoundingBox,
  FullAnalysisResult,
  RawAtom,
  SiEnvironmentClass,
} from '../physics/types';
import { AgenticMacePanel } from './AgenticMacePanel';
import { ErrorBoundary } from './ErrorBoundary';
import { MathFormula } from './MathFormula';
import { ScientificLineChart } from './ScientificChart';

interface DefectMaceViewProps {
  analysis: FullAnalysisResult;
  rawFrames: RawAtom[][];
  stemPixels: Uint8Array | null;
  imageSize: number;
  siCatalog: MultiFrameOddityCatalog;
  config: AnalysisConfig;
  onUpdateConfig: (partial: Partial<AnalysisConfig>) => void;
  boundingBoxes: DefectBoundingBox[];
  onAddBoundingBox: (box: DefectBoundingBox) => void;
  onRemoveBoundingBox: (boxId: string) => void;
  reviewedSites: Record<string, AgentSiteReview>;
  onRecordSiteReview: (review: AgentSiteReview) => void;
  agentRuns: AgentRunRecord[];
  onUpsertRun: (run: AgentRunRecord) => void;
  selectedSiKeys: string[];
  onChangeSelectedSiKeys: (keys: string[]) => void;
  optionalMaceOverlay: boolean;
  onToggleOptionalOverlay: (enabled: boolean) => void;
  onResetWorkflow: () => void;
  onDownloadTextFile: (filename: string, content: string, mime: string) => void;
  frameIdx: number;
  onChangeFrameIdx: (frameIdx: number) => void;
}

const ENV_CLASS_LABELS: { id: 'all' | 'oddities' | SiEnvironmentClass; label: string }[] = [
  { id: 'all', label: 'All Si' },
  { id: 'oddities', label: 'Oddities' },
  { id: 'pore_edge_asym', label: 'Pore-Edge' },
  { id: 'si_si_cluster', label: 'Si–Si' },
  { id: 'under_coord_adatom', label: 'Under-Coord' },
  { id: 'over_coord_amorphous', label: 'Over-Coord' },
  { id: 'pyramidal_sic3', label: 'Si@C3' },
  { id: 'planar_sic4', label: 'Si@C4' },
];

function verdictStyle(verdict: DefectBondVerdict): {
  label: string;
  stroke: string;
  badge: string;
} {
  if (verdict === 'bonded_covalent_3d') {
    return {
      label: 'Covalent 3D',
      stroke: '#10B981',
      badge: 'bg-emerald-50 text-emerald-800 border-emerald-200',
    };
  }
  if (verdict === 'strained_pore_bridge') {
    return {
      label: 'Strained Bridge',
      stroke: '#F59E0B',
      badge: 'bg-amber-50 text-amber-800 border-amber-200',
    };
  }
  return {
    label: 'Broken Pore Gap',
    stroke: '#F43F5E',
    badge: 'bg-rose-50 text-rose-800 border-rose-200',
  };
}

function zHeightColor(zA: number, isSi: boolean): string {
  if (isSi) return '#F59E0B';
  const t = Math.max(-1, Math.min(1, zA / 0.45));
  if (t >= 0) {
    const r = Math.round(148 + t * 95);
    const g = Math.round(163 - t * 40);
    const b = Math.round(184 - t * 130);
    return `rgb(${r},${g},${b})`;
  }
  const u = -t;
  const r = Math.round(148 - u * 110);
  const g = Math.round(163 + u * 20);
  const b = Math.round(184 + u * 65);
  return `rgb(${r},${g},${b})`;
}

export function DefectMaceView({
  analysis,
  rawFrames,
  stemPixels,
  imageSize,
  siCatalog,
  config,
  onUpdateConfig,
  boundingBoxes,
  onAddBoundingBox,
  onRemoveBoundingBox,
  reviewedSites,
  onRecordSiteReview,
  agentRuns,
  onUpsertRun,
  selectedSiKeys,
  onChangeSelectedSiKeys,
  optionalMaceOverlay,
  onToggleOptionalOverlay,
  onResetWorkflow,
  onDownloadTextFile,
  frameIdx,
  onChangeFrameIdx: setFrameIdx,
}: DefectMaceViewProps) {
  const [envFilter, setEnvFilter] = useState<'all' | 'oddities' | SiEnvironmentClass>('all');
  const [radiusA, setRadiusA] = useState(8.5);
  const [zSeedA, setZSeedA] = useState(0.55);
  const [mdTempK, setMdTempK] = useState(1200);
  const [preservePores, setPreservePores] = useState(true);

  // Interactive ROI bounding box mode on Wide-View frame
  const [drawBoxMode, setDrawBoxMode] = useState(true);
  const [dragBoxPx, setDragBoxPx] = useState<{
    x0: number;
    y0: number;
    x1: number;
    y1: number;
  } | null>(null);

  const [pyTab, setPyTab] = useState<'mcp' | 'agent'>('mcp');
  const [copiedPy, setCopiedPy] = useState(false);

  const wideCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const zoomCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const crossSectionRef = useRef<HTMLCanvasElement | null>(null);

  const angstromPerPx = analysis.calibration.angstromPerPx;
  const activeRawFrame = rawFrames[frameIdx] ?? rawFrames[0] ?? [];

  const frameOutliers = useMemo(
    () => inspectFrameSiOutliers(activeRawFrame, angstromPerPx, frameIdx),
    [activeRawFrame, angstromPerPx, frameIdx]
  );

  const filteredFrameSites = useMemo(() => {
    if (envFilter === 'all') return frameOutliers;
    if (envFilter === 'oddities') return frameOutliers.filter((s) => s.isOddity);
    return frameOutliers.filter((s) => s.envClass === envFilter);
  }, [frameOutliers, envFilter]);

  const [selectedSiIdx, setSelectedSiIdx] = useState<number>(
    frameOutliers[0]?.anchorSiIdx ?? 0
  );

  // Keep selectedSiIdx valid when switching frames
  useEffect(() => {
    if (frameOutliers.length > 0 && !frameOutliers.some((o) => o.anchorSiIdx === selectedSiIdx)) {
      setSelectedSiIdx(frameOutliers[0].anchorSiIdx);
    }
  }, [frameOutliers, selectedSiIdx]);

  const activeOutlier = useMemo(
    () => frameOutliers.find((o) => o.anchorSiIdx === selectedSiIdx) ?? frameOutliers[0],
    [frameOutliers, selectedSiIdx]
  );

  // Instant local surrogate z-relaxation + zoomed defect NVT MD (manual preview, not MACE)
  const { patch, relaxation, mdResult } = useMemo(() => {
    const anchorIdx = activeOutlier?.anchorSiIdx ?? 0;
    const p = extractDefectSupercell(
      activeRawFrame,
      angstromPerPx,
      frameIdx,
      anchorIdx,
      radiusA,
      preservePores,
      zSeedA
    );
    const rel = relaxPatchZOnlyMlip(p, 0.015, 75);
    const md = runDefectZoomMd(rel, mdTempK, 150, 0.55);
    return { patch: p, relaxation: rel, mdResult: md };
  }, [activeRawFrame, angstromPerPx, frameIdx, activeOutlier, radiusA, preservePores, zSeedA, mdTempK]);

  const allFramesOutliers = useMemo(
    () => computeAllFramesOutlierTimeSeries(rawFrames, angstromPerPx),
    [rawFrames, angstromPerPx]
  );

  const selectedKeySet = useMemo(() => new Set(selectedSiKeys), [selectedSiKeys]);
  const frameBoxes = useMemo(
    () => boundingBoxes.filter((b) => b.frameIdx === frameIdx),
    [boundingBoxes, frameIdx]
  );
  const reviewedCount = Object.keys(reviewedSites).length;

  // Render Wide-View HAADF-STEM Context Map (512x512) with bounding boxes, selected oddities & active crosshair
  useEffect(() => {
    const canvas = wideCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = 512;
    const H = 512;

    if (stemPixels && stemPixels.length >= (frameIdx + 1) * imageSize * imageSize) {
      const off = document.createElement('canvas');
      off.width = imageSize;
      off.height = imageSize;
      const octx = off.getContext('2d');
      if (octx) {
        const imgData = octx.createImageData(imageSize, imageSize);
        const start = frameIdx * imageSize * imageSize;
        for (let i = 0; i < imageSize * imageSize; i++) {
          const val = stemPixels[start + i];
          const idx = i * 4;
          imgData.data[idx] = val;
          imgData.data[idx + 1] = Math.min(255, Math.round(val * 1.03));
          imgData.data[idx + 2] = Math.min(255, Math.round(val * 1.08));
          imgData.data[idx + 3] = 255;
        }
        octx.putImageData(imgData, 0, 0);
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(off, 0, 0, W, H);
        ctx.fillStyle = 'rgba(7, 11, 20, 0.34)';
        ctx.fillRect(0, 0, W, H);
      }
    } else {
      ctx.fillStyle = '#070B14';
      ctx.fillRect(0, 0, W, H);
    }

    // Draw atoms (highlight Si strongly vs C)
    for (let i = 0; i < activeRawFrame.length; i++) {
      const atom = activeRawFrame[i];
      if (atom.species === 0) {
        ctx.fillStyle = 'rgba(148, 163, 184, 0.48)';
        ctx.beginPath();
        ctx.arc(atom.col, atom.row, 2.0, 0, Math.PI * 2);
        ctx.fill();
      } else {
        const key = `${frameIdx}:${i}`;
        const isSelected = selectedKeySet.has(key);
        const isReviewed = Boolean(reviewedSites[key]);
        const isActive = i === activeOutlier?.anchorSiIdx;

        if (isActive) {
          ctx.strokeStyle = '#FDE047';
          ctx.lineWidth = 2.0;
          ctx.beginPath();
          ctx.arc(atom.col, atom.row, 11, 0, Math.PI * 2);
          ctx.stroke();
        }
        if (isSelected) {
          ctx.strokeStyle = '#38BDF8';
          ctx.lineWidth = 2.0;
          ctx.beginPath();
          ctx.arc(atom.col, atom.row, 8.2, 0, Math.PI * 2);
          ctx.stroke();
        }
        if (isReviewed) {
          ctx.strokeStyle = '#10B981';
          ctx.lineWidth = 2.0;
          ctx.beginPath();
          ctx.arc(atom.col, atom.row, 13.5, 0, Math.PI * 2);
          ctx.stroke();
        }

        ctx.fillStyle = isActive ? '#FFFFFF' : '#F59E0B';
        ctx.beginPath();
        ctx.arc(atom.col, atom.row, isActive ? 5.2 : 4.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = '#B45309';
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
    }

    // Draw saved user & agent ROI bounding boxes
    for (const box of frameBoxes) {
      const x0 = box.xMinA / angstromPerPx;
      const y0 = box.yMinA / angstromPerPx;
      const w = (box.xMaxA - box.xMinA) / angstromPerPx;
      const h = (box.yMaxA - box.yMinA) / angstromPerPx;
      const isAgent = box.source === 'agent';

      ctx.save();
      ctx.strokeStyle = isAgent ? '#10B981' : '#38BDF8';
      ctx.fillStyle = isAgent ? 'rgba(16, 185, 129, 0.12)' : 'rgba(56, 189, 248, 0.12)';
      ctx.lineWidth = 2.0;
      if (isAgent) ctx.setLineDash([6, 4]);
      ctx.fillRect(x0, y0, w, h);
      ctx.strokeRect(x0, y0, w, h);
      ctx.setLineDash([]);

      const tag = `${isAgent ? 'MCP' : 'ROI'}: ${box.label.slice(0, 26)}`;
      ctx.font = '600 10px "IBM Plex Mono", monospace';
      const tw = ctx.measureText(tag).width;
      const labelY = y0 > 18 ? y0 - 4 : y0 + 13;
      ctx.fillStyle = 'rgba(9, 13, 20, 0.88)';
      ctx.fillRect(x0, labelY - 11, tw + 8, 14);
      ctx.fillStyle = isAgent ? '#6EE7B7' : '#7DD3FC';
      ctx.fillText(tag, x0 + 4, labelY);
      ctx.restore();
    }

    // Draw active drag rubber-band box
    if (dragBoxPx) {
      const x0 = Math.min(dragBoxPx.x0, dragBoxPx.x1);
      const y0 = Math.min(dragBoxPx.y0, dragBoxPx.y1);
      const w = Math.abs(dragBoxPx.x1 - dragBoxPx.x0);
      const h = Math.abs(dragBoxPx.y1 - dragBoxPx.y0);
      ctx.save();
      ctx.strokeStyle = '#38BDF8';
      ctx.fillStyle = 'rgba(56, 189, 248, 0.2)';
      ctx.lineWidth = 2.0;
      ctx.setLineDash([4, 3]);
      ctx.fillRect(x0, y0, w, h);
      ctx.strokeRect(x0, y0, w, h);
      ctx.restore();
    }

    // HUD frame header
    ctx.fillStyle = 'rgba(9, 13, 20, 0.84)';
    ctx.fillRect(8, 8, 252, 22);
    ctx.fillStyle = '#F8FAFC';
    ctx.font = '600 10.5px "IBM Plex Mono", monospace';
    ctx.fillText(
      `Wide-View Fr ${frameIdx + 1}/50 · ${frameBoxes.length} ROI boxes`,
      14,
      23
    );
  }, [
    stemPixels,
    imageSize,
    frameIdx,
    activeRawFrame,
    activeOutlier,
    frameBoxes,
    angstromPerPx,
    dragBoxPx,
    selectedKeySet,
    reviewedSites,
  ]);

  // Render zoomed-in 2D supercell + pore contours + 3D relaxed bonds
  useEffect(() => {
    const canvas = zoomCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = canvas.width;
    const H = canvas.height;
    const cx = W / 2;
    const cy = H / 2;
    const pxPerA = (Math.min(W, H) * 0.44) / Math.max(4, radiusA);

    ctx.fillStyle = '#090D14';
    ctx.fillRect(0, 0, W, H);

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
    ctx.lineWidth = 1;
    for (let g = -Math.ceil(radiusA); g <= Math.ceil(radiusA); g += 2) {
      const gx = cx + g * pxPerA;
      const gy = cy + g * pxPerA;
      ctx.beginPath();
      ctx.moveTo(gx, 0);
      ctx.lineTo(gx, H);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, gy);
      ctx.lineTo(W, gy);
      ctx.stroke();
    }

    if (preservePores && patch.poreVoids.length > 0) {
      for (const v of patch.poreVoids) {
        const vx = cx + v.xA * pxPerA;
        const vy = cy + v.yA * pxPerA;
        const vr = Math.max(18, (v.clearanceRadiusA - 0.8) * pxPerA);
        const grad = ctx.createRadialGradient(vx, vy, 2, vx, vy, vr);
        grad.addColorStop(0, 'rgba(6, 182, 212, 0.22)');
        grad.addColorStop(0.75, 'rgba(6, 182, 212, 0.11)');
        grad.addColorStop(1, 'rgba(6, 182, 212, 0)');
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(vx, vy, vr, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    ctx.save();
    ctx.setLineDash([5, 5]);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(cx, cy, radiusA * 0.62 * pxPerA, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(cx, cy, radiusA * pxPerA, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();

    const relAtoms = relaxation.patch.atoms;
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.32)';
    ctx.lineWidth = 1.4;
    for (let i = 0; i < relAtoms.length; i++) {
      const a1 = relAtoms[i];
      if (a1.species !== 0) continue;
      for (let j = i + 1; j < relAtoms.length; j++) {
        const a2 = relAtoms[j];
        if (a2.species !== 0) continue;
        const d = Math.hypot(a2.xA - a1.xA, a2.yA - a1.yA);
        if (d <= 1.88) {
          ctx.beginPath();
          ctx.moveTo(cx + a1.xA * pxPerA, cy + a1.yA * pxPerA);
          ctx.lineTo(cx + a2.xA * pxPerA, cy + a2.yA * pxPerA);
          ctx.stroke();
        }
      }
    }

    const anchor = relAtoms[relaxation.patch.anchorLocalIdx];
    const axPx = cx + anchor.xA * pxPerA;
    const ayPx = cy + anchor.yA * pxPerA;

    const placedLabels: { x: number; y: number; w: number; h: number }[] = [];
    for (let bIdx = 0; bIdx < relaxation.anchorBonds.length; bIdx++) {
      const b = relaxation.anchorBonds[bIdx];
      const nb = relAtoms[b.neighborLocalIdx];
      if (!nb) continue;
      const nx = cx + nb.xA * pxPerA;
      const ny = cy + nb.yA * pxPerA;
      const st = verdictStyle(b.verdict);

      ctx.save();
      if (b.verdict === 'broken_pore_gap') ctx.setLineDash([4, 4]);
      ctx.strokeStyle = st.stroke;
      ctx.lineWidth = b.verdict === 'broken_pore_gap' ? 1.8 : 2.8;
      ctx.beginPath();
      ctx.moveTo(axPx, ayPx);
      ctx.lineTo(nx, ny);
      ctx.stroke();
      ctx.restore();

      if (bIdx >= 6) continue;
      const dx = nx - axPx;
      const dy = ny - ayPx;
      const distPx = Math.max(1, Math.hypot(dx, dy));
      const ux = dx / distPx;
      const uy = dy / distPx;

      const tag = `${b.r3dA.toFixed(2)}Å`;
      ctx.font = '600 9.5px "IBM Plex Mono", monospace';
      const tw = ctx.measureText(tag).width;
      const bw = tw + 8;
      const bh = 15;

      let lx = nx + ux * 24;
      let ly = ny + uy * 20;
      for (let attempt = 0; attempt < 6; attempt++) {
        const rx = lx - bw / 2;
        const ry = ly - bh / 2;
        const collides = placedLabels.some(
          (p) => rx < p.x + p.w + 2 && rx + bw + 2 > p.x && ry < p.y + p.h + 2 && ry + bh + 2 > p.y
        );
        if (!collides) break;
        lx += ux * 12 - uy * (attempt % 2 === 0 ? 12 : -12);
        ly += uy * 12 + ux * (attempt % 2 === 0 ? 12 : -12);
      }
      lx = Math.max(bw / 2 + 6, Math.min(W - bw / 2 - 6, lx));
      ly = Math.max(38, Math.min(H - 18, ly));
      placedLabels.push({ x: lx - bw / 2, y: ly - bh / 2, w: bw, h: bh });

      ctx.fillStyle = 'rgba(9, 13, 20, 0.88)';
      ctx.fillRect(lx - bw / 2, ly - bh / 2, bw, bh);
      ctx.strokeStyle = 'rgba(51, 65, 85, 0.65)';
      ctx.lineWidth = 0.75;
      ctx.strokeRect(lx - bw / 2, ly - bh / 2, bw, bh);
      ctx.fillStyle = st.stroke;
      ctx.textAlign = 'center';
      ctx.fillText(tag, lx, ly + 3);
    }

    for (const a of relAtoms) {
      const sx = cx + a.xA * pxPerA;
      const sy = cy + a.yA * pxPerA;
      if (a.localIdx === relaxation.patch.anchorLocalIdx) {
        const g = ctx.createRadialGradient(sx, sy, 2, sx, sy, 16);
        g.addColorStop(0, '#FFFFFF');
        g.addColorStop(0.35, '#F59E0B');
        g.addColorStop(1, 'rgba(245, 158, 11, 0)');
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(sx, sy, 16, 0, Math.PI * 2);
        ctx.fill();

        ctx.beginPath();
        ctx.arc(sx, sy, 7.2, 0, Math.PI * 2);
        ctx.fillStyle = '#F59E0B';
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = '#FFFFFF';
        ctx.stroke();
      } else if (a.species === 1) {
        ctx.beginPath();
        ctx.arc(sx, sy, 6.2, 0, Math.PI * 2);
        ctx.fillStyle = '#FB923C';
        ctx.fill();
        ctx.lineWidth = 1.4;
        ctx.strokeStyle = '#FFFFFF';
        ctx.stroke();
      } else {
        const isBuffer = a.role === 'bulk_buffer';
        const isRim = a.role === 'pore_rim';
        ctx.beginPath();
        ctx.arc(sx, sy, isBuffer ? 3.5 : 4.6, 0, Math.PI * 2);
        ctx.fillStyle = zHeightColor(a.zA, false);
        ctx.fill();
        if (isRim) {
          ctx.lineWidth = 1.4;
          ctx.strokeStyle = '#22D3EE';
          ctx.stroke();
        } else if (isBuffer) {
          ctx.lineWidth = 1;
          ctx.strokeStyle = 'rgba(148, 163, 184, 0.7)';
          ctx.stroke();
        }
      }
    }

    ctx.textAlign = 'left';
    ctx.fillStyle = 'rgba(9, 13, 20, 0.82)';
    ctx.fillRect(10, 10, 275, 22);
    ctx.fillStyle = '#E2E8F0';
    ctx.font = '600 10.5px "IBM Plex Mono", monospace';
    ctx.fillText(`Zoom Fr ${frameIdx + 1} · Si#${anchor.globalIdx} · xy STEM-locked`, 16, 25);

    const scaleBarPx = 2.0 * pxPerA;
    ctx.fillStyle = 'rgba(9, 13, 20, 0.82)';
    ctx.fillRect(W - scaleBarPx - 24, H - 32, scaleBarPx + 14, 22);
    ctx.fillStyle = '#F8FAFC';
    ctx.fillRect(W - scaleBarPx - 17, H - 15, scaleBarPx, 2);
    ctx.textAlign = 'center';
    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.fillText('2.0 Å', W - scaleBarPx / 2 - 17, H - 19);
    ctx.textAlign = 'left';
  }, [patch, relaxation, radiusA, preservePores, frameIdx]);

  // Render x-z cross-section elevation strip
  useEffect(() => {
    const canvas = crossSectionRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = canvas.width;
    const H = canvas.height;
    ctx.fillStyle = '#090D14';
    ctx.fillRect(0, 0, W, H);

    const padX = 36;
    const cx = W / 2;
    const cy = H * 0.56;
    const pxPerAx = (W - 2 * padX) / (2 * Math.max(4, radiusA));
    const pxPerAz = H * 0.28;

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(padX, cy);
    ctx.lineTo(W - padX, cy);
    ctx.stroke();
    ctx.setLineDash([]);

    const relAtoms = relaxation.patch.atoms;
    const anchor = relAtoms[relaxation.patch.anchorLocalIdx];

    ctx.strokeStyle = 'rgba(56, 189, 248, 0.22)';
    ctx.lineWidth = 1;
    for (const a of relAtoms) {
      if (Math.abs(a.yA) > 4.2) continue;
      const px = cx + a.xA * pxPerAx;
      const pz = cy - a.zA * pxPerAz;
      ctx.beginPath();
      ctx.moveTo(px, cy + 28);
      ctx.lineTo(px, pz);
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(px, pz, a.localIdx === anchor.localIdx ? 6.2 : 3.2, 0, Math.PI * 2);
      ctx.fillStyle =
        a.localIdx === anchor.localIdx
          ? '#F59E0B'
          : a.species === 1
            ? '#FB923C'
            : a.role === 'pore_rim'
              ? '#22D3EE'
              : '#94A3B8';
      ctx.fill();
    }

    ctx.fillStyle = '#E2E8F0';
    ctx.font = '600 10px "IBM Plex Mono", monospace';
    ctx.fillText(
      `x–z Side Elevation (xy STEM-locked) · Si Δz = ${
        relaxation.anchorSiDzA >= 0 ? '+' : ''
      }${relaxation.anchorSiDzA.toFixed(3)} Å`,
      12,
      16
    );
  }, [relaxation, radiusA]);

  // Wide-view canvas pointer handlers for drawing User ROI Bounding Boxes or clicking Si atoms
  const canvasCoordsFromEvent = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = wideCanvasRef.current;
    if (!canvas) return { x: 0, y: 0 };
    const rect = canvas.getBoundingClientRect();
    const x = Math.max(0, Math.min(512, ((e.clientX - rect.left) / rect.width) * 512));
    const y = Math.max(0, Math.min(512, ((e.clientY - rect.top) / rect.height) * 512));
    return { x, y };
  };

  const handleWidePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const pt = canvasCoordsFromEvent(e);
    if (drawBoxMode) {
      e.currentTarget.setPointerCapture(e.pointerId);
      setDragBoxPx({ x0: pt.x, y0: pt.y, x1: pt.x, y1: pt.y });
      return;
    }

    // Select nearest Si site on click
    let bestIdx = activeOutlier?.anchorSiIdx ?? 0;
    let bestDist = Infinity;
    for (let i = 0; i < activeRawFrame.length; i++) {
      if (activeRawFrame[i].species !== 1) continue;
      const d = Math.hypot(activeRawFrame[i].col - pt.x, activeRawFrame[i].row - pt.y);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    }
    if (bestDist <= 28) {
      setSelectedSiIdx(bestIdx);
    }
  };

  const handleWidePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!drawBoxMode || !dragBoxPx) return;
    const pt = canvasCoordsFromEvent(e);
    setDragBoxPx((prev) => (prev ? { ...prev, x1: pt.x, y1: pt.y } : null));
  };

  const handleWidePointerUp = () => {
    if (!drawBoxMode || !dragBoxPx) return;
    const wPx = Math.abs(dragBoxPx.x1 - dragBoxPx.x0);
    const hPx = Math.abs(dragBoxPx.y1 - dragBoxPx.y0);
    if (wPx >= 10 && hPx >= 10) {
      const box = createBoundingBoxFromAngstrom(
        activeRawFrame,
        angstromPerPx,
        frameIdx,
        {
          xMinA: Math.min(dragBoxPx.x0, dragBoxPx.x1) * angstromPerPx,
          yMinA: Math.min(dragBoxPx.y0, dragBoxPx.y1) * angstromPerPx,
          xMaxA: Math.max(dragBoxPx.x0, dragBoxPx.x1) * angstromPerPx,
          yMaxA: Math.max(dragBoxPx.y0, dragBoxPx.y1) * angstromPerPx,
        },
        {
          source: 'user',
          label: `User ROI #${frameBoxes.length + 1}`,
          category: 'user_roi_box',
          rationale: `Drawn on wide-view Frame ${frameIdx + 1}`,
        }
      );
      onAddBoundingBox(box);
      onToggleOptionalOverlay(true);
      if (box.anchorSiIdx !== undefined) {
        setSelectedSiIdx(box.anchorSiIdx);
      }
      if (box.siIndices.length > 0) {
        const nextSet = new Set(selectedSiKeys);
        for (const sIdx of box.siIndices) nextSet.add(`${frameIdx}:${sIdx}`);
        onChangeSelectedSiKeys(Array.from(nextSet));
      }
    }
    setDragBoxPx(null);
  };

  const toggleSiKey = (key: string) => {
    const next = new Set(selectedSiKeys);
    if (next.has(key)) next.delete(key);
    else next.add(key);
    onChangeSelectedSiKeys(Array.from(next));
  };

  const handleSelectFrameOddities = () => {
    const next = new Set(selectedSiKeys);
    for (const s of frameOutliers) {
      if (s.isOddity) next.add(s.key);
    }
    onChangeSelectedSiKeys(Array.from(next));
  };

  const handleSelectAll50FrameOddities = () => {
    onChangeSelectedSiKeys(siCatalog.odditySites.map((s) => s.key));
  };

  const activePySource = pyTab === 'mcp' ? atomicMcpServerPy : agenticMaceLoopPy;
  const activePyName = pyTab === 'mcp' ? 'atomic_mcp_server.py' : 'agentic_mace_loop.py';

  const handleCopyPython = async () => {
    try {
      await navigator.clipboard.writeText(activePySource);
      setCopiedPy(true);
      window.setTimeout(() => setCopiedPy(false), 1800);
    } catch {
      // Ignored cleanly
    }
  };

  const mdBondColors = ['#2C4C3B', '#1E3A5F', '#B4690E', '#A04020'];
  const mdBondLines = mdResult.trackedBonds.map((b, idx) => ({
    id: `md-b-${b.neighborLocalIdx}`,
    label: `#${b.neighborLocalIdx} (${b.species}, ${verdictStyle(b.verdict).label})`,
    color: mdBondColors[idx % mdBondColors.length],
    strokeWidth: 1.9,
    dashed: b.verdict === 'broken_pore_gap',
    points: mdResult.trace.map((t) => ({ x: t.timeFs, y: t.bondLengthsA[idx] ?? b.meanRA })),
  }));

  return (
    <div className="flex flex-col gap-10">
      {/* Optional MACE-MCP Layer Control Banner */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-y border-slate-300 py-2.5 text-xs">
        <div className="flex flex-wrap items-center gap-3">
          <span className="font-semibold text-slate-900">
            Optional BYO-LLM Defect Agent · Morse surrogate fitted to MACE-MP-0
          </span>
          <span
            className={`border px-2 py-0.5 font-mono text-[11px] font-medium ${
              reviewedCount > 0 || optionalMaceOverlay
                ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                : 'border-slate-200 bg-slate-50 text-slate-600'
            }`}
          >
            {reviewedCount > 0
              ? `${reviewedCount} / ${siCatalog.totalSiSites} Si sites reviewed`
              : 'Standby (0 reviews)'}
          </span>
          <span className="font-mono text-[11px] text-slate-500 tabular-nums">
            50-Frame Catalog: {siCatalog.totalSiSites} Si sites · {siCatalog.totalOddities} oddities
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <label className="flex cursor-pointer items-center gap-1.5 border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] font-medium text-slate-700">
            <input
              type="checkbox"
              checked={optionalMaceOverlay}
              onChange={(e) => onToggleOptionalOverlay(e.target.checked)}
            />
            <span>Show surrogate overlay</span>
          </label>
          {(agentRuns.length > 0 || boundingBoxes.length > 0 || reviewedCount > 0) && (
            <button
              type="button"
              onClick={onResetWorkflow}
              className="inline-flex items-center gap-1 border border-slate-300 bg-transparent px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:border-slate-900"
            >
              <Trash2 className="h-3 w-3" />
              <span>Clear Traces &amp; Boxes</span>
            </button>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 items-start gap-x-10 gap-y-8 lg:grid-cols-[330px_minmax(0,1fr)]">
        {/* Left Sidebar: All-Si Molecular Environments (No 3-Object Cap) + Supercell Controls + Math */}
        <aside className="flex flex-col gap-7 lg:border-r lg:border-slate-200 lg:pr-8">
          <section className="border-t pt-4 border-slate-900">
            <div className="flex items-center justify-between">
              <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
                All Si Environments ({filteredFrameSites.length}/{frameOutliers.length})
              </h2>
              <span className="font-mono text-xs font-semibold text-blue-700 tabular-nums">
                Fr {frameIdx + 1} / {rawFrames.length}
              </span>
            </div>

            <input
              type="range"
              aria-label="Inspect HAADF-STEM frame index"
              min={0}
              max={Math.max(0, rawFrames.length - 1)}
              value={frameIdx}
              onChange={(e) => setFrameIdx(Number(e.target.value))}
              className="mt-2 w-full"
            />

            {/* Environment Taxonomy Filter Pills */}
            <div className="mt-2 flex flex-wrap gap-1">
              {ENV_CLASS_LABELS.map((cls) => {
                const count =
                  cls.id === 'all'
                    ? frameOutliers.length
                    : cls.id === 'oddities'
                      ? frameOutliers.filter((s) => s.isOddity).length
                      : frameOutliers.filter((s) => s.envClass === cls.id).length;
                return (
                  <button
                    key={cls.id}
                    type="button"
                    onClick={() => setEnvFilter(cls.id)}
                    className={`border px-1.5 py-0.5 text-[10px] font-medium transition-colors ${
                      envFilter === cls.id
                        ? 'border-blue-600 bg-blue-600 text-white'
                        : 'border-slate-200 bg-slate-50 text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {cls.label} ({count})
                  </button>
                );
              })}
            </div>

            {/* Multi-select batch actions across Frame or All 50 Frames */}
            <div className="mt-2 flex flex-wrap gap-1.5 border-y border-slate-100 py-2">
              <button
                type="button"
                onClick={handleSelectFrameOddities}
                className="border border-slate-300 bg-transparent px-2 py-1 text-[10.5px] font-medium text-slate-700 hover:border-slate-900"
              >
                + Fr Oddities
              </button>
              <button
                type="button"
                onClick={handleSelectAll50FrameOddities}
                className="border border-blue-200 bg-blue-50 px-2 py-1 text-[10.5px] font-medium text-blue-800 hover:bg-blue-100"
              >
                + All 50-Fr Oddities ({siCatalog.totalOddities})
              </button>
              {selectedSiKeys.length > 0 && (
                <button
                  type="button"
                  onClick={() => onChangeSelectedSiKeys([])}
                  className="border border-slate-200 bg-white px-2 py-1 text-[10.5px] font-medium text-slate-500 hover:text-slate-800"
                >
                  Clear ({selectedSiKeys.length})
                </button>
              )}
            </div>

            {/* Full list of ALL unique Si molecular environments in the frame (zero 3-object cap) */}
            <div
              data-testid="si-environments-list"
              className="mt-2 max-h-[260px] space-y-1.5 overflow-y-auto pr-0.5"
            >
              {filteredFrameSites.map((o) => {
                const isSel = o.anchorSiIdx === activeOutlier?.anchorSiIdx;
                const isBatchChecked = selectedKeySet.has(o.key);
                const review = reviewedSites[o.key];
                return (
                  <div
                    key={o.key}
                    className={`flex items-start gap-2 border-l-2 py-1.5 pl-2.5 pr-2 text-[11px] transition-colors ${
                      isSel
                        ? 'border-blue-600 bg-blue-50/60 text-slate-900'
                        : 'border-transparent bg-transparent text-slate-700 hover:border-slate-300 hover:bg-slate-50'
                    }`}
                  >
                    <input
                      type="checkbox"
                      aria-label={`Select Si #${o.anchorSiIdx} in Frame ${frameIdx + 1} for batch`}
                      checked={isBatchChecked}
                      onChange={() => toggleSiKey(o.key)}
                      className="mt-1 shrink-0"
                    />
                    <button
                      type="button"
                      onClick={() => setSelectedSiIdx(o.anchorSiIdx)}
                      className="min-w-0 flex-1 text-left"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-1 font-mono tabular-nums">
                        <span className="font-semibold text-amber-800">
                          Si #{o.anchorSiIdx} · {o.envLabel}
                        </span>
                        <span
                          className={`font-semibold ${
                            o.asymmetryRatio >= 1.18 ? 'text-rose-700' : 'text-slate-600'
                          }`}
                        >
                          {o.asymmetryRatio.toFixed(2)}×
                        </span>
                      </div>
                      <div className="mt-0.5 flex flex-wrap items-center justify-between gap-1 text-[10px] text-slate-600">
                        <span>{o.outlierReason}</span>
                        {review && (
                          <span className="border border-emerald-200 bg-emerald-50 px-1 font-mono text-[9.5px] font-semibold text-emerald-700">
                            LLM Verified
                          </span>
                        )}
                      </div>
                      <div className="mt-0.5 font-mono text-[10px] text-slate-500 tabular-nums">
                        d = [{o.neighborDistancesA.map((d) => d.toFixed(2)).join(', ')}] Å
                      </div>
                    </button>
                  </div>
                );
              })}
            </div>
          </section>

          {/* Atomic-MCP Supercell Extraction & xy-Lock Controls */}
          <section className="border-t pt-4 border-slate-900">
            <div className="flex items-center justify-between gap-2">
              <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
                Manual Override (Surrogate Preview)
              </h2>
              <span className="inline-flex items-center gap-1 border border-slate-200 bg-slate-50 px-1.5 py-0.5 font-mono text-[10px] text-slate-700">
                <Lock className="h-2.5 w-2.5 text-blue-600" />
                xy Fixed · z Free
              </span>
            </div>
            <p className="mt-1 text-[10.5px] text-slate-500">
              Manual in-browser preview using the analytical surrogate (not MACE). In the agentic workflow below, the LLM
              chooses buffer width, z seed, MD temperature and every other simulation input itself.
            </p>

            <div className="mt-3 space-y-3">
              <div>
                <div className="flex justify-between text-xs">
                  <label htmlFor="mace-radius-slider" className="text-slate-600">
                    Bulk Context Radius (R_patch)
                  </label>
                  <span className="font-mono font-medium text-slate-900 tabular-nums">
                    {radiusA.toFixed(1)} Å ({patch.atoms.length} atoms)
                  </span>
                </div>
                <input
                  id="mace-radius-slider"
                  type="range"
                  min={6.0}
                  max={11.0}
                  step={0.5}
                  value={radiusA}
                  onChange={(e) => setRadiusA(Number(e.target.value))}
                  className="mt-1 w-full"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs">
                  <label htmlFor="mace-zseed-slider" className="text-slate-600">
                    Initial Si z₀ Symmetry Seed
                  </label>
                  <span className="font-mono font-medium text-slate-900 tabular-nums">
                    {zSeedA.toFixed(2)} Å
                  </span>
                </div>
                <input
                  id="mace-zseed-slider"
                  type="range"
                  min={0.0}
                  max={0.85}
                  step={0.05}
                  value={zSeedA}
                  onChange={(e) => setZSeedA(Number(e.target.value))}
                  className="mt-1 w-full"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs">
                  <label htmlFor="mace-md-temp" className="text-slate-600">
                    Defect Zoom MD Temp
                  </label>
                  <span className="font-mono font-medium text-slate-900 tabular-nums">
                    {mdTempK} K
                  </span>
                </div>
                <input
                  id="mace-md-temp"
                  type="range"
                  min={600}
                  max={2200}
                  step={100}
                  value={mdTempK}
                  onChange={(e) => setMdTempK(Number(e.target.value))}
                  className="mt-1 w-full"
                />
              </div>

              <label className="flex cursor-pointer items-center justify-between border-t border-slate-100 pt-2.5 text-xs text-slate-700">
                <span>Preserve Nanopores / Vacuum Voids</span>
                <input
                  type="checkbox"
                  checked={preservePores}
                  onChange={(e) => setPreservePores(e.target.checked)}
                />
              </label>
            </div>
          </section>

          {/* Formal KaTeX Physics */}
          <section className="border-l pl-4 py-1 border-slate-300">
            <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
              Surrogate &amp; z-Relaxation Math
            </h2>
            <div className="mt-2 space-y-2 text-[11px] text-slate-700 [&_.katex]:!text-[0.75rem]">
              <div>
                <div className="font-semibold text-slate-800">1. Morse pairs (MACE-MP-0 fit) + angular three-body term</div>
                <MathFormula
                  displayMode
                  latex={String.raw`E = \sum_{i<j} f_c(r_{ij})\,D_e\bigl(1-e^{-a(r_{ij}-r_0)}\bigr)^2 + \sum_{j<k} E^{(3)}_{ijk}(r_{ij}, r_{ik}, \cos\theta_{jik})`}
                />
              </div>
              <div className="border-t border-slate-200 pt-2">
                <div className="font-semibold text-slate-800">2. xy-Locked z-Relaxation</div>
                <MathFormula
                  displayMode
                  latex={String.raw`\nabla_{x,y}\mathbf{r}_i \equiv \mathbf{0}, \quad F_{z,i} = -\frac{\partial E}{\partial z_i}, \quad r_{\mathrm{3D}} = \sqrt{r_{\parallel}^2 + \Delta z^2}`}
                />
              </div>
            </div>
          </section>
        </aside>

        {/* Main Column */}
        <div className="flex min-w-0 flex-col gap-4">
          {/* Wide-View HAADF-STEM Context Map (with Interactive User/Agent Bounding Boxes) + Zoomed MACE Panel */}
          <section className="border-t border-slate-900">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 py-2.5">
              <div>
                <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
                  Manual Preview: ROI Boxes &amp; Surrogate xy-Locked Supercell
                </h2>
                <p className="mt-0.5 text-[11px] text-slate-500">
                  {relaxation.classificationSummary}
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] tabular-nums">
                <button
                  type="button"
                  onClick={() => setDrawBoxMode((v) => !v)}
                  className={`inline-flex items-center gap-1 border px-2.5 py-1 font-sans text-[11px] font-medium ${
                    drawBoxMode
                      ? 'border-blue-600 bg-blue-600 text-white'
                      : 'border-slate-300 bg-transparent text-slate-700 hover:border-slate-900'
                  }`}
                >
                  <Box className="h-3.5 w-3.5" />
                  <span>{drawBoxMode ? 'Draw ROI Box: ON' : 'Select Atom Mode'}</span>
                </button>
                <span className="border border-amber-200 bg-amber-50 px-2 py-0.5 font-semibold text-amber-800">
                  Δz(Si) = {relaxation.anchorSiDzA >= 0 ? '+' : ''}
                  {relaxation.anchorSiDzA.toFixed(3)} Å
                </span>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 py-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
              {/* Wide-View Frame + Bounding Box Draw Surface */}
              <div className="flex flex-col gap-2">
                <div className="border border-slate-800 bg-[#070B14]">
                  <canvas
                    ref={wideCanvasRef}
                    width={512}
                    height={512}
                    data-testid="mace-wide-view-canvas"
                    onPointerDown={handleWidePointerDown}
                    onPointerMove={handleWidePointerMove}
                    onPointerUp={handleWidePointerUp}
                    className={`block aspect-square max-h-[380px] w-full touch-none object-contain ${
                      drawBoxMode ? 'cursor-crosshair' : 'cursor-pointer'
                    }`}
                  />
                </div>
                <div className="flex flex-wrap items-center justify-between gap-2 text-[10.5px] text-slate-600">
                  <span>
                    {drawBoxMode
                      ? 'Click & drag across the wide-view frame to define an ROI bounding box (synced to STEM & Lattice).'
                      : 'Click any amber Si site on the wide-view frame to inspect.'}
                  </span>
                  <div className="flex items-center gap-2.5 font-mono text-[10px]">
                    <span className="text-sky-700">Solid: User ROI</span>
                    <span className="text-emerald-700">Dashed: MCP Agent ROI</span>
                  </div>
                </div>

                {/* Active Frame Bounding Boxes List */}
                <div className="max-h-[120px] space-y-1 overflow-y-auto border-l pl-2.5 py-0.5 border-slate-300">
                  {frameBoxes.length === 0 ? (
                    <div className="text-[11px] text-slate-500">
                      No bounding boxes drawn on Frame {frameIdx + 1} yet. Drag on the wide-view map above or let the MCP agent draw boxes.
                    </div>
                  ) : (
                    frameBoxes.map((b) => (
                      <div
                        key={b.id}
                        className="flex flex-wrap items-center justify-between gap-2 border border-slate-200 bg-white px-2 py-1 text-[11px]"
                      >
                        <button
                          type="button"
                          onClick={() => {
                            if (b.anchorSiIdx !== undefined) setSelectedSiIdx(b.anchorSiIdx);
                          }}
                          className="min-w-0 flex-1 text-left"
                        >
                          <span
                            className={`mr-1.5 inline-block border px-1 font-mono text-[9.5px] font-semibold ${
                              b.source === 'agent'
                                ? 'border-emerald-200 bg-emerald-50 text-emerald-700'
                                : 'border-sky-200 bg-sky-50 text-sky-700'
                            }`}
                          >
                            {b.source === 'agent' ? 'MCP' : 'USER'}
                          </span>
                          <span className="font-medium text-slate-800">{b.label}</span>{' '}
                          <span className="font-mono text-[10px] text-slate-500">
                            ({b.siCount} Si · {b.cCount} C)
                          </span>
                        </button>
                        <button
                          type="button"
                          aria-label={`Delete bounding box ${b.label}`}
                          onClick={() => onRemoveBoundingBox(b.id)}
                          className="p-1 text-slate-400 hover:text-rose-600"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </div>
                    ))
                  )}
                </div>
              </div>

              {/* Zoomed-In Defect Supercell + Side Elevation + Bond Table */}
              <div className="flex flex-col gap-2">
                <div className="border border-slate-800 bg-[#090D14]">
                  <canvas
                    ref={zoomCanvasRef}
                    width={460}
                    height={330}
                    data-testid="mace-zoom-canvas"
                    className="block h-[265px] w-full object-contain"
                  />
                </div>
                <div className="border border-slate-800 bg-[#090D14]">
                  <canvas
                    ref={crossSectionRef}
                    width={460}
                    height={102}
                    className="block h-[92px] w-full object-contain"
                  />
                </div>

                <div className="overflow-x-auto">
                  <table className="booktabs">
                    <thead>
                      <tr className="border-b border-slate-200 text-[10px] uppercase tracking-wider text-slate-500">
                        <th className="px-2.5 py-1.5 font-medium">Neighbor</th>
                        <th className="px-2 py-1.5 text-right font-medium">r_2D</th>
                        <th className="px-2 py-1.5 text-right font-medium">r_3D</th>
                        <th className="px-2 py-1.5 text-right font-medium">W_ij</th>
                        <th className="px-2.5 py-1.5 text-right font-medium">Verdict</th>
                      </tr>
                    </thead>
                    <tbody className=" font-mono tabular-nums">
                      {relaxation.anchorBonds.map((b) => {
                        const st = verdictStyle(b.verdict);
                        return (
                          <tr key={b.neighborLocalIdx} className="hover:bg-slate-50">
                            <td className="px-2.5 py-1 font-sans text-slate-800">
                              <span className="font-semibold">{b.species}</span> #{b.neighborLocalIdx}
                            </td>
                            <td className="px-2 py-1 text-right text-slate-600">{b.r2dA.toFixed(3)}Å</td>
                            <td className="px-2 py-1 text-right font-semibold text-slate-900">
                              {b.r3dA.toFixed(3)}Å
                            </td>
                            <td className="px-2 py-1 text-right text-slate-700">
                              {b.bondOrder.toFixed(2)}
                            </td>
                            <td className="px-2.5 py-1 text-right font-sans">
                              <span className={`inline-block border px-1.5 py-0.5 text-[10px] font-medium ${st.badge}`}>
                                {st.label}
                              </span>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </section>

          <ErrorBoundary label="Agentic MACE panel">
          <AgenticMacePanel
            frameIdx={frameIdx}
            rawFrames={rawFrames}
            angstromPerPx={angstromPerPx}
            stemPixels={stemPixels}
            imageSize={imageSize}
            config={config}
            onUpdateConfig={onUpdateConfig}
            onUpsertBox={onAddBoundingBox}
            onRemoveBox={onRemoveBoundingBox}
            onRecordSiteReview={onRecordSiteReview}
            onUpsertRun={onUpsertRun}
            onDownloadTextFile={onDownloadTextFile}
            onChangeFrameIdx={setFrameIdx}
          />
          </ErrorBoundary>

          <section className="border-t border-slate-300 pt-2">
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
              <span className="text-slate-500">
                {agentRuns.length === 0
                  ? 'No agent runs recorded yet.'
                  : `${agentRuns.length} run(s) · ${reviewedCount} reviewed Si sites · ${boundingBoxes.length} ROI boxes`}
              </span>
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={() =>
                    onDownloadTextFile('agent_mcp_traces.json', buildTracesJson(agentRuns, boundingBoxes, reviewedSites), 'application/json')
                  }
                  className="inline-flex items-center gap-1 border border-slate-300 bg-transparent px-2 py-1 text-[11px] font-medium text-slate-700 hover:border-slate-900"
                >
                  <Download className="h-3 w-3" />
                  <span>Traces JSON</span>
                </button>
                <button
                  type="button"
                  onClick={() =>
                    onDownloadTextFile('si_unique_objects_50frames.csv', buildSiObjectsCsv(siCatalog.allSites, reviewedSites), 'text/csv')
                  }
                  className="inline-flex items-center gap-1 border border-slate-300 bg-transparent px-2 py-1 text-[11px] font-medium text-slate-700 hover:border-slate-900"
                >
                  <Download className="h-3 w-3" />
                  <span>All Si Objects CSV</span>
                </button>
                <button
                  type="button"
                  onClick={() => onDownloadTextFile('roi_bounding_boxes.csv', buildBoundingBoxesCsv(boundingBoxes), 'text/csv')}
                  className="inline-flex items-center gap-1 border border-slate-300 bg-transparent px-2 py-1 text-[11px] font-medium text-slate-700 hover:border-slate-900"
                >
                  <Download className="h-3 w-3" />
                  <span>ROI Boxes CSV</span>
                </button>
              </div>
            </div>
          </section>

          {/* 3 Diagnostic Physics Charts */}
          <div className="grid grid-cols-1 gap-x-8 gap-y-8 xl:grid-cols-3">
            <ScientificLineChart
              title="Surrogate z-Only Relaxation (FIRE)"
              subtitle="Max |F_z| (eV/Å) & Si pyramidal height Δz (Å) vs step"
              xLabel="Optimizer Step"
              yLabel="Force / Height"
              xDomain={[0, Math.max(4, relaxation.trace.length - 1)]}
              yDomain={[0, Math.max(1.2, ...relaxation.trace.map((t) => Math.max(t.maxFzEvA, Math.abs(t.siDzA)))) * 1.1]}
              lines={[
                {
                  id: 'fz',
                  label: 'max |F_z| (eV/Å)',
                  color: '#1E3A5F',
                  strokeWidth: 2.0,
                  points: relaxation.trace.map((t) => ({ x: t.step, y: t.maxFzEvA })),
                },
                {
                  id: 'dz',
                  label: 'Si Δz (Å)',
                  color: '#B4690E',
                  strokeWidth: 2.0,
                  points: relaxation.trace.map((t) => ({ x: t.step, y: Math.abs(t.siDzA) })),
                },
              ]}
              height={200}
              xDecimals={0}
              yDecimals={2}
            />

            <ScientificLineChart
              title="Defect-Zoom MD Bond Time Series"
              subtitle={`T=${mdTempK}K NVT · Covalent vibrations vs pore-gap excursion`}
              xLabel="MD Time (fs)"
              yLabel="3D Distance r(t) (Å)"
              xDomain={[0, Math.max(10, mdResult.trace[mdResult.trace.length - 1]?.timeFs ?? 80)]}
              yDomain={[1.4, 2.95]}
              lines={mdBondLines}
              height={200}
              xDecimals={0}
              yDecimals={2}
            />

            <ScientificLineChart
              title="50-Frame Outlier & Pore-Edge Trend"
              subtitle="Asymmetric Si sites (r_max/r_min ≥ 1.18) across irradiation"
              xLabel="STEM Frame"
              yLabel="Site Count"
              xDomain={[1, Math.max(2, allFramesOutliers.length)]}
              yDomain={[
                0,
                Math.max(4, ...allFramesOutliers.map((f) => Math.max(f.poreEdgeSiCount, f.asymmetricSiCount))) * 1.15,
              ]}
              lines={[
                {
                  id: 'asym',
                  label: 'Asymmetric Si Outliers',
                  color: '#A04020',
                  strokeWidth: 2.0,
                  points: allFramesOutliers.map((f) => ({ x: f.frame, y: f.asymmetricSiCount })),
                },
                {
                  id: 'pore-si',
                  label: 'Pore-Adjacent Si',
                  color: '#0F766E',
                  strokeWidth: 2.0,
                  points: allFramesOutliers.map((f) => ({ x: f.frame, y: f.poreEdgeSiCount })),
                },
              ]}
              height={200}
              xDecimals={0}
              yDecimals={0}
            />
          </div>

          {/* Python Atomic-MCP + MACE/ASE Code Viewer */}
          <section className="border-t border-slate-900">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 py-2.5">
              <div className="flex flex-wrap items-center gap-2">
                <Terminal className="h-4 w-4 text-slate-700" aria-hidden="true" />
                <h2 className="font-serif text-[16px] font-medium leading-snug text-slate-900">
                  Python Atomic-MCP Server &amp; Batch Runner
                </h2>
                <div className="flex border border-slate-300">
                  <button
                    type="button"
                    onClick={() => setPyTab('mcp')}
                    className={`px-2.5 py-1 text-[11px] font-medium ${
                      pyTab === 'mcp' ? 'bg-blue-600 text-white' : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    atomic_mcp_server.py
                  </button>
                  <button
                    type="button"
                    onClick={() => setPyTab('agent')}
                    className={`px-2.5 py-1 text-[11px] font-medium ${
                      pyTab === 'agent' ? 'bg-blue-600 text-white' : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    agentic_mace_loop.py
                  </button>
                </div>
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={handleCopyPython}
                  className="inline-flex items-center gap-1.5 border border-slate-300 bg-transparent px-2.5 py-1 text-xs font-medium text-slate-700 hover:border-slate-900"
                >
                  {copiedPy ? <Check className="h-3.5 w-3.5 text-emerald-600" /> : <Copy className="h-3.5 w-3.5" />}
                  <span>{copiedPy ? 'Copied' : 'Copy'}</span>
                </button>
                <button
                  type="button"
                  onClick={() => onDownloadTextFile(activePyName, activePySource, 'text/x-python')}
                  className="inline-flex items-center gap-1.5 border border-slate-900 bg-slate-900 px-2.5 py-1 text-xs font-medium text-white hover:bg-slate-800"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>Download .py</span>
                </button>
              </div>
            </div>

            <pre className="max-h-[340px] overflow-auto bg-[#F3F1EC] p-4 font-mono text-[11px] leading-relaxed text-slate-800 border-l border-slate-300">
              <code>{activePySource}</code>
            </pre>
          </section>
        </div>
      </div>
    </div>
  );
}
