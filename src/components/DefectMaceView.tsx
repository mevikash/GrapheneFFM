import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Bot,
  Box,
  Check,
  CheckCircle2,
  Copy,
  Download,
  Lock,
  Play,
  Square,
  Terminal,
  Trash2,
} from 'lucide-react';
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
  AgentCommittedCutoff,
  AgentRunRecord,
  AgentSiteReview,
  AgentToolCallRecord,
  AgentTraceTurn,
  AnalysisConfig,
  DefectBoundingBox,
  FullAnalysisResult,
  LlmProviderId,
  RawAtom,
  SiEnvironmentClass,
} from '../physics/types';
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
}

interface LlmStatusResponse {
  activeProvider: string;
  activeModel: string;
  geminiConfigured: boolean;
  openaiConfigured: boolean;
  anthropicConfigured: boolean;
  ollamaBaseUrl: string;
  openaiBaseUrl: string;
}

const PROVIDER_DEFAULTS: Record<LlmProviderId, { label: string; model: string; baseUrl: string }> = {
  gemini: {
    label: 'Google Gemini (Server Env Key)',
    model: 'gemini-3.5-flash-lite',
    baseUrl: '',
  },
  openai_compatible: {
    label: 'OpenAI / OpenRouter / DeepSeek / Groq',
    model: 'gpt-4o-mini',
    baseUrl: 'https://api.openai.com/v1',
  },
  anthropic: {
    label: 'Anthropic Claude (Server Env Key)',
    model: 'claude-sonnet-4-20250514',
    baseUrl: 'https://api.anthropic.com',
  },
  ollama: {
    label: 'Ollama / Local vLLM (OpenAI-Compatible)',
    model: 'qwen2.5:14b',
    baseUrl: 'http://localhost:11434/v1',
  },
};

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
}: DefectMaceViewProps) {
  const [frameIdx, setFrameIdx] = useState(0);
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

  // Provider-independent LLM settings (no browser key fields)
  const [provider, setProvider] = useState<LlmProviderId>('gemini');
  const [modelName, setModelName] = useState(PROVIDER_DEFAULTS.gemini.model);
  const [customBaseUrl, setCustomBaseUrl] = useState('');
  const [llmStatus, setLlmStatus] = useState<LlmStatusResponse | null>(null);

  // Streaming execution state
  const [agentRunning, setAgentRunning] = useState(false);
  const [batchProgress, setBatchProgress] = useState<{
    done: number;
    total: number;
    activeLabel: string;
  } | null>(null);
  const [statusMessage, setStatusMessage] = useState<string>('');
  const [agentError, setAgentError] = useState<string | null>(null);
  const [agentObjective, setAgentObjective] = useState('');
  const [appliedAgentCut, setAppliedAgentCut] = useState(false);
  const abortControllerRef = useRef<AbortController | null>(null);

  const [pyTab, setPyTab] = useState<'mcp' | 'agent'>('mcp');
  const [copiedPy, setCopiedPy] = useState(false);

  const wideCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const zoomCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const crossSectionRef = useRef<HTMLCanvasElement | null>(null);

  // Fetch safe boolean server provider readiness on mount
  useEffect(() => {
    let cancelled = false;
    fetch('/api/llm-status')
      .then((r) => (r.ok ? r.json() : null))
      .then((data: LlmStatusResponse | null) => {
        if (!cancelled && data) setLlmStatus(data);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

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

  // Instant local MACE-cluster z-relaxation + zoomed defect NVT MD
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

  const handleProviderChange = (nextProv: LlmProviderId) => {
    setProvider(nextProv);
    setModelName(PROVIDER_DEFAULTS[nextProv].model);
    setCustomBaseUrl(PROVIDER_DEFAULTS[nextProv].baseUrl);
  };

  // Stream a single site workflow over SSE and update trace/boxes live
  const streamSingleSiteWorkflow = async (
    targetFrameIdx: number,
    targetAnchorSiIdx: number,
    signal: AbortSignal
  ) => {
    const runId = `run_f${targetFrameIdx}_si${targetAnchorSiIdx}_${Date.now().toString(36)}`;
    let liveTurns: AgentTraceTurn[] = [];
    let liveCutoffs: AgentCommittedCutoff[] = [];

    const initialRun: AgentRunRecord = {
      runId,
      frameIdx: targetFrameIdx,
      anchorSiIdx: targetAnchorSiIdx,
      provider,
      model: modelName.trim() || PROVIDER_DEFAULTS[provider].model,
      startedAtIso: new Date().toISOString(),
      status: 'running',
      turns: [],
      committedCutoffs: [],
      finalNarrative: '',
    };
    onUpsertRun(initialRun);
    onToggleOptionalOverlay(true);

    const frameAtoms = rawFrames[targetFrameIdx] ?? rawFrames[0] ?? [];
    const userBoxesForFrame = boundingBoxes
      .filter((b) => b.frameIdx === targetFrameIdx && b.source === 'user')
      .map((b) => ({
        id: b.id,
        label: b.label,
        category: b.category,
        xMinA: b.xMinA,
        yMinA: b.yMinA,
        xMaxA: b.xMaxA,
        yMaxA: b.yMaxA,
      }));

    const resp = await fetch('/api/agent-defect-loop-stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal,
      body: JSON.stringify({
        frameIdx: targetFrameIdx,
        angstromPerPx,
        anchorSiIdx: targetAnchorSiIdx,
        radiusA,
        preservePores,
        zSeedA,
        mdTempK,
        frameAtoms,
        objectiveNote: agentObjective.trim() || undefined,
        userBoundingBoxes: userBoxesForFrame,
        llm: {
          provider,
          model: modelName.trim() || PROVIDER_DEFAULTS[provider].model,
          baseUrl: customBaseUrl.trim() || undefined,
        },
      }),
    });

    if (!resp.ok || !resp.body) {
      const errJson = await resp.json().catch(() => ({}));
      throw new Error(String((errJson as Record<string, unknown>)?.error ?? `HTTP ${resp.status}`));
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    const handleSseBlock = (block: string) => {
      const lines = block.split(/\r?\n/);
      let eventName = 'message';
      const dataLines: string[] = [];
      for (const ln of lines) {
        if (ln.startsWith('event:')) eventName = ln.slice(6).trim();
        else if (ln.startsWith('data:')) dataLines.push(ln.slice(5).trim());
      }
      if (dataLines.length === 0) return;
      let payload: Record<string, unknown>;
      try {
        payload = JSON.parse(dataLines.join('\n')) as Record<string, unknown>;
      } catch {
        return;
      }

      if (eventName === 'status') {
        setStatusMessage(String(payload.message ?? ''));
      } else if (eventName === 'turn_start') {
        const turnNum = Number(payload.turn ?? liveTurns.length + 1);
        const thoughts = Array.isArray(payload.thoughts) ? payload.thoughts.map(String) : [];
        if (!liveTurns.some((t) => t.turn === turnNum)) {
          liveTurns = [...liveTurns, { turn: turnNum, thoughts, calls: [] }];
          onUpsertRun({ ...initialRun, turns: liveTurns, committedCutoffs: liveCutoffs });
        }
      } else if (eventName === 'tool_call') {
        const turnNum = Number(payload.turn ?? 1);
        const rec: AgentToolCallRecord = {
          tool: String(payload.tool ?? ''),
          arguments: (payload.arguments ?? {}) as Record<string, unknown>,
          result: payload.result,
          timestampIso: String(payload.timestampIso ?? new Date().toISOString()),
        };
        liveTurns = liveTurns.map((t) =>
          t.turn === turnNum ? { ...t, calls: [...t.calls, rec] } : t
        );
        if (!liveTurns.some((t) => t.turn === turnNum)) {
          liveTurns = [...liveTurns, { turn: turnNum, thoughts: [], calls: [rec] }];
        }
        onUpsertRun({ ...initialRun, turns: liveTurns, committedCutoffs: liveCutoffs });
      } else if (eventName === 'bounding_box') {
        onAddBoundingBox(payload as unknown as DefectBoundingBox);
      } else if (eventName === 'cutoff_committed') {
        liveCutoffs = [...liveCutoffs, payload as unknown as AgentCommittedCutoff];
        onUpsertRun({ ...initialRun, turns: liveTurns, committedCutoffs: liveCutoffs });
      } else if (eventName === 'complete') {
        const finalNarrative = String(payload.finalNarrative ?? '');
        const completeTurns = Array.isArray(payload.trace)
          ? (payload.trace as AgentTraceTurn[])
          : liveTurns;
        const completeCutoffs = Array.isArray(payload.committedCutoffs)
          ? (payload.committedCutoffs as AgentCommittedCutoff[])
          : liveCutoffs;
        if (Array.isArray(payload.boundingBoxes)) {
          for (const b of payload.boundingBoxes) {
            onAddBoundingBox(b as DefectBoundingBox);
          }
        }
        if (payload.siteReview && typeof payload.siteReview === 'object') {
          onRecordSiteReview(payload.siteReview as AgentSiteReview);
        }
        onUpsertRun({
          ...initialRun,
          model: String(payload.model ?? initialRun.model),
          status: 'complete',
          completedAtIso: new Date().toISOString(),
          turns: completeTurns,
          committedCutoffs: completeCutoffs,
          finalNarrative,
        });
      } else if (eventName === 'error') {
        const msg = String(payload.error ?? 'Workflow stream error.');
        onUpsertRun({
          ...initialRun,
          status: 'error',
          errorMessage: msg,
          turns: liveTurns,
          committedCutoffs: liveCutoffs,
        });
        throw new Error(msg);
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split('\n\n');
      buffer = parts.pop() ?? '';
      for (const part of parts) {
        if (part.trim()) handleSseBlock(part);
      }
    }
    if (buffer.trim()) handleSseBlock(buffer);
  };

  const handleRunActiveOrSelected = async (mode: 'single' | 'batch') => {
    const queue =
      mode === 'batch' && selectedSiKeys.length > 0
        ? selectedSiKeys
            .map((k) => {
              const [fStr, sStr] = k.split(':');
              return { frameIdx: Number(fStr), anchorSiIdx: Number(sStr) };
            })
            .filter((x) => Number.isFinite(x.frameIdx) && Number.isFinite(x.anchorSiIdx))
        : activeOutlier
          ? [{ frameIdx, anchorSiIdx: activeOutlier.anchorSiIdx }]
          : [];

    if (queue.length === 0) return;
    const ctrl = new AbortController();
    abortControllerRef.current = ctrl;

    setAgentRunning(true);
    setAgentError(null);
    setAppliedAgentCut(false);
    setBatchProgress(
      queue.length > 1
        ? { done: 0, total: queue.length, activeLabel: `Fr ${queue[0].frameIdx + 1} · Si#${queue[0].anchorSiIdx}` }
        : null
    );

    try {
      for (let i = 0; i < queue.length; i++) {
        if (ctrl.signal.aborted) break;
        const item = queue[i];
        setFrameIdx(item.frameIdx);
        setSelectedSiIdx(item.anchorSiIdx);
        if (queue.length > 1) {
          setBatchProgress({
            done: i,
            total: queue.length,
            activeLabel: `Fr ${item.frameIdx + 1} · Si#${item.anchorSiIdx}`,
          });
        }
        await streamSingleSiteWorkflow(item.frameIdx, item.anchorSiIdx, ctrl.signal);
        if (queue.length > 1) {
          setBatchProgress({
            done: i + 1,
            total: queue.length,
            activeLabel: `Completed Fr ${item.frameIdx + 1} · Si#${item.anchorSiIdx}`,
          });
        }
      }
    } catch (err) {
      if (!ctrl.signal.aborted) {
        setAgentError(
          err instanceof Error ? err.message : 'Unable to execute Atomic-MCP + MACE workflow.'
        );
      }
    } finally {
      setAgentRunning(false);
      setStatusMessage('');
      abortControllerRef.current = null;
    }
  };

  const handleStopBatch = () => {
    abortControllerRef.current?.abort();
    setAgentRunning(false);
    setStatusMessage('Workflow stopped by user.');
  };

  const latestRun = agentRuns[0] ?? null;

  const handleApplyAgentCutoffs = () => {
    const committed =
      latestRun?.committedCutoffs?.[latestRun.committedCutoffs.length - 1];
    const targetSic = committed ? committed.rCutSicA : mdResult.derivedSicCutA;
    onUpdateConfig({
      cutoffStrategy: 'custom',
      rCutCcA: committed?.rCutCcA ?? config.rCutCcA,
      rCutSicA: targetSic,
      rCutSisiA: committed?.rCutSisiA ?? config.rCutSisiA,
      cutoffSwitchDA: committed?.switchingWidthA ?? config.cutoffSwitchDA,
      si3BucklingDzA: Number(
        Math.max(0.45, Math.min(0.85, Math.abs(relaxation.anchorSiDzA))).toFixed(2)
      ),
      applySi3BucklingCorrection: true,
    });
    setAppliedAgentCut(true);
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

  const mdBondColors = ['#10B981', '#2563EB', '#F59E0B', '#F43F5E'];
  const mdBondLines = mdResult.trackedBonds.map((b, idx) => ({
    id: `md-b-${b.neighborLocalIdx}`,
    label: `#${b.neighborLocalIdx} (${b.species}, ${verdictStyle(b.verdict).label})`,
    color: mdBondColors[idx % mdBondColors.length],
    strokeWidth: 1.9,
    dashed: b.verdict === 'broken_pore_gap',
    points: mdResult.trace.map((t) => ({ x: t.timeFs, y: t.bondLengthsA[idx] ?? b.meanRA })),
  }));

  const selectedProviderStatusOk =
    provider === 'ollama' ||
    (provider === 'gemini' && llmStatus?.geminiConfigured) ||
    (provider === 'openai_compatible' && llmStatus?.openaiConfigured) ||
    (provider === 'anthropic' && llmStatus?.anthropicConfigured);

  return (
    <div className="flex flex-col gap-4">
      {/* Optional MACE-MCP Layer Control Banner */}
      <div className="flex flex-wrap items-center justify-between gap-3 border border-slate-200 bg-white px-4 py-2.5 text-xs">
        <div className="flex flex-wrap items-center gap-3">
          <span className="font-semibold text-slate-900">
            Optional MACE-MCP + BYO-LLM Defect Supplement
          </span>
          <span
            className={`border px-2 py-0.5 font-mono text-[11px] font-medium ${
              reviewedCount > 0 || optionalMaceOverlay
                ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                : 'border-slate-200 bg-slate-50 text-slate-600'
            }`}
          >
            {reviewedCount > 0
              ? `Active Supplement: ${reviewedCount} / ${siCatalog.totalSiSites} Si sites reviewed`
              : 'Standby (0 reviews — analytical tools isolated)'}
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
            <span>Enable MACE Diagnostic Overlay</span>
          </label>
          {(agentRuns.length > 0 || boundingBoxes.length > 0 || reviewedCount > 0) && (
            <button
              type="button"
              onClick={onResetWorkflow}
              className="inline-flex items-center gap-1 border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50"
            >
              <Trash2 className="h-3 w-3" />
              <span>Clear Traces &amp; Boxes</span>
            </button>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-[355px_minmax(0,1fr)]">
        {/* Left Sidebar: All-Si Molecular Environments (No 3-Object Cap) + Supercell Controls + Math */}
        <aside className="flex flex-col gap-3">
          <section className="border border-slate-200 bg-white p-4">
            <div className="flex items-center justify-between">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-800">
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
                        ? 'border-slate-900 bg-slate-900 text-white'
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
                className="border border-slate-200 bg-white px-2 py-1 text-[10.5px] font-medium text-slate-700 hover:bg-slate-50"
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
                    className={`flex items-start gap-2 border p-2 text-[11px] transition-colors ${
                      isSel
                        ? 'border-blue-600 bg-blue-50 text-slate-900'
                        : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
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
          <section className="border border-slate-200 bg-white p-4">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-800">
                MCP Supercell &amp; xy-Lock
              </h2>
              <span className="inline-flex items-center gap-1 border border-slate-200 bg-slate-50 px-1.5 py-0.5 font-mono text-[10px] text-slate-700">
                <Lock className="h-2.5 w-2.5 text-blue-600" />
                xy Fixed · z Free
              </span>
            </div>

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
          <section className="border border-slate-200 bg-slate-50 p-4">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-800">
              MACE Cluster &amp; z-Relaxation Math
            </h2>
            <div className="mt-2 space-y-2 text-[11px] text-slate-700 [&_.katex]:!text-[0.75rem]">
              <div>
                <div className="font-semibold text-slate-800">1. Equivariant MACE Energy</div>
                <MathFormula
                  displayMode
                  latex={String.raw`E_i = \sum_{\nu} W_{\nu} B_{i,\nu}^{(2)} + \sum_{j<k} B_{ijk}^{(3)}(r_{ij}, r_{ik}, \cos\theta_{jik})`}
                />
              </div>
              <div className="border-t border-slate-200 pt-2">
                <div className="font-semibold text-slate-800">2. xy-Locked z-Relaxation</div>
                <MathFormula
                  displayMode
                  latex={String.raw`\nabla_{x,y}\mathbf{r}_i \equiv \mathbf{0}, \quad F_{z,i} = -\frac{\partial E_{\mathrm{MACE}}}{\partial z_i}, \quad r_{\mathrm{3D}} = \sqrt{r_{\parallel}^2 + \Delta z^2}`}
                />
              </div>
            </div>
          </section>
        </aside>

        {/* Main Column */}
        <div className="flex min-w-0 flex-col gap-4">
          {/* Wide-View HAADF-STEM Context Map (with Interactive User/Agent Bounding Boxes) + Zoomed MACE Panel */}
          <section className="border border-slate-200 bg-white">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-2.5">
              <div>
                <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-800">
                  Wide-View ROI Bounding Boxes &amp; Defect-Zoom xy-Locked Supercell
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
                      : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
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

            <div className="grid grid-cols-1 gap-4 p-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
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
                <div className="max-h-[120px] space-y-1 overflow-y-auto border border-slate-200 bg-slate-50 p-2">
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

                <div className="overflow-x-auto border border-slate-200">
                  <table className="w-full border-collapse text-left text-[11px]">
                    <thead>
                      <tr className="border-b border-slate-200 bg-slate-50 text-[10px] uppercase tracking-wider text-slate-500">
                        <th className="px-2.5 py-1.5 font-medium">Neighbor</th>
                        <th className="px-2 py-1.5 text-right font-medium">r_2D</th>
                        <th className="px-2 py-1.5 text-right font-medium">r_3D</th>
                        <th className="px-2 py-1.5 text-right font-medium">W_ij</th>
                        <th className="px-2.5 py-1.5 text-right font-medium">Verdict</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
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

          {/* Provider-Independent BYO-LLM + Streaming SSE Agentic Workflow */}
          <section className="border border-slate-200 bg-white">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-slate-50 px-4 py-2.5">
              <div className="flex items-center gap-2">
                <Bot className="h-4 w-4 text-blue-600" aria-hidden="true" />
                <div>
                  <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-800">
                    Provider-Independent LLM + Atomic-MCP Streaming Workflow (SSE)
                  </h2>
                  <p className="mt-0.5 text-[11px] text-slate-500">
                    Bring any LLM endpoint (Gemini, OpenAI-compatible, Anthropic, Ollama) — nothing preconfigured, real-time streaming trace
                  </p>
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className={`border px-2 py-0.5 font-mono text-[10.5px] ${
                    selectedProviderStatusOk
                      ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                      : 'border-amber-200 bg-amber-50 text-amber-800'
                  }`}
                >
                  {provider === 'ollama'
                    ? 'Local Ollama / vLLM Endpoint'
                    : selectedProviderStatusOk
                      ? `Server Key Configured (${provider})`
                      : `Set Server Key in .env (${provider})`}
                </span>
              </div>
            </div>

            <div className="p-4">
              {/* BYO-LLM Provider, Model, Endpoint URL */}
              <div className="grid grid-cols-1 gap-2.5 md:grid-cols-3">
                <div>
                  <label htmlFor="llm-provider-select" className="block text-[10.5px] font-medium text-slate-600">
                    LLM Provider
                  </label>
                  <select
                    id="llm-provider-select"
                    value={provider}
                    onChange={(e) => handleProviderChange(e.target.value as LlmProviderId)}
                    className="mt-1 h-9 w-full border border-slate-200 bg-slate-50 px-2.5 text-xs text-slate-900 focus:border-blue-600 focus:bg-white focus:outline-none"
                  >
                    {(Object.keys(PROVIDER_DEFAULTS) as LlmProviderId[]).map((pid) => (
                      <option key={pid} value={pid}>
                        {PROVIDER_DEFAULTS[pid].label}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label htmlFor="llm-model-input" className="block text-[10.5px] font-medium text-slate-600">
                    Model ID
                  </label>
                  <input
                    id="llm-model-input"
                    type="text"
                    value={modelName}
                    onChange={(e) => setModelName(e.target.value)}
                    placeholder="e.g., gpt-4o-mini, claude-sonnet-4-20250514, qwen2.5:14b"
                    className="mt-1 h-9 w-full border border-slate-200 bg-slate-50 px-2.5 font-mono text-xs text-slate-900 focus:border-blue-600 focus:bg-white focus:outline-none"
                  />
                </div>

                <div>
                  <label htmlFor="llm-baseurl-input" className="block text-[10.5px] font-medium text-slate-600">
                    Custom Base URL (Optional)
                  </label>
                  <input
                    id="llm-baseurl-input"
                    type="url"
                    value={customBaseUrl}
                    onChange={(e) => setCustomBaseUrl(e.target.value)}
                    placeholder={
                      provider === 'gemini'
                        ? 'Google GenAI default'
                        : PROVIDER_DEFAULTS[provider].baseUrl
                    }
                    className="mt-1 h-9 w-full border border-slate-200 bg-slate-50 px-2.5 font-mono text-xs text-slate-900 focus:border-blue-600 focus:bg-white focus:outline-none"
                  />
                </div>
              </div>

              {/* Action Controls */}
              <div className="mt-3 flex flex-col gap-2 lg:flex-row lg:items-center">
                <input
                  type="text"
                  value={agentObjective}
                  onChange={(e) => setAgentObjective(e.target.value)}
                  placeholder="Optional investigation note (e.g., verify strained Si–C bridges & draw bounding box around pore edge)"
                  aria-label="Atomic-MCP agent investigation note"
                  className="h-9 flex-1 border border-slate-200 bg-slate-50 px-3 text-xs text-slate-800 placeholder:text-slate-400 focus:border-blue-600 focus:bg-white focus:outline-none"
                />

                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => handleRunActiveOrSelected('single')}
                    disabled={agentRunning || !activeOutlier}
                    className="inline-flex h-9 items-center justify-center gap-1.5 border border-blue-600 bg-blue-600 px-3.5 text-xs font-medium text-white transition-colors hover:bg-blue-700 disabled:opacity-60"
                  >
                    <Play className="h-3.5 w-3.5" />
                    <span>Run Active Site (SSE)</span>
                  </button>

                  <button
                    type="button"
                    onClick={() => handleRunActiveOrSelected('batch')}
                    disabled={agentRunning || selectedSiKeys.length === 0}
                    className="inline-flex h-9 items-center justify-center gap-1.5 border border-slate-900 bg-slate-900 px-3.5 text-xs font-medium text-white transition-colors hover:bg-slate-800 disabled:opacity-50"
                  >
                    <Play className="h-3.5 w-3.5" />
                    <span>Run Selected Batch ({selectedSiKeys.length})</span>
                  </button>

                  {agentRunning && (
                    <button
                      type="button"
                      onClick={handleStopBatch}
                      className="inline-flex h-9 items-center gap-1 border border-rose-600 bg-rose-600 px-3 text-xs font-medium text-white hover:bg-rose-700"
                    >
                      <Square className="h-3 w-3" />
                      <span>Stop</span>
                    </button>
                  )}
                </div>
              </div>

              {(agentRunning || batchProgress) && (
                <div className="mt-3 border border-blue-200 bg-blue-50/70 px-3 py-2 text-xs text-blue-900">
                  <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px]">
                    <span>{statusMessage || 'Streaming MCP tool trace…'}</span>
                    {batchProgress && (
                      <span>
                        Batch: {batchProgress.done} / {batchProgress.total} ({batchProgress.activeLabel})
                      </span>
                    )}
                  </div>
                  {batchProgress && (
                    <div className="mt-1.5 h-1.5 w-full bg-blue-200">
                      <div
                        className="h-full bg-blue-600 transition-all"
                        style={{
                          width: `${Math.round((batchProgress.done / Math.max(1, batchProgress.total)) * 100)}%`,
                        }}
                      />
                    </div>
                  )}
                </div>
              )}

              {agentError && (
                <div
                  role="alert"
                  className="mt-3 flex items-start gap-2 border border-amber-300 bg-amber-50 px-3 py-2.5 text-xs text-amber-900"
                >
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
                  <div>
                    <div className="font-semibold">Agentic MCP Workflow Notice</div>
                    <div className="mt-0.5 text-[11px]">{agentError}</div>
                  </div>
                </div>
              )}

              {/* Export Bar for Traces, Objects & ROI Boxes */}
              <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2.5 text-[11px]">
                <span className="text-slate-500">
                  {agentRuns.length === 0
                    ? 'No execution trace recorded yet (nothing preconfigured).'
                    : `${agentRuns.length} run(s) · ${reviewedCount} reviewed Si sites · ${boundingBoxes.length} ROI boxes`}
                </span>
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() =>
                      onDownloadTextFile(
                        'agent_mcp_traces.json',
                        buildTracesJson(agentRuns, boundingBoxes, reviewedSites),
                        'application/json'
                      )
                    }
                    className="inline-flex items-center gap-1 border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50"
                  >
                    <Download className="h-3 w-3" />
                    <span>Traces JSON</span>
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      onDownloadTextFile(
                        'si_unique_objects_50frames.csv',
                        buildSiObjectsCsv(siCatalog.allSites, reviewedSites),
                        'text/csv'
                      )
                    }
                    className="inline-flex items-center gap-1 border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50"
                  >
                    <Download className="h-3 w-3" />
                    <span>All Si Objects CSV</span>
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      onDownloadTextFile(
                        'roi_bounding_boxes.csv',
                        buildBoundingBoxesCsv(boundingBoxes),
                        'text/csv'
                      )
                    }
                    className="inline-flex items-center gap-1 border border-slate-200 bg-white px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50"
                  >
                    <Download className="h-3 w-3" />
                    <span>ROI Boxes CSV</span>
                  </button>
                </div>
              </div>

              {/* Empty state vs Live Streaming Trace Runs */}
              {agentRuns.length === 0 ? (
                <div
                  data-testid="agent-trace-empty"
                  className="mt-3 border border-dashed border-slate-300 bg-slate-50 p-4 text-center text-xs text-slate-600"
                >
                  Nothing is preconfigured. Select any unique Si environments in the catalog (or drag an ROI box on the wide-view frame above), choose your LLM provider, and run to watch MCP tool calls and bounding boxes build in real time.
                </div>
              ) : (
                <div data-testid="agent-trace-panel" className="mt-3 space-y-3">
                  {agentRuns.slice(0, 8).map((run) => (
                    <div
                      key={run.runId}
                      className="min-w-0 space-y-2.5 border border-slate-200 bg-slate-50 p-3.5"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2 text-xs font-semibold text-slate-900">
                          {run.status === 'complete' ? (
                            <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" />
                          ) : run.status === 'error' ? (
                            <AlertTriangle className="h-4 w-4 shrink-0 text-rose-600" />
                          ) : (
                            <div className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-blue-600 border-t-transparent" />
                          )}
                          <span>
                            Fr {run.frameIdx + 1} · Si #{run.anchorSiIdx} ({run.provider}: {run.model}) ·{' '}
                            {run.turns.length} turns
                          </span>
                        </div>
                        {run.committedCutoffs.length > 0 && run.runId === latestRun?.runId && (
                          <button
                            type="button"
                            onClick={handleApplyAgentCutoffs}
                            className="inline-flex items-center gap-1.5 border border-slate-900 bg-slate-900 px-3 py-1 text-xs font-medium text-white hover:bg-slate-800"
                          >
                            <Check className="h-3.5 w-3.5" />
                            <span>
                              {appliedAgentCut ? 'Applied to Pipeline' : 'Apply Agent Cutoffs'}
                            </span>
                          </button>
                        )}
                      </div>

                      {run.finalNarrative && (
                        <div className="border border-slate-200 bg-white p-2.5 text-xs leading-relaxed text-slate-800 break-words">
                          {run.finalNarrative.split(/(\$[^$]+\$)/g).map((seg, i) =>
                            seg.startsWith('$') && seg.endsWith('$') && seg.length > 2 ? (
                              <MathFormula key={i} latex={seg.slice(1, -1)} />
                            ) : (
                              <span key={i}>{seg}</span>
                            )
                          )}
                        </div>
                      )}

                      {run.committedCutoffs.length > 0 && (
                        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                          {run.committedCutoffs.map((c, idx) => (
                            <div key={idx} className="min-w-0 border border-emerald-200 bg-emerald-50/70 p-2 text-xs">
                              <div className="font-semibold text-emerald-900 break-words">
                                Committed Cutoff: {c.siSiteClass}
                              </div>
                              <div className="mt-0.5 font-mono text-[11px] text-emerald-800 tabular-nums">
                                R_CC={c.rCutCcA.toFixed(3)}Å · R_SiC={c.rCutSicA.toFixed(3)}Å · R_SiSi=
                                {c.rCutSisiA.toFixed(3)}Å (±{c.switchingWidthA.toFixed(3)}Å)
                              </div>
                            </div>
                          ))}
                        </div>
                      )}

                      <div className="space-y-1.5">
                        {run.turns.map((step) => (
                          <div key={step.turn} className="border border-slate-200 bg-white p-2 text-[11px]">
                            <div className="flex items-center justify-between font-mono text-[10px] font-semibold text-slate-700">
                              <span>TURN {step.turn}</span>
                              <span>{step.calls.length} MCP call(s)</span>
                            </div>
                            {step.thoughts.length > 0 && (
                              <p className="mt-1 border-l-2 border-blue-300 pl-2 italic text-slate-600 break-words">
                                {step.thoughts.join(' ')}
                              </p>
                            )}
                            {step.calls.map((c, cIdx) => (
                              <div key={cIdx} className="mt-1.5 border border-slate-200 bg-slate-50 p-1.5">
                                <div className="font-mono text-[10.5px] font-semibold text-blue-700 break-all">
                                  mcp::{c.tool}({JSON.stringify(c.arguments)})
                                </div>
                                <pre className="mt-1 max-h-[110px] overflow-auto whitespace-pre-wrap break-words font-mono text-[10px] text-slate-700">
                                  {JSON.stringify(c.result, null, 2)}
                                </pre>
                              </div>
                            ))}
                          </div>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </section>

          {/* 3 Diagnostic Physics Charts */}
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
            <ScientificLineChart
              title="MACE z-Only Relaxation (FIRE)"
              subtitle="Max |F_z| (eV/Å) & Si pyramidal height Δz (Å) vs step"
              xLabel="Optimizer Step"
              yLabel="Force / Height"
              xDomain={[0, Math.max(4, relaxation.trace.length - 1)]}
              yDomain={[0, Math.max(1.2, ...relaxation.trace.map((t) => Math.max(t.maxFzEvA, Math.abs(t.siDzA)))) * 1.1]}
              lines={[
                {
                  id: 'fz',
                  label: 'max |F_z| (eV/Å)',
                  color: '#2563EB',
                  strokeWidth: 2.0,
                  points: relaxation.trace.map((t) => ({ x: t.step, y: t.maxFzEvA })),
                },
                {
                  id: 'dz',
                  label: 'Si Δz (Å)',
                  color: '#D97706',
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
                  color: '#F43F5E',
                  strokeWidth: 2.0,
                  points: allFramesOutliers.map((f) => ({ x: f.frame, y: f.asymmetricSiCount })),
                },
                {
                  id: 'pore-si',
                  label: 'Pore-Adjacent Si',
                  color: '#0D9488',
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
          <section className="border border-slate-200 bg-white">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-2.5">
              <div className="flex flex-wrap items-center gap-2">
                <Terminal className="h-4 w-4 text-slate-700" aria-hidden="true" />
                <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-800">
                  Python Atomic-MCP Server &amp; Batch Runner
                </h2>
                <div className="flex border border-slate-200 bg-slate-50">
                  <button
                    type="button"
                    onClick={() => setPyTab('mcp')}
                    className={`px-2.5 py-1 text-[11px] font-medium ${
                      pyTab === 'mcp' ? 'bg-slate-900 text-white' : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    atomic_mcp_server.py
                  </button>
                  <button
                    type="button"
                    onClick={() => setPyTab('agent')}
                    className={`px-2.5 py-1 text-[11px] font-medium ${
                      pyTab === 'agent' ? 'bg-slate-900 text-white' : 'text-slate-600 hover:text-slate-900'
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
                  className="inline-flex items-center gap-1.5 border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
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

            <pre className="max-h-[340px] overflow-auto bg-[#0F172A] p-4 font-mono text-[11px] leading-relaxed text-slate-200">
              <code>{activePySource}</code>
            </pre>
          </section>
        </div>
      </div>
    </div>
  );
}
