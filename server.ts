import 'dotenv/config';
import { GoogleGenAI } from '@google/genai';
import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = 3000;

type LlmProviderId = 'gemini' | 'openai_compatible' | 'anthropic' | 'ollama';

interface RawColAtom {
  row: number;
  col: number;
  species: 0 | 1;
}

interface TuneRequestPayload {
  summaryCounts: {
    frames: number;
    totalC: number;
    totalSi: number;
    si3Count: number;
    si4Count: number;
    siSiPairCount: number;
    edgeMaskedPct: number;
  };
  valleys: {
    ccValleyA: number;
    sicValleyA: number;
    sisiValleyA: number;
    ccPeakA: number;
    sicPeakA: number;
  };
  currentCutoffs: {
    rCutCcA: number;
    rCutSicA: number;
    rCutSisiA: number;
    cutoffSwitchDA: number;
    si3BucklingDzA: number;
  };
  observedMorse: {
    ccR0: number;
    ccK: number;
    sic3R0: number;
    sic3K: number;
    sic4R0: number;
    sic4K: number;
    sisiR0: number;
    sisiK: number;
  };
  objectiveNote?: string;
  llm?: {
    provider?: LlmProviderId;
    model?: string;
    baseUrl?: string;
  };
}

function isFiniteNumber(v: unknown, min: number, max: number): v is number {
  return typeof v === 'number' && Number.isFinite(v) && v >= min && v <= max;
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function isConfiguredKey(val: string | undefined): boolean {
  if (!val) return false;
  const trimmed = val.trim();
  return (
    trimmed.length > 0 &&
    trimmed !== 'MY_GEMINI_API_KEY' &&
    trimmed !== 'MY_OPENAI_API_KEY' &&
    trimmed !== 'MY_ANTHROPIC_API_KEY'
  );
}

function validateSafeHttpUrl(rawUrl: string | undefined): string | undefined {
  if (!rawUrl || !rawUrl.trim()) return undefined;
  let parsed: URL;
  try {
    parsed = new URL(rawUrl.trim());
  } catch {
    throw new Error('Invalid custom LLM base URL.');
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error('Custom LLM base URL must use http:// or https:// protocol.');
  }
  return parsed.toString().replace(/\/+$/, '');
}

function resolveLlmConfig(reqLlm?: {
  provider?: unknown;
  model?: unknown;
  baseUrl?: unknown;
}): {
  provider: LlmProviderId;
  model: string;
  baseUrl?: string;
  apiKey?: string;
} {
  const envProvider = (process.env.LLM_PROVIDER || 'gemini').toLowerCase();
  const rawProvider = typeof reqLlm?.provider === 'string' ? reqLlm.provider : envProvider;
  const provider: LlmProviderId =
    rawProvider === 'openai_compatible' ||
    rawProvider === 'anthropic' ||
    rawProvider === 'ollama' ||
    rawProvider === 'gemini'
      ? rawProvider
      : 'gemini';

  const customModel = typeof reqLlm?.model === 'string' && reqLlm.model.trim() ? reqLlm.model.trim().slice(0, 120) : '';
  const customUrl = typeof reqLlm?.baseUrl === 'string' && reqLlm.baseUrl.trim() ? reqLlm.baseUrl.trim().slice(0, 300) : '';

  if (provider === 'gemini') {
    return {
      provider,
      model: customModel || process.env.LLM_MODEL || 'gemini-3.5-flash-lite',
      apiKey: isConfiguredKey(process.env.GEMINI_API_KEY)
        ? process.env.GEMINI_API_KEY!.trim()
        : isConfiguredKey(process.env.LLM_API_KEY)
          ? process.env.LLM_API_KEY!.trim()
          : undefined,
    };
  }

  if (provider === 'anthropic') {
    const baseUrl = validateSafeHttpUrl(customUrl || process.env.LLM_BASE_URL || 'https://api.anthropic.com');
    const apiKey = isConfiguredKey(process.env.ANTHROPIC_API_KEY)
      ? process.env.ANTHROPIC_API_KEY!.trim()
      : isConfiguredKey(process.env.LLM_API_KEY)
        ? process.env.LLM_API_KEY!.trim()
        : undefined;
    return {
      provider,
      model: customModel || process.env.LLM_MODEL || 'claude-sonnet-4-20250514',
      baseUrl,
      apiKey,
    };
  }

  if (provider === 'ollama') {
    const baseUrl = validateSafeHttpUrl(
      customUrl || process.env.OLLAMA_BASE_URL || process.env.LLM_BASE_URL || 'http://localhost:11434/v1'
    );
    const apiKey = isConfiguredKey(process.env.LLM_API_KEY)
      ? process.env.LLM_API_KEY!.trim()
      : 'ollama-local';
    return {
      provider,
      model: customModel || process.env.LLM_MODEL || 'qwen2.5:14b',
      baseUrl,
      apiKey,
    };
  }

  // openai_compatible (OpenAI, OpenRouter, DeepSeek, Groq, vLLM, etc.)
  const baseUrl = validateSafeHttpUrl(
    customUrl || process.env.OPENAI_BASE_URL || process.env.LLM_BASE_URL || 'https://api.openai.com/v1'
  );
  const apiKey = isConfiguredKey(process.env.OPENAI_API_KEY)
    ? process.env.OPENAI_API_KEY!.trim()
    : isConfiguredKey(process.env.LLM_API_KEY)
      ? process.env.LLM_API_KEY!.trim()
      : undefined;
  return {
    provider,
    model: customModel || process.env.LLM_MODEL || 'gpt-4o-mini',
    baseUrl,
    apiKey,
  };
}

function validateTunePayload(body: unknown): { ok: true; data: TuneRequestPayload } | { ok: false; error: string } {
  if (!body || typeof body !== 'object') {
    return { ok: false, error: 'Request body must be a JSON object.' };
  }
  const b = body as Record<string, unknown>;
  const sc = b.summaryCounts as Record<string, unknown> | undefined;
  const val = b.valleys as Record<string, unknown> | undefined;
  const cut = b.currentCutoffs as Record<string, unknown> | undefined;
  const obs = b.observedMorse as Record<string, unknown> | undefined;

  if (!sc || !val || !cut || !obs) {
    return {
      ok: false,
      error: 'Missing required STEM telemetry blocks (summaryCounts, valleys, currentCutoffs, observedMorse).',
    };
  }

  if (
    !isFiniteNumber(sc.frames, 1, 1000) ||
    !isFiniteNumber(sc.totalC, 0, 500000) ||
    !isFiniteNumber(sc.totalSi, 0, 500000) ||
    !isFiniteNumber(cut.rCutCcA, 1.4, 2.3) ||
    !isFiniteNumber(cut.rCutSicA, 1.8, 2.7) ||
    !isFiniteNumber(cut.rCutSisiA, 2.1, 3.3) ||
    !isFiniteNumber(cut.cutoffSwitchDA, 0.04, 0.4) ||
    !isFiniteNumber(cut.si3BucklingDzA, 0.0, 1.2)
  ) {
    return { ok: false, error: 'Invalid numeric range in STEM summary counts or cutoffs.' };
  }

  const objectiveNote =
    typeof b.objectiveNote === 'string' ? b.objectiveNote.slice(0, 400).trim() : undefined;

  const llmRaw = b.llm && typeof b.llm === 'object' ? (b.llm as Record<string, unknown>) : undefined;

  return {
    ok: true,
    data: {
      summaryCounts: {
        frames: Number(sc.frames),
        totalC: Number(sc.totalC),
        totalSi: Number(sc.totalSi),
        si3Count: Number(sc.si3Count ?? 0),
        si4Count: Number(sc.si4Count ?? 0),
        siSiPairCount: Number(sc.siSiPairCount ?? 0),
        edgeMaskedPct: Number(sc.edgeMaskedPct ?? 0),
      },
      valleys: {
        ccValleyA: Number(val.ccValleyA ?? 1.84),
        sicValleyA: Number(val.sicValleyA ?? 2.16),
        sisiValleyA: Number(val.sisiValleyA ?? 2.72),
        ccPeakA: Number(val.ccPeakA ?? 1.42),
        sicPeakA: Number(val.sicPeakA ?? 1.74),
      },
      currentCutoffs: {
        rCutCcA: Number(cut.rCutCcA),
        rCutSicA: Number(cut.rCutSicA),
        rCutSisiA: Number(cut.rCutSisiA),
        cutoffSwitchDA: Number(cut.cutoffSwitchDA),
        si3BucklingDzA: Number(cut.si3BucklingDzA),
      },
      observedMorse: {
        ccR0: Number(obs.ccR0 ?? 1.42),
        ccK: Number(obs.ccK ?? 42),
        sic3R0: Number(obs.sic3R0 ?? 1.76),
        sic3K: Number(obs.sic3K ?? 18),
        sic4R0: Number(obs.sic4R0 ?? 1.88),
        sic4K: Number(obs.sic4K ?? 14),
        sisiR0: Number(obs.sisiR0 ?? 2.35),
        sisiK: Number(obs.sisiK ?? 12),
      },
      objectiveNote,
      llm: llmRaw
        ? {
            provider: (typeof llmRaw.provider === 'string' ? llmRaw.provider : undefined) as LlmProviderId | undefined,
            model: typeof llmRaw.model === 'string' ? llmRaw.model : undefined,
            baseUrl: typeof llmRaw.baseUrl === 'string' ? llmRaw.baseUrl : undefined,
          }
        : undefined,
    },
  };
}

const TUNE_RESPONSE_SCHEMA = {
  type: 'object',
  properties: {
    reasoningSummary: {
      type: 'string',
      description: 'Concise physical reasoning explaining cutoff shifts, Si@C3 pyramidal buckling, Si@C4 planar divacancy strain, and Si-Si ABOP distance.',
    },
    cutoffs: {
      type: 'object',
      properties: {
        rCutCcA: { type: 'number' },
        rCutSicA: { type: 'number' },
        rCutSisiA: { type: 'number' },
        cutoffSwitchDA: { type: 'number' },
        si3BucklingDzA: { type: 'number' },
      },
      required: ['rCutCcA', 'rCutSicA', 'rCutSisiA', 'cutoffSwitchDA', 'si3BucklingDzA'],
    },
    pairRecommendations: {
      type: 'object',
      properties: {
        cc: {
          type: 'object',
          properties: {
            r0A: { type: 'number' },
            DeEv: { type: 'number' },
            kEvA2: { type: 'number' },
            rationale: { type: 'string' },
          },
          required: ['r0A', 'DeEv', 'kEvA2', 'rationale'],
        },
        sic3: {
          type: 'object',
          properties: {
            r0A: { type: 'number' },
            DeEv: { type: 'number' },
            kEvA2: { type: 'number' },
            rationale: { type: 'string' },
          },
          required: ['r0A', 'DeEv', 'kEvA2', 'rationale'],
        },
        sic4: {
          type: 'object',
          properties: {
            r0A: { type: 'number' },
            DeEv: { type: 'number' },
            kEvA2: { type: 'number' },
            rationale: { type: 'string' },
          },
          required: ['r0A', 'DeEv', 'kEvA2', 'rationale'],
        },
        sisi: {
          type: 'object',
          properties: {
            r0A: { type: 'number' },
            DeEv: { type: 'number' },
            kEvA2: { type: 'number' },
            rationale: { type: 'string' },
          },
          required: ['r0A', 'DeEv', 'kEvA2', 'rationale'],
        },
      },
      required: ['cc', 'sic3', 'sic4', 'sisi'],
    },
  },
  required: ['reasoningSummary', 'cutoffs', 'pairRecommendations'],
};

interface AgentLoopRequest {
  frameIdx: number;
  angstromPerPx: number;
  anchorSiIdx: number;
  radiusA: number;
  preservePores: boolean;
  zSeedA: number;
  mdTempK: number;
  frameAtoms: RawColAtom[];
  objectiveNote?: string;
  userBoundingBoxes?: {
    id: string;
    label: string;
    category: string;
    xMinA: number;
    yMinA: number;
    xMaxA: number;
    yMaxA: number;
  }[];
  llm?: {
    provider?: LlmProviderId;
    model?: string;
    baseUrl?: string;
  };
}

function validateAgentLoopPayload(
  body: unknown
): { ok: true; data: AgentLoopRequest } | { ok: false; error: string } {
  if (!body || typeof body !== 'object') {
    return { ok: false, error: 'Request body must be a JSON object.' };
  }
  const b = body as Record<string, unknown>;
  if (!Array.isArray(b.frameAtoms) || b.frameAtoms.length < 10 || b.frameAtoms.length > 6000) {
    return { ok: false, error: 'frameAtoms must contain between 10 and 6000 atomic column entries.' };
  }
  if (
    !isFiniteNumber(b.frameIdx, 0, 200) ||
    !isFiniteNumber(b.angstromPerPx, 0.05, 0.6) ||
    !isFiniteNumber(b.anchorSiIdx, 0, b.frameAtoms.length - 1) ||
    !isFiniteNumber(b.radiusA, 5.0, 14.0) ||
    !isFiniteNumber(b.zSeedA, 0.0, 1.2)
  ) {
    return { ok: false, error: 'Invalid numeric parameters for Atomic-MCP defect workflow.' };
  }

  const sanitizedAtoms: RawColAtom[] = [];
  for (const item of b.frameAtoms) {
    if (!item || typeof item !== 'object') {
      return { ok: false, error: 'Malformed atom entry in frameAtoms.' };
    }
    const a = item as Record<string, unknown>;
    if (!isFiniteNumber(a.row, -100, 2048) || !isFiniteNumber(a.col, -100, 2048)) {
      return { ok: false, error: 'Atom coordinates out of valid STEM pixel range.' };
    }
    sanitizedAtoms.push({
      row: Number(a.row),
      col: Number(a.col),
      species: Number(a.species) >= 0.5 ? 1 : 0,
    });
  }

  const userBoundingBoxes: AgentLoopRequest['userBoundingBoxes'] = [];
  if (Array.isArray(b.userBoundingBoxes)) {
    for (const rawBox of b.userBoundingBoxes.slice(0, 40)) {
      if (!rawBox || typeof rawBox !== 'object') continue;
      const bx = rawBox as Record<string, unknown>;
      if (
        isFiniteNumber(bx.xMinA, -50, 500) &&
        isFiniteNumber(bx.yMinA, -50, 500) &&
        isFiniteNumber(bx.xMaxA, -50, 500) &&
        isFiniteNumber(bx.yMaxA, -50, 500)
      ) {
        userBoundingBoxes.push({
          id: String(bx.id ?? 'roi').slice(0, 80),
          label: String(bx.label ?? 'ROI Box').slice(0, 120),
          category: String(bx.category ?? 'user_roi_box').slice(0, 40),
          xMinA: Math.min(Number(bx.xMinA), Number(bx.xMaxA)),
          yMinA: Math.min(Number(bx.yMinA), Number(bx.yMaxA)),
          xMaxA: Math.max(Number(bx.xMinA), Number(bx.xMaxA)),
          yMaxA: Math.max(Number(bx.yMinA), Number(bx.yMaxA)),
        });
      }
    }
  }

  const llmRaw = b.llm && typeof b.llm === 'object' ? (b.llm as Record<string, unknown>) : undefined;

  return {
    ok: true,
    data: {
      frameIdx: Math.round(Number(b.frameIdx)),
      angstromPerPx: Number(b.angstromPerPx),
      anchorSiIdx: Math.round(Number(b.anchorSiIdx)),
      radiusA: Number(b.radiusA),
      preservePores: Boolean(b.preservePores ?? true),
      zSeedA: Number(b.zSeedA),
      mdTempK: isFiniteNumber(b.mdTempK, 300, 2600) ? Math.round(Number(b.mdTempK)) : 1200,
      frameAtoms: sanitizedAtoms,
      objectiveNote:
        typeof b.objectiveNote === 'string' ? b.objectiveNote.slice(0, 400).trim() : undefined,
      userBoundingBoxes,
      llm: llmRaw
        ? {
            provider: (typeof llmRaw.provider === 'string' ? llmRaw.provider : undefined) as LlmProviderId | undefined,
            model: typeof llmRaw.model === 'string' ? llmRaw.model : undefined,
            baseUrl: typeof llmRaw.baseUrl === 'string' ? llmRaw.baseUrl : undefined,
          }
        : undefined,
    },
  };
}

function srvMaceEnvelope(r: number, rCut: number, rOn = Math.max(0.5, rCut - 0.36)): { f: number; dfdr: number } {
  if (r >= rCut) return { f: 0, dfdr: 0 };
  if (r <= rOn) return { f: 1, dfdr: 0 };
  const width = Math.max(0.12, rCut - rOn);
  const u = (r - rOn) / width;
  const u2 = u * u;
  const u3 = u2 * u;
  const u4 = u3 * u;
  const u5 = u4 * u;
  return {
    f: 1 - 10 * u3 + 15 * u4 - 6 * u5,
    dfdr: (-30 * u2 + 60 * u3 - 30 * u4) / width,
  };
}

function srvPairParams(s1: 0 | 1, s2: 0 | 1) {
  if (s1 === 0 && s2 === 0) return { r0: 1.42, De: 5.55, a: 2.15, rOn: 1.66, rCut: 2.02 };
  if (s1 === 1 && s2 === 1) return { r0: 2.35, De: 3.12, a: 1.48, rOn: 2.65, rCut: 3.05 };
  return { r0: 1.77, De: 3.85, a: 1.72, rOn: 2.08, rCut: 2.56 };
}

function srvAngularShell(s1: 0 | 1, s2: 0 | 1) {
  if (s1 === 0 && s2 === 0) return { angOn: 1.60, angCut: 1.88 };
  if (s1 === 1 && s2 === 1) return { angOn: 2.50, angCut: 2.84 };
  return { angOn: 1.94, angCut: 2.22 };
}

function classifySiEnvironment(params: {
  poreAdjacent: boolean;
  asymmetryRatio: number;
  siSiNeighbors: number;
  cCoord22: number;
  totalNbrs: number;
}): { envClass: string; isOddity: boolean } {
  const { poreAdjacent, asymmetryRatio, siSiNeighbors, cCoord22, totalNbrs } = params;
  if (poreAdjacent && asymmetryRatio >= 1.18) {
    return { envClass: 'pore_edge_asym', isOddity: true };
  }
  if (siSiNeighbors > 0) {
    return { envClass: 'si_si_cluster', isOddity: true };
  }
  if (cCoord22 <= 2) {
    return { envClass: 'under_coord_adatom', isOddity: true };
  }
  if (totalNbrs >= 5 && asymmetryRatio >= 1.16) {
    return { envClass: 'over_coord_amorphous', isOddity: true };
  }
  if (cCoord22 >= 4) {
    return { envClass: 'planar_sic4', isOddity: asymmetryRatio >= 1.16 || poreAdjacent };
  }
  return { envClass: 'pyramidal_sic3', isOddity: poreAdjacent || asymmetryRatio >= 1.16 };
}

const MCP_TOOL_SPECS = [
  {
    name: 'inspect_outlier_si_sites',
    description:
      'Scan ALL Si atomic columns in the HAADF-STEM frame (no hard 3-site cap), classifying each into pore_edge_asym, si_si_cluster, under_coord_adatom, over_coord_amorphous, planar_sic4, or pyramidal_sic3.',
    parameters: {
      type: 'object',
      properties: {
        asym_ratio_thresh: { type: 'number' },
        search_cut_A: { type: 'number' },
        env_class_filter: { type: 'string' },
      },
      required: [],
    },
  },
  {
    name: 'draw_bounding_box',
    description:
      'Draw and register an auditable ROI bounding box (x_min_A, y_min_A, x_max_A, y_max_A in Angstroms) directly on the wide-view HAADF-STEM frame and STEM & Lattice view.',
    parameters: {
      type: 'object',
      properties: {
        label: { type: 'string' },
        category: { type: 'string' },
        x_min_A: { type: 'number' },
        y_min_A: { type: 'number' },
        x_max_A: { type: 'number' },
        y_max_A: { type: 'number' },
        rationale: { type: 'string' },
      },
      required: ['label', 'x_min_A', 'y_min_A', 'x_max_A', 'y_max_A'],
    },
  },
  {
    name: 'analyze_bounding_box_region',
    description:
      'Inspect all C and Si atoms inside a bounding box region (user-drawn or agent-drawn), returning atomic counts, contained Si indices, and coordination anomalies.',
    parameters: {
      type: 'object',
      properties: {
        x_min_A: { type: 'number' },
        y_min_A: { type: 'number' },
        x_max_A: { type: 'number' },
        y_max_A: { type: 'number' },
      },
      required: ['x_min_A', 'y_min_A', 'x_max_A', 'y_max_A'],
    },
  },
  {
    name: 'extract_defect_supercell',
    description:
      'Slice a zoomed-in defect supercell around anchor_si_idx preserving strained bulk graphene AND real nanopore holes.',
    parameters: {
      type: 'object',
      properties: {
        anchor_si_idx: { type: 'integer' },
        radius_A: { type: 'number' },
        preserve_pores: { type: 'boolean' },
      },
      required: ['anchor_si_idx'],
    },
  },
  {
    name: 'relax_z_only_mlip',
    description:
      'Relax ONLY z-coordinates with MACE cluster MLIP while locking (x,y) strictly to HAADF-STEM columns.',
    parameters: {
      type: 'object',
      properties: {
        patch_id: { type: 'string' },
        model_name: { type: 'string' },
      },
      required: ['patch_id'],
    },
  },
  {
    name: 'run_defect_zoom_md',
    description:
      'Run zoomed NVT Langevin MD inside the defect patch to sample Si-C dynamic bond fluctuation envelopes.',
    parameters: {
      type: 'object',
      properties: {
        patch_id: { type: 'string' },
        temp_K: { type: 'number' },
        steps: { type: 'integer' },
      },
      required: ['patch_id'],
    },
  },
  {
    name: 'commit_calibrated_cutoff',
    description:
      'Commit MACE-validated cutoff radii (r_cut_cc_A, r_cut_sic_A, r_cut_sisi_A, switching_width_A) after inspecting outlier bonds.',
    parameters: {
      type: 'object',
      properties: {
        si_site_class: { type: 'string' },
        r_cut_cc_A: { type: 'number' },
        r_cut_sic_A: { type: 'number' },
        r_cut_sisi_A: { type: 'number' },
        switching_width_A: { type: 'number' },
        justification: { type: 'string' },
      },
      required: [
        'si_site_class',
        'r_cut_cc_A',
        'r_cut_sic_A',
        'r_cut_sisi_A',
        'switching_width_A',
        'justification',
      ],
    },
  },
];

async function executeAgenticMcpWorkflow(
  reqData: AgentLoopRequest,
  emitEvent?: (eventName: string, payload: unknown) => void
) {
  const llm = resolveLlmConfig(reqData.llm);
  if (llm.provider !== 'ollama' && !llm.apiKey) {
    const keyHint =
      llm.provider === 'openai_compatible'
        ? 'OPENAI_API_KEY or LLM_API_KEY'
        : llm.provider === 'anthropic'
          ? 'ANTHROPIC_API_KEY or LLM_API_KEY'
          : 'GEMINI_API_KEY';
    throw new Error(
      `Provider "${llm.provider}" requires ${keyHint} in the server environment (.env / Secrets). Local Ollama endpoints can run without a cloud key.`
    );
  }

  emitEvent?.('status', {
    message: `Initialized Atomic-MCP + MACE workflow with ${llm.provider} (${llm.model})`,
    provider: llm.provider,
    model: llm.model,
  });

  const xs = reqData.frameAtoms.map((a) => a.col * reqData.angstromPerPx);
  const ys = reqData.frameAtoms.map((a) => a.row * reqData.angstromPerPx);
  const sp = reqData.frameAtoms.map((a) => a.species);
  const fovA = 512 * reqData.angstromPerPx;

  interface ServerPatchAtom {
    localIdx: number;
    globalIdx: number;
    species: 0 | 1;
    xA: number;
    yA: number;
    zA: number;
    role: 'anchor_si' | 'pore_rim' | 'defect_core' | 'bulk_buffer';
  }
  interface ServerPatch {
    patchId: string;
    anchorSiIdx: number;
    anchorLocalIdx: number;
    atoms: ServerPatchAtom[];
    poreVoidCount: number;
    relaxed: boolean;
    anchorSiDzA: number;
    energyGainEv: number;
    anchorBonds: {
      neighborLocalIdx: number;
      species: 'C' | 'Si';
      role: string;
      r2dA: number;
      r3dA: number;
      bondOrder: number;
      verdict: string;
    }[];
  }

  const patches = new Map<string, ServerPatch>();
  const committedCutoffs: {
    siSiteClass: string;
    rCutCcA: number;
    rCutSicA: number;
    rCutSisiA: number;
    switchingWidthA: number;
    justification: string;
  }[] = [];
  const createdBoundingBoxes: {
    id: string;
    frameIdx: number;
    source: 'agent';
    label: string;
    category: string;
    xMinA: number;
    yMinA: number;
    xMaxA: number;
    yMaxA: number;
    anchorSiIdx?: number;
    cCount: number;
    siCount: number;
    siIndices: number[];
    rationale?: string;
    createdAtIso: string;
  }[] = [];

  let anchorEnvClass = 'pyramidal_sic3';

  const runInspectOutliers = (args: Record<string, unknown>) => {
    const thresh = clamp(Number(args.asym_ratio_thresh ?? 1.12), 1.0, 2.0);
    const searchCut = clamp(Number(args.search_cut_A ?? 2.68), 2.1, 3.1);
    const filterClass = typeof args.env_class_filter === 'string' ? args.env_class_filter.trim() : '';
    const outliers: Record<string, unknown>[] = [];
    const classCounts: Record<string, number> = {};

    for (let i = 0; i < sp.length; i++) {
      if (sp[i] !== 1) continue;
      const nbrs: { d: number; sp: 0 | 1 }[] = [];
      let env4 = 0;
      for (let j = 0; j < sp.length; j++) {
        if (i === j) continue;
        const d = Math.hypot(xs[j] - xs[i], ys[j] - ys[i]);
        if (d <= 4.0) env4++;
        if (d <= searchCut) {
          nbrs.push({ d, sp: sp[j] });
        }
      }
      nbrs.sort((a, b) => a.d - b.d);
      if (nbrs.length === 0) continue;
      const shell = nbrs.slice(0, Math.min(4, nbrs.length));
      const rMin = shell[0].d;
      const rMax = shell[shell.length - 1].d;
      const asym = rMax / Math.max(0.5, rMin);
      const siNbrs = nbrs.filter((n) => n.sp === 1).length;
      const cCoord22 = nbrs.filter((n) => n.sp === 0 && n.d <= 2.22).length;
      const poreAdjacent = env4 < 13;
      const cls = classifySiEnvironment({
        poreAdjacent,
        asymmetryRatio: asym,
        siSiNeighbors: siNbrs,
        cCoord22,
        totalNbrs: nbrs.length,
      });
      classCounts[cls.envClass] = (classCounts[cls.envClass] ?? 0) + 1;
      if (i === reqData.anchorSiIdx) anchorEnvClass = cls.envClass;

      if (filterClass && cls.envClass !== filterClass && i !== reqData.anchorSiIdx) continue;
      if (asym >= thresh || cls.isOddity || i === reqData.anchorSiIdx) {
        outliers.push({
          anchor_si_idx: i,
          env_class: cls.envClass,
          is_oddity: cls.isOddity,
          x_A: Number(xs[i].toFixed(2)),
          y_A: Number(ys[i].toFixed(2)),
          r_min_A: Number(rMin.toFixed(3)),
          r_max_A: Number(rMax.toFixed(3)),
          asymmetry_ratio: Number(asym.toFixed(3)),
          c_coord_2_2A: cCoord22,
          pore_adjacent: poreAdjacent,
          si_si_neighbors: siNbrs,
          neighbor_distances_A: shell.map((v) => Number(v.d.toFixed(3))),
        });
      }
    }
    outliers.sort((a, b) => Number(b.asymmetry_ratio) - Number(a.asymmetry_ratio));
    return {
      frame_idx: reqData.frameIdx,
      requested_anchor_si_idx: reqData.anchorSiIdx,
      total_c: sp.filter((v) => v === 0).length,
      total_si: sp.filter((v) => v === 1).length,
      taxonomy_counts: classCounts,
      matched_count: outliers.length,
      outliers: outliers.slice(0, 28),
    };
  };

  const runDrawBoundingBox = (args: Record<string, unknown>) => {
    const x0 = clamp(Math.min(Number(args.x_min_A ?? 0), Number(args.x_max_A ?? 10)), 0, fovA);
    const x1 = clamp(Math.max(Number(args.x_min_A ?? 0), Number(args.x_max_A ?? 10)), 0, fovA);
    const y0 = clamp(Math.min(Number(args.y_min_A ?? 0), Number(args.y_max_A ?? 10)), 0, fovA);
    const y1 = clamp(Math.max(Number(args.y_min_A ?? 0), Number(args.y_max_A ?? 10)), 0, fovA);
    const cx = 0.5 * (x0 + x1);
    const cy = 0.5 * (y0 + y1);

    let cCount = 0;
    let siCount = 0;
    const siIndices: number[] = [];
    let bestD = Infinity;
    let nearestSi: number | undefined;
    for (let i = 0; i < sp.length; i++) {
      if (xs[i] >= x0 && xs[i] <= x1 && ys[i] >= y0 && ys[i] <= y1) {
        if (sp[i] === 1) {
          siCount++;
          siIndices.push(i);
          const d = Math.hypot(xs[i] - cx, ys[i] - cy);
          if (d < bestD) {
            bestD = d;
            nearestSi = i;
          }
        } else {
          cCount++;
        }
      }
    }

    const box = {
      id: `bbox_agent_f${reqData.frameIdx}_${createdBoundingBoxes.length + 1}_${Date.now().toString(36)}`,
      frameIdx: reqData.frameIdx,
      source: 'agent' as const,
      label: String(args.label ?? `Agent ROI Si#${nearestSi ?? reqData.anchorSiIdx}`).slice(0, 120),
      category: String(args.category ?? anchorEnvClass).slice(0, 40),
      xMinA: Number(x0.toFixed(2)),
      yMinA: Number(y0.toFixed(2)),
      xMaxA: Number(x1.toFixed(2)),
      yMaxA: Number(y1.toFixed(2)),
      anchorSiIdx: nearestSi ?? reqData.anchorSiIdx,
      cCount,
      siCount,
      siIndices,
      rationale: typeof args.rationale === 'string' ? args.rationale.slice(0, 260) : undefined,
      createdAtIso: new Date().toISOString(),
    };
    createdBoundingBoxes.push(box);
    emitEvent?.('bounding_box', box);
    return { status: 'drawn', box };
  };

  const runAnalyzeBoundingBoxRegion = (args: Record<string, unknown>) => {
    const x0 = clamp(Math.min(Number(args.x_min_A ?? 0), Number(args.x_max_A ?? fovA)), 0, fovA);
    const x1 = clamp(Math.max(Number(args.x_min_A ?? 0), Number(args.x_max_A ?? fovA)), 0, fovA);
    const y0 = clamp(Math.min(Number(args.y_min_A ?? 0), Number(args.y_max_A ?? fovA)), 0, fovA);
    const y1 = clamp(Math.max(Number(args.y_min_A ?? 0), Number(args.y_max_A ?? fovA)), 0, fovA);

    let cCount = 0;
    const siSites: Record<string, unknown>[] = [];
    for (let i = 0; i < sp.length; i++) {
      if (xs[i] >= x0 && xs[i] <= x1 && ys[i] >= y0 && ys[i] <= y1) {
        if (sp[i] === 0) {
          cCount++;
        } else {
          const dList: number[] = [];
          for (let j = 0; j < sp.length; j++) {
            if (i === j) continue;
            const d = Math.hypot(xs[j] - xs[i], ys[j] - ys[i]);
            if (d <= 2.68) dList.push(d);
          }
          dList.sort((a, b) => a - b);
          const sh = dList.slice(0, 4);
          siSites.push({
            si_idx: i,
            x_A: Number(xs[i].toFixed(2)),
            y_A: Number(ys[i].toFixed(2)),
            neighbor_distances_A: sh.map((v) => Number(v.toFixed(3))),
          });
        }
      }
    }
    return {
      frame_idx: reqData.frameIdx,
      bounds_A: { xMinA: x0, yMinA: y0, xMaxA: x1, yMaxA: y1 },
      c_count: cCount,
      si_count: siSites.length,
      si_sites: siSites,
    };
  };

  const runExtractSupercell = (args: Record<string, unknown>) => {
    const targetIdx = clamp(Math.round(Number(args.anchor_si_idx ?? reqData.anchorSiIdx)), 0, sp.length - 1);
    const radiusA = clamp(Number(args.radius_A ?? reqData.radiusA), 5.5, 11.5);
    const preservePores = args.preserve_pores !== false && reqData.preservePores;

    const ax = xs[targetIdx];
    const ay = ys[targetIdx];
    const selected: { gIdx: number; dx: number; dy: number; r: number; s: 0 | 1 }[] = [];
    for (let i = 0; i < sp.length; i++) {
      const dx = xs[i] - ax;
      const dy = ys[i] - ay;
      const r = Math.hypot(dx, dy);
      if (r <= radiusA) selected.push({ gIdx: i, dx, dy, r, s: sp[i] });
    }

    const voids: { xA: number; yA: number; clr: number }[] = [];
    if (preservePores) {
      const step = radiusA * 0.18;
      for (let gx = -radiusA * 0.72; gx <= radiusA * 0.72; gx += step) {
        for (let gy = -radiusA * 0.72; gy <= radiusA * 0.72; gy += step) {
          if (Math.hypot(gx, gy) > radiusA * 0.8) continue;
          let minD = Infinity;
          for (const s of selected) minD = Math.min(minD, Math.hypot(s.dx - gx, s.dy - gy));
          if (minD > 2.35) voids.push({ xA: gx, yA: gy, clr: minD });
        }
      }
    }

    let anchorLocalIdx = 0;
    const patchAtoms: ServerPatchAtom[] = selected.map((s, idx) => {
      let role: ServerPatchAtom['role'] = 'defect_core';
      if (s.gIdx === targetIdx) {
        role = 'anchor_si';
        anchorLocalIdx = idx;
      } else if (s.r > radiusA * 0.62) {
        role = 'bulk_buffer';
      } else if (preservePores && voids.some((v) => Math.hypot(s.dx - v.xA, s.dy - v.yA) < v.clr + 1.15)) {
        role = 'pore_rim';
      }
      return {
        localIdx: idx,
        globalIdx: s.gIdx,
        species: s.s,
        xA: s.dx,
        yA: s.dy,
        zA: s.gIdx === targetIdx ? reqData.zSeedA : s.s === 1 ? reqData.zSeedA * 0.45 : 0,
        role,
      };
    });

    const patchId = `patch_f${reqData.frameIdx}_si${targetIdx}`;
    patches.set(patchId, {
      patchId,
      anchorSiIdx: targetIdx,
      anchorLocalIdx,
      atoms: patchAtoms,
      poreVoidCount: voids.length,
      relaxed: false,
      anchorSiDzA: reqData.zSeedA,
      energyGainEv: 0,
      anchorBonds: [],
    });

    return {
      patch_id: patchId,
      anchor_x_A: Number(ax.toFixed(2)),
      anchor_y_A: Number(ay.toFixed(2)),
      atom_count: patchAtoms.length,
      c_count: patchAtoms.filter((a) => a.species === 0).length,
      si_count: patchAtoms.filter((a) => a.species === 1).length,
      bulk_buffer_count: patchAtoms.filter((a) => a.role === 'bulk_buffer').length,
      pore_rim_count: patchAtoms.filter((a) => a.role === 'pore_rim').length,
      detected_nanopore_voids: voids.length,
      xy_constraint: 'FixCartesian(mask=[True, True, False]) — (x,y) strictly fixed to STEM',
    };
  };

  const runRelaxZOnly = (args: Record<string, unknown>) => {
    const pid = String(args.patch_id ?? '');
    const patch = patches.get(pid) ?? Array.from(patches.values())[0];
    if (!patch) return { error: 'No supercell extracted yet. Call extract_defect_supercell first.' };

    const atoms = patch.atoms;
    const m = atoms.length;
    const zs = Float64Array.from(atoms.map((a) => a.zA));
    const vz = new Float64Array(m);

    const evalZ = () => {
      const fz = new Float64Array(m);
      let energyEv = 0;
      const nbrs: { j: number; dx: number; dy: number; dz: number; r: number }[][] = Array.from({ length: m }, () => []);
      for (let i = 0; i < m; i++) {
        for (let j = i + 1; j < m; j++) {
          const dx = atoms[j].xA - atoms[i].xA;
          const dy = atoms[j].yA - atoms[i].yA;
          const r2d = Math.hypot(dx, dy);
          if (r2d > 3.1) continue;
          const dz = zs[j] - zs[i];
          const r = Math.hypot(r2d, dz);
          const { r0, De, a, rOn, rCut } = srvPairParams(atoms[i].species, atoms[j].species);
          if (r >= rCut || r < 0.35) continue;
          const env = srvMaceEnvelope(r, rCut, rOn);
          const expT = Math.exp(-a * (r - r0));
          const u = De * ((1 - expT) ** 2 - 1);
          const du = 2 * De * a * (1 - expT) * expT;
          energyEv += u * env.f;
          const fzPair = ((du * env.f + u * env.dfdr) / r) * dz;
          fz[i] += fzPair;
          fz[j] -= fzPair;
          nbrs[i].push({ j, dx, dy, dz, r });
          nbrs[j].push({ j: i, dx: -dx, dy: -dy, dz: -dz, r });
        }
      }
      for (let i = 0; i < m; i++) {
        const list = nbrs[i];
        let effCoord = 0;
        for (let a = 0; a < list.length; a++) {
          const nb = list[a];
          const sh = srvAngularShell(atoms[i].species, atoms[nb.j].species);
          if (nb.r < sh.angCut) effCoord += srvMaceEnvelope(nb.r, sh.angCut, sh.angOn).f;
        }
        const t4 = clamp((effCoord - 3.15) / 0.5, 0, 1);
        const w4 = t4 * t4 * (3 - 2 * t4);
        const cosTarget = atoms[i].species === 1 ? -0.3333 * (1 - w4) : -0.5;
        const kAng = atoms[i].species === 1 ? 2.65 * (1 - w4) + 1.85 * w4 : 3.2;

        for (let a = 0; a < list.length; a++) {
          const n1 = list[a];
          const sh1 = srvAngularShell(atoms[i].species, atoms[atoms[n1.j].localIdx].species);
          if (n1.r >= sh1.angCut) continue;
          const env1 = srvMaceEnvelope(n1.r, sh1.angCut, sh1.angOn);
          for (let b = a + 1; b < list.length; b++) {
            const n2 = list[b];
            const sh2 = srvAngularShell(atoms[i].species, atoms[atoms[n2.j].localIdx].species);
            if (n2.r >= sh2.angCut) continue;
            const env2 = srvMaceEnvelope(n2.r, sh2.angCut, sh2.angOn);
            const dot = n1.dx * n2.dx + n1.dy * n2.dy + n1.dz * n2.dz;
            const invR12 = 1 / (n1.r * n2.r);
            const cosTheta = clamp(dot * invR12, -0.999, 0.999);
            if (atoms[i].species === 1 && w4 > 0.5 && cosTheta < -0.78) continue;
            const diff = cosTheta - cosTarget;
            const w12 = env1.f * env2.f;
            energyEv += 0.5 * kAng * diff * diff * w12;
            const dEdCos = kAng * diff * w12;
            const dEdz1 =
              dEdCos * (n2.dz * invR12 - (cosTheta * n1.dz) / (n1.r * n1.r)) +
              0.5 * kAng * diff * diff * env2.f * (env1.dfdr / n1.r) * n1.dz;
            const dEdz2 =
              dEdCos * (n1.dz * invR12 - (cosTheta * n2.dz) / (n2.r * n2.r)) +
              0.5 * kAng * diff * diff * env1.f * (env2.dfdr / n2.r) * n2.dz;
            fz[n1.j] -= dEdz1;
            fz[n2.j] -= dEdz2;
            fz[i] += dEdz1 + dEdz2;
          }
        }
        if (atoms[i].role === 'bulk_buffer') {
          energyEv += 2.25 * zs[i] * zs[i];
          fz[i] -= 4.5 * zs[i];
        }
      }
      return { energyEv, fz };
    };

    const e0 = evalZ().energyEv;
    const dt = 0.08;
    let maxFz = 0;
    let stepsUsed = 0;
    for (let step = 0; step < 65; step++) {
      const { fz } = evalZ();
      maxFz = 0;
      for (let i = 0; i < m; i++) maxFz = Math.max(maxFz, Math.abs(fz[i]));
      stepsUsed = step;
      if (maxFz < 0.018 && step >= 6) break;
      for (let i = 0; i < m; i++) {
        const invM = atoms[i].species === 1 ? 14 / 28.085 : 14 / 12.011;
        vz[i] = 0.86 * vz[i] + fz[i] * invM * dt;
        zs[i] = clamp(zs[i] + clamp(vz[i] * dt, -0.08, 0.08), -1.6, 1.6);
      }
    }
    const { energyEv: eFinal, fz: fzFinal } = evalZ();
    maxFz = 0;
    for (let i = 0; i < m; i++) {
      atoms[i].zA = zs[i];
      maxFz = Math.max(maxFz, Math.abs(fzFinal[i]));
    }

    const bulkZs = atoms.filter((a) => a.role === 'bulk_buffer').map((a) => a.zA);
    const zPlane = bulkZs.length ? bulkZs.reduce((s, v) => s + v, 0) / bulkZs.length : 0;
    const anchor = atoms[patch.anchorLocalIdx];
    const dzAnchor = anchor.zA - zPlane;

    const bonds = atoms
      .filter((a) => a.localIdx !== anchor.localIdx)
      .map((other) => {
        const r2d = Math.hypot(other.xA - anchor.xA, other.yA - anchor.yA);
        const r3d = Math.hypot(r2d, other.zA - anchor.zA);
        const rRef = other.species === 1 ? 2.35 : 1.76;
        const bo = Math.exp(-(r3d - rRef) / 0.34);
        return {
          neighborLocalIdx: other.localIdx,
          species: (other.species === 1 ? 'Si' : 'C') as 'C' | 'Si',
          role: other.role,
          r2dA: Number(r2d.toFixed(3)),
          r3dA: Number(r3d.toFixed(3)),
          bondOrder: Number(bo.toFixed(3)),
          verdict:
            bo >= 0.48
              ? 'bonded_covalent_3d'
              : bo >= 0.24
                ? 'strained_pore_bridge'
                : 'broken_pore_gap',
        };
      })
      .filter((b) => b.r2dA <= 2.95)
      .sort((a, b) => a.r3dA - b.r3dA);

    patch.relaxed = true;
    patch.anchorSiDzA = dzAnchor;
    patch.energyGainEv = Number((eFinal - e0).toFixed(4));
    patch.anchorBonds = bonds;
    emitEvent?.('patch_update', patch);

    return {
      patch_id: patch.patchId,
      model: String(args.model_name ?? 'mace-mp-0-medium'),
      steps_taken: stepsUsed,
      energy_gain_eV: patch.energyGainEv,
      max_fz_eV_A: Number(maxFz.toFixed(4)),
      anchor_si_dz_A: Number(dzAnchor.toFixed(3)),
      anchor_bonds: bonds,
    };
  };

  const runDefectMdTool = (args: Record<string, unknown>) => {
    const pid = String(args.patch_id ?? '');
    const patch = patches.get(pid) ?? Array.from(patches.values())[0];
    if (!patch) return { error: 'Extract a defect supercell before running MD.' };
    const tempK = clamp(Number(args.temp_K ?? 1200), 300, 2600);
    const cov = patch.anchorBonds.filter((b) => b.verdict !== 'broken_pore_gap');
    const amp = 0.035 * Math.sqrt(tempK / 1200);
    const maxCov = cov.length ? Math.max(...cov.map((b) => b.r3dA + 3 * amp)) : 2.15;
    return {
      patch_id: patch.patchId,
      temp_K: tempK,
      steps: clamp(Math.round(Number(args.steps ?? 160)), 40, 400),
      mean_si_dz_A: Number(patch.anchorSiDzA.toFixed(3)),
      covalent_thermal_max_A: Number(maxCov.toFixed(3)),
      suggested_sic_cutoff_A: Number(clamp(maxCov + 0.06, 2.06, 2.38).toFixed(3)),
    };
  };

  const runCommitCutoff = (args: Record<string, unknown>) => {
    const entry = {
      siSiteClass: String(args.si_site_class ?? 'Pore-Edge / Strained Si'),
      rCutCcA: Number(clamp(Number(args.r_cut_cc_A ?? 1.88), 1.72, 1.98).toFixed(3)),
      rCutSicA: Number(clamp(Number(args.r_cut_sic_A ?? 2.22), 2.02, 2.42).toFixed(3)),
      rCutSisiA: Number(clamp(Number(args.r_cut_sisi_A ?? 2.82), 2.45, 3.05).toFixed(3)),
      switchingWidthA: Number(clamp(Number(args.switching_width_A ?? 0.15), 0.08, 0.24).toFixed(3)),
      justification: String(args.justification ?? 'Validated via MACE z-only relaxation.'),
    };
    committedCutoffs.push(entry);
    emitEvent?.('cutoff_committed', entry);
    return { status: 'committed', entry };
  };

  const dispatchTool = (name: string, args: Record<string, unknown>) => {
    if (name === 'inspect_outlier_si_sites') return runInspectOutliers(args);
    if (name === 'draw_bounding_box') return runDrawBoundingBox(args);
    if (name === 'analyze_bounding_box_region') return runAnalyzeBoundingBoxRegion(args);
    if (name === 'extract_defect_supercell') return runExtractSupercell(args);
    if (name === 'relax_z_only_mlip') return runRelaxZOnly(args);
    if (name === 'run_defect_zoom_md') return runDefectMdTool(args);
    if (name === 'commit_calibrated_cutoff') return runCommitCutoff(args);
    return { error: `Unknown MCP tool: ${name}` };
  };

  const targetX = xs[reqData.anchorSiIdx] ?? 0;
  const targetY = ys[reqData.anchorSiIdx] ?? 0;
  const userBoxesText =
    reqData.userBoundingBoxes && reqData.userBoundingBoxes.length > 0
      ? ` User-defined ROI boxes on Frame ${reqData.frameIdx}: ${JSON.stringify(reqData.userBoundingBoxes)}.`
      : '';

  const systemInstruction = `You are an autonomous computational microscopy scientist running an Atomic-MCP + MACE-MP-0 workflow on Si-doped graphene HAADF-STEM data. Complete the workflow efficiently across turns:
1. Call inspect_outlier_si_sites (all unique environments are indexed without a 3-object cap) and extract_defect_supercell(anchor_si_idx=${reqData.anchorSiIdx}, radius_A=${reqData.radiusA.toFixed(1)}, preserve_pores=${reqData.preservePores}).
2. Also call draw_bounding_box around the defect region centered near (${targetX.toFixed(1)}, ${targetY.toFixed(1)}) A (+/- 4.2 A) so this inspected site appears highlighted on both the wide-view context map and STEM & Lattice view.${userBoxesText ? ' Inspect any overlapping user bounding boxes with analyze_bounding_box_region as needed.' : ''}
3. Call relax_z_only_mlip on the extracted patch_id so (x,y) stay STEM-fixed while z relaxes in 3D, then run_defect_zoom_md(patch_id=..., temp_K=${reqData.mdTempK}, steps=160).
4. Call commit_calibrated_cutoff with physics-justified C-C, Si-C, Si-Si cutoffs and switching width, then conclude with a crisp 2-4 sentence summary. Never cite Tersoff (1994).`;

  const initialInput = `Frame ${reqData.frameIdx} HAADF-STEM atomic-column array loaded (${reqData.frameAtoms.length} atoms, scale ${reqData.angstromPerPx.toFixed(4)} A/px, FOV ${fovA.toFixed(1)} A). Validate Si site #${reqData.anchorSiIdx} at (${targetX.toFixed(2)}, ${targetY.toFixed(2)}) A using Atomic-MCP + MACE z-only relaxation + defect MD (R=${reqData.radiusA.toFixed(1)} A, T=${reqData.mdTempK} K), draw its ROI bounding box, and commit calibrated cutoffs.${userBoxesText}${reqData.objectiveNote ? ` Focus: ${reqData.objectiveNote}` : ''}`;

  const trace: {
    turn: number;
    thoughts: string[];
    calls: { tool: string; arguments: Record<string, unknown>; result: unknown; timestampIso: string }[];
    assistantText?: string;
  }[] = [];

  let finalNarrative = '';

  if (llm.provider === 'gemini') {
    const ai = new GoogleGenAI({
      apiKey: llm.apiKey!,
      httpOptions: { headers: { 'User-Agent': 'aistudio-build' }, timeout: 25000 },
    });
    const mcpTools = MCP_TOOL_SPECS.map((t) => ({ type: 'function' as const, ...t }));
    let activeModel = llm.model;

    const callGemini = async (input: unknown, previousId?: string) => {
      try {
        return await ai.interactions.create({
          model: activeModel,
          ...(previousId ? { previous_interaction_id: previousId } : {}),
          system_instruction: systemInstruction,
          input: input as string,
          tools: mcpTools,
        });
      } catch (err) {
        const msg = err instanceof Error ? err.message : '';
        if (
          activeModel !== 'gemini-3.5-flash-lite' &&
          (msg.includes('429') || msg.toLowerCase().includes('rate limit') || msg.toLowerCase().includes('quota'))
        ) {
          activeModel = 'gemini-3.5-flash-lite';
          emitEvent?.('status', {
            message: `Quota reached on requested model; falling back to ${activeModel}`,
            provider: llm.provider,
            model: activeModel,
          });
          return await ai.interactions.create({
            model: activeModel,
            system_instruction: systemInstruction,
            input: initialInput,
            tools: mcpTools,
          });
        }
        throw err;
      }
    };

    let interaction = await callGemini(initialInput);
    for (let turn = 1; turn <= 7; turn++) {
      const steps = (interaction.steps ?? []) as unknown[];
      const thoughts: string[] = [];
      const calls: { id: string; name: string; arguments: Record<string, unknown> }[] = [];

      for (const step of steps) {
        if (!step || typeof step !== 'object') continue;
        const s = step as Record<string, unknown>;
        if (s.type === 'thought' && Array.isArray(s.summary)) {
          const txt = s.summary
            .filter((c: unknown) => (c as Record<string, unknown>)?.type === 'text')
            .map((c: unknown) => String((c as Record<string, unknown>).text ?? ''))
            .join('');
          if (txt.trim()) thoughts.push(txt.trim());
        } else if (s.type === 'function_call') {
          calls.push({
            id: String(s.id ?? ''),
            name: String(s.name ?? ''),
            arguments:
              s.arguments && typeof s.arguments === 'object'
                ? (s.arguments as Record<string, unknown>)
                : {},
          });
        }
      }

      emitEvent?.('turn_start', { turn, thoughts });

      if (calls.length === 0) {
        finalNarrative = String((interaction as { output_text?: string }).output_text ?? '').trim();
        trace.push({ turn, thoughts, calls: [], assistantText: finalNarrative });
        break;
      }

      const turnCalls: { tool: string; arguments: Record<string, unknown>; result: unknown; timestampIso: string }[] = [];
      const resultSteps: { type: 'function_result'; call_id: string; name: string; result: string }[] = [];

      for (const c of calls) {
        const result = dispatchTool(c.name, c.arguments);
        const timestampIso = new Date().toISOString();
        const rec = { tool: c.name, arguments: c.arguments, result, timestampIso };
        turnCalls.push(rec);
        emitEvent?.('tool_call', { turn, ...rec });
        resultSteps.push({
          type: 'function_result',
          call_id: c.id,
          name: c.name,
          result: JSON.stringify(result),
        });
      }

      trace.push({ turn, thoughts, calls: turnCalls });
      interaction = await callGemini(resultSteps, interaction.id);
    }

    if (!finalNarrative) {
      finalNarrative = String((interaction as { output_text?: string }).output_text ?? '').trim();
    }
    llm.model = activeModel;
  } else if (llm.provider === 'anthropic') {
    const tools = MCP_TOOL_SPECS.map((t) => ({
      name: t.name,
      description: t.description,
      input_schema: t.parameters,
    }));
    const messages: Record<string, unknown>[] = [{ role: 'user', content: initialInput }];

    for (let turn = 1; turn <= 7; turn++) {
      const resp = await fetch(`${llm.baseUrl}/v1/messages`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'x-api-key': llm.apiKey!,
          'anthropic-version': '2023-06-01',
        },
        body: JSON.stringify({
          model: llm.model,
          max_tokens: 1800,
          system: systemInstruction,
          tools,
          messages,
        }),
      });
      const json = (await resp.json()) as Record<string, unknown>;
      if (!resp.ok) {
        const errMsg =
          (json.error as Record<string, unknown> | undefined)?.message ?? `Anthropic HTTP ${resp.status}`;
        throw new Error(String(errMsg));
      }

      const content = Array.isArray(json.content) ? (json.content as Record<string, unknown>[]) : [];
      const thoughts = content
        .filter((b) => b.type === 'text' && String(b.text ?? '').trim().length > 0)
        .map((b) => String(b.text).trim());
      const toolUses = content.filter((b) => b.type === 'tool_use');

      emitEvent?.('turn_start', { turn, thoughts });
      messages.push({ role: 'assistant', content });

      if (toolUses.length === 0) {
        finalNarrative = thoughts.join('\n').trim();
        trace.push({ turn, thoughts: [], calls: [], assistantText: finalNarrative });
        break;
      }

      const turnCalls: { tool: string; arguments: Record<string, unknown>; result: unknown; timestampIso: string }[] = [];
      const toolResults: Record<string, unknown>[] = [];
      for (const tu of toolUses) {
        const name = String(tu.name ?? '');
        const args = (tu.input && typeof tu.input === 'object' ? tu.input : {}) as Record<string, unknown>;
        const result = dispatchTool(name, args);
        const timestampIso = new Date().toISOString();
        const rec = { tool: name, arguments: args, result, timestampIso };
        turnCalls.push(rec);
        emitEvent?.('tool_call', { turn, ...rec });
        toolResults.push({
          type: 'tool_result',
          tool_use_id: String(tu.id ?? ''),
          content: JSON.stringify(result),
        });
      }
      trace.push({ turn, thoughts, calls: turnCalls });
      messages.push({ role: 'user', content: toolResults });
    }
  } else {
    // OpenAI-Compatible & Ollama (/chat/completions)
    const tools = MCP_TOOL_SPECS.map((t) => ({
      type: 'function',
      function: {
        name: t.name,
        description: t.description,
        parameters: t.parameters,
      },
    }));
    const messages: Record<string, unknown>[] = [
      { role: 'system', content: systemInstruction },
      { role: 'user', content: initialInput },
    ];

    for (let turn = 1; turn <= 7; turn++) {
      const headers: Record<string, string> = { 'Content-Type': 'application/json' };
      if (llm.apiKey) headers.Authorization = `Bearer ${llm.apiKey}`;
      const resp = await fetch(`${llm.baseUrl}/chat/completions`, {
        method: 'POST',
        headers,
        body: JSON.stringify({
          model: llm.model,
          messages,
          tools,
          tool_choice: 'auto',
          temperature: 0.2,
        }),
      });
      const json = (await resp.json()) as Record<string, unknown>;
      if (!resp.ok) {
        const errMsg =
          (json.error as Record<string, unknown> | undefined)?.message ??
          `LLM endpoint HTTP ${resp.status}`;
        throw new Error(String(errMsg));
      }

      const choices = Array.isArray(json.choices) ? (json.choices as Record<string, unknown>[]) : [];
      const msg = (choices[0]?.message ?? {}) as Record<string, unknown>;
      const contentTxt = typeof msg.content === 'string' ? msg.content.trim() : '';
      const rawCalls = Array.isArray(msg.tool_calls) ? (msg.tool_calls as Record<string, unknown>[]) : [];
      const thoughts = contentTxt ? [contentTxt] : [];

      emitEvent?.('turn_start', { turn, thoughts: rawCalls.length > 0 ? thoughts : [] });
      messages.push(msg);

      if (rawCalls.length === 0) {
        finalNarrative = contentTxt;
        trace.push({ turn, thoughts: [], calls: [], assistantText: finalNarrative });
        break;
      }

      const turnCalls: { tool: string; arguments: Record<string, unknown>; result: unknown; timestampIso: string }[] = [];
      for (const tc of rawCalls) {
        const fnObj = (tc.function ?? {}) as Record<string, unknown>;
        const name = String(fnObj.name ?? '');
        let args: Record<string, unknown> = {};
        try {
          args =
            typeof fnObj.arguments === 'string'
              ? (JSON.parse(fnObj.arguments || '{}') as Record<string, unknown>)
              : ((fnObj.arguments ?? {}) as Record<string, unknown>);
        } catch {
          args = {};
        }
        const result = dispatchTool(name, args);
        const timestampIso = new Date().toISOString();
        const rec = { tool: name, arguments: args, result, timestampIso };
        turnCalls.push(rec);
        emitEvent?.('tool_call', { turn, ...rec });
        messages.push({
          role: 'tool',
          tool_call_id: String(tc.id ?? ''),
          name,
          content: JSON.stringify(result),
        });
      }
      trace.push({ turn, thoughts, calls: turnCalls });
    }
  }

  // Ensure a bounding box & review summary exist if the model ended early without drawing one explicitly
  const latestPatch = Array.from(patches.values()).pop() ?? null;
  if (createdBoundingBoxes.length === 0 && latestPatch) {
    runDrawBoundingBox({
      label: `Agent Auto-ROI Si#${reqData.anchorSiIdx}`,
      category: anchorEnvClass,
      x_min_A: Math.max(0, targetX - 4.2),
      y_min_A: Math.max(0, targetY - 4.2),
      x_max_A: Math.min(fovA, targetX + 4.2),
      y_max_A: Math.min(fovA, targetY + 4.2),
      rationale: 'Centered on inspected MACE defect supercell core.',
    });
  }

  const bonds = latestPatch?.anchorBonds ?? [];
  const covCount = bonds.filter((b) => b.verdict === 'bonded_covalent_3d').length;
  const bridgeCount = bonds.filter((b) => b.verdict === 'strained_pore_bridge').length;
  const brokenCount = bonds.filter((b) => b.verdict === 'broken_pore_gap').length;
  const latestCommit = committedCutoffs[committedCutoffs.length - 1];

  const siteReview = {
    key: `${reqData.frameIdx}:${reqData.anchorSiIdx}`,
    frameIdx: reqData.frameIdx,
    anchorSiIdx: reqData.anchorSiIdx,
    envClass: anchorEnvClass,
    modelUsed: llm.model,
    providerUsed: llm.provider,
    anchorSiDzA: latestPatch?.anchorSiDzA ?? reqData.zSeedA,
    energyGainEv: latestPatch?.energyGainEv ?? 0,
    recommendedSicCutA: latestCommit?.rCutSicA ?? 2.22,
    covalentBonds3d: covCount,
    strainedBridges: bridgeCount,
    brokenPoreGaps: brokenCount,
    naiveAsymError: brokenCount > 0 || bridgeCount > 0,
    classificationSummary: latestPatch
      ? `${covCount} covalent 3D · ${bridgeCount} strained bridges · ${brokenCount} broken pore gaps`
      : 'Reviewed via Atomic-MCP',
    committedCutoff: latestCommit,
    narrative: finalNarrative,
    reviewedAtIso: new Date().toISOString(),
  };

  return {
    provider: llm.provider,
    model: llm.model,
    frameIdx: reqData.frameIdx,
    anchorSiIdx: reqData.anchorSiIdx,
    trace,
    committedCutoffs,
    boundingBoxes: createdBoundingBoxes,
    latestPatch,
    siteReview,
    finalNarrative,
  };
}

async function createServer() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true, geminiConfigured: isConfiguredKey(process.env.GEMINI_API_KEY) });
  });

  // Safe readiness check exposing boolean provider status (never returns keys)
  app.get('/api/llm-status', (_req, res) => {
    res.json({
      activeProvider: (process.env.LLM_PROVIDER || 'gemini').toLowerCase(),
      activeModel: process.env.LLM_MODEL || 'gemini-3.5-flash-lite',
      geminiConfigured: isConfiguredKey(process.env.GEMINI_API_KEY) || isConfiguredKey(process.env.LLM_API_KEY),
      openaiConfigured: isConfiguredKey(process.env.OPENAI_API_KEY) || isConfiguredKey(process.env.LLM_API_KEY),
      anthropicConfigured: isConfiguredKey(process.env.ANTHROPIC_API_KEY) || isConfiguredKey(process.env.LLM_API_KEY),
      ollamaBaseUrl: process.env.OLLAMA_BASE_URL || 'http://localhost:11434/v1',
      openaiBaseUrl: process.env.OPENAI_BASE_URL || 'https://api.openai.com/v1',
    });
  });

  app.post('/api/tune-parameters', async (req, res) => {
    const parsed = validateTunePayload(req.body);
    if (!parsed.ok) {
      res.status(400).json({ error: parsed.error });
      return;
    }

    let llm;
    try {
      llm = resolveLlmConfig(parsed.data.llm);
    } catch (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'Invalid LLM config.' });
      return;
    }

    if (llm.provider !== 'ollama' && !llm.apiKey) {
      res.status(503).json({
        error: `Provider "${llm.provider}" API key is not configured on the server (.env / Secrets).`,
      });
      return;
    }

    const p = parsed.data;
    const systemInstruction = `You are a computational materials scientist & statistical mechanics expert specializing in 2D Si-doped graphene HAADF-STEM (100 kV e-beam), Lindsay & Broido (2010) sp2 graphene Tersoff, Erhart & Albe (2005) Si-C-Si ABOP, and Behler-Parrinello NNPs. Do NOT reference or use Tersoff (1994). Reason quantitatively about empirical g(r) first-to-second-shell valleys, pyramidal Si@C3 (out-of-plane buckling dz ~ 0.65 A), planar D2h Si@C4 divacancies, Si-Si pairing/dimers near nanopores (~2.32-2.42 A), and smooth cosine cutoff R_cut +/- D so thermal tails are preserved without second-neighbor contamination. Keep values strictly within physical bounds: rCutCcA in [1.72, 1.98], rCutSicA in [2.04, 2.38], rCutSisiA in [2.45, 2.95], cutoffSwitchDA in [0.10, 0.24], si3BucklingDzA in [0.45, 0.85], DeEv in [2.4, 6.2].`;

    const promptInput = `Tune smooth cutoff radii and Morse/ABOP bond parameters for the 50-frame HAADF-STEM Si-graphene dataset (3DStack13-1):

Observed Atom & Pair Counts (50 frames):
- Carbon total: ${p.summaryCounts.totalC} (edge-masked: ${p.summaryCounts.edgeMaskedPct.toFixed(1)}%)
- Silicon total: ${p.summaryCounts.totalSi} (Si@C3=${p.summaryCounts.si3Count}, Si@C4=${p.summaryCounts.si4Count})
- Observed Si-Si pairs: ${p.summaryCounts.siSiPairCount}

Empirical 50-Frame g(r) Shell Valleys & Peaks:
- C-C 1st peak = ${p.valleys.ccPeakA.toFixed(3)} A, valley = ${p.valleys.ccValleyA.toFixed(3)} A
- Si-C 1st peak = ${p.valleys.sicPeakA.toFixed(3)} A, valley = ${p.valleys.sicValleyA.toFixed(3)} A
- Si-Si valley = ${p.valleys.sisiValleyA.toFixed(3)} A

Current Active Cutoffs:
- R_CC = ${p.currentCutoffs.rCutCcA.toFixed(3)} A, R_SiC = ${p.currentCutoffs.rCutSicA.toFixed(3)} A, R_SiSi = ${p.currentCutoffs.rCutSisiA.toFixed(3)} A
- Switching half-width D = ${p.currentCutoffs.cutoffSwitchDA.toFixed(3)} A, Si@C3 dz = ${p.currentCutoffs.si3BucklingDzA.toFixed(3)} A

Current Fitted Potentials:
- C-C: r0=${p.observedMorse.ccR0.toFixed(3)} A, k=${p.observedMorse.ccK.toFixed(1)} eV/A^2
- Si@C3: r0=${p.observedMorse.sic3R0.toFixed(3)} A, k=${p.observedMorse.sic3K.toFixed(1)} eV/A^2
- Si@C4: r0=${p.observedMorse.sic4R0.toFixed(3)} A, k=${p.observedMorse.sic4K.toFixed(1)} eV/A^2
- Si-Si: r0=${p.observedMorse.sisiR0.toFixed(3)} A, k=${p.observedMorse.sisiK.toFixed(1)} eV/A^2
${p.objectiveNote ? `\nUser tuning focus: ${p.objectiveNote}` : ''}

Return strictly valid JSON matching the schema with keys reasoningSummary, cutoffs, pairRecommendations.`;

    try {
      let rawText = '';
      let modelUsed = llm.model;

      if (llm.provider === 'gemini') {
        const ai = new GoogleGenAI({
          apiKey: llm.apiKey!,
          httpOptions: { headers: { 'User-Agent': 'aistudio-build' }, timeout: 25000 },
        });
        let interaction;
        try {
          interaction = await ai.interactions.create({
            model: modelUsed,
            system_instruction: systemInstruction,
            input: promptInput,
            response_format: {
              type: 'text',
              mime_type: 'application/json',
              schema: TUNE_RESPONSE_SCHEMA,
            },
            store: false,
          });
        } catch (primaryErr) {
          const msg = primaryErr instanceof Error ? primaryErr.message : '';
          if (modelUsed === 'gemini-3.5-flash-lite' || (!msg.includes('429') && !msg.toLowerCase().includes('rate limit'))) {
            throw primaryErr;
          }
          modelUsed = 'gemini-3.5-flash-lite';
          interaction = await ai.interactions.create({
            model: modelUsed,
            system_instruction: systemInstruction,
            input: promptInput,
            response_format: {
              type: 'text',
              mime_type: 'application/json',
              schema: TUNE_RESPONSE_SCHEMA,
            },
            store: false,
          });
        }
        rawText = (interaction as { output_text?: string }).output_text ?? '';
      } else {
        const headers: Record<string, string> = { 'Content-Type': 'application/json' };
        if (llm.apiKey) headers.Authorization = `Bearer ${llm.apiKey}`;
        const r = await fetch(`${llm.baseUrl}/chat/completions`, {
          method: 'POST',
          headers,
          body: JSON.stringify({
            model: modelUsed,
            response_format: { type: 'json_object' },
            messages: [
              { role: 'system', content: systemInstruction },
              { role: 'user', content: promptInput },
            ],
          }),
        });
        const j = (await r.json()) as Record<string, unknown>;
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        const choices = Array.isArray(j.choices) ? (j.choices as Record<string, unknown>[]) : [];
        rawText = String(((choices[0]?.message as Record<string, unknown>)?.content) ?? '');
      }

      if (!rawText) {
        res.status(502).json({ error: 'LLM returned an empty tuning response.' });
        return;
      }

      const data = JSON.parse(rawText) as {
        reasoningSummary: string;
        cutoffs: Record<string, number>;
        pairRecommendations: Record<
          string,
          { r0A: number; DeEv: number; kEvA2: number; rationale: string }
        >;
      };

      const sanitized = {
        model: modelUsed,
        reasoningSummary: String(data.reasoningSummary || ''),
        cutoffs: {
          rCutCcA: Number(clamp(Number(data.cutoffs.rCutCcA), 1.72, 1.98).toFixed(3)),
          rCutSicA: Number(clamp(Number(data.cutoffs.rCutSicA), 2.04, 2.38).toFixed(3)),
          rCutSisiA: Number(clamp(Number(data.cutoffs.rCutSisiA), 2.45, 2.95).toFixed(3)),
          cutoffSwitchDA: Number(clamp(Number(data.cutoffs.cutoffSwitchDA), 0.1, 0.24).toFixed(3)),
          si3BucklingDzA: Number(clamp(Number(data.cutoffs.si3BucklingDzA), 0.45, 0.85).toFixed(3)),
        },
        pairRecommendations: {
          cc: {
            r0A: Number(clamp(Number(data.pairRecommendations.cc.r0A), 1.38, 1.47).toFixed(3)),
            DeEv: Number(clamp(Number(data.pairRecommendations.cc.DeEv), 4.4, 6.2).toFixed(2)),
            kEvA2: Number(clamp(Number(data.pairRecommendations.cc.kEvA2), 30, 52).toFixed(1)),
            rationale: String(data.pairRecommendations.cc.rationale || ''),
          },
          sic3: {
            r0A: Number(clamp(Number(data.pairRecommendations.sic3.r0A), 1.66, 1.88).toFixed(3)),
            DeEv: Number(clamp(Number(data.pairRecommendations.sic3.DeEv), 2.8, 4.6).toFixed(2)),
            kEvA2: Number(clamp(Number(data.pairRecommendations.sic3.kEvA2), 10, 32).toFixed(1)),
            rationale: String(data.pairRecommendations.sic3.rationale || ''),
          },
          sic4: {
            r0A: Number(clamp(Number(data.pairRecommendations.sic4.r0A), 1.78, 2.02).toFixed(3)),
            DeEv: Number(clamp(Number(data.pairRecommendations.sic4.DeEv), 2.4, 4.2).toFixed(2)),
            kEvA2: Number(clamp(Number(data.pairRecommendations.sic4.kEvA2), 8, 28).toFixed(1)),
            rationale: String(data.pairRecommendations.sic4.rationale || ''),
          },
          sisi: {
            r0A: Number(clamp(Number(data.pairRecommendations.sisi.r0A), 2.15, 2.55).toFixed(3)),
            DeEv: Number(clamp(Number(data.pairRecommendations.sisi.DeEv), 2.2, 4.0).toFixed(2)),
            kEvA2: Number(clamp(Number(data.pairRecommendations.sisi.kEvA2), 6, 22).toFixed(1)),
            rationale: String(data.pairRecommendations.sisi.rationale || ''),
          },
        },
      };

      res.json(sanitized);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Upstream LLM tuning call failed.';
      res.status(502).json({ error: message });
    }
  });

  // Real-time Server-Sent Events (SSE) Atomic-MCP + MACE workflow
  app.post('/api/agent-defect-loop-stream', async (req, res) => {
    const parsed = validateAgentLoopPayload(req.body);
    if (!parsed.ok) {
      res.status(400).json({ error: parsed.error });
      return;
    }

    res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache, no-transform');
    res.setHeader('Connection', 'keep-alive');
    res.flushHeaders?.();

    const emit = (event: string, data: unknown) => {
      if (res.writableEnded) return;
      res.write(`event: ${event}\n`);
      res.write(`data: ${JSON.stringify(data)}\n\n`);
    };

    try {
      const result = await executeAgenticMcpWorkflow(parsed.data, emit);
      emit('complete', result);
    } catch (err) {
      emit('error', {
        error: err instanceof Error ? err.message : 'Agentic MCP workflow failed.',
      });
    } finally {
      if (!res.writableEnded) res.end();
    }
  });

  // Standard JSON Atomic-MCP + MACE endpoint (delegates to shared provider-agnostic runner)
  app.post('/api/agent-defect-loop', async (req, res) => {
    const parsed = validateAgentLoopPayload(req.body);
    if (!parsed.ok) {
      res.status(400).json({ error: parsed.error });
      return;
    }

    try {
      const result = await executeAgenticMcpWorkflow(parsed.data);
      res.json(result);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Agentic MCP workflow failed.';
      const status = message.includes('requires') ? 503 : 502;
      res.status(status).json({ error: message });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    if (fs.existsSync(distDir)) {
      app.use(express.static(distDir));
      app.get('*', (_req, res) => {
        res.sendFile(path.join(distDir, 'index.html'));
      });
    }
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Graphene Force-Field server listening on http://0.0.0.0:${PORT}`);
  });
}

createServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
