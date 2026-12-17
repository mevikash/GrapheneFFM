/**
 * Saved defect-agent state: browser persistence and import of this app's own exports
 * (Traces JSON, All Si Objects CSV, ROI Boxes CSV).
 *
 * Imported reviews are model output, not ground truth. Each keeps an `origin` tag so the
 * reference comparison can say how many of its values were imported.
 */
import type { AgentRunRecord, AgentSiteReview, DefectBoundingBox, LlmProviderId, SiEnvironmentClass } from './types';

export const STORAGE_KEY = 'grapheneffm:3DStack13-1:agent-state:v1';

export interface SavedAgentState {
  reviewedSites: Record<string, AgentSiteReview>;
  boundingBoxes: DefectBoundingBox[];
  agentRuns: AgentRunRecord[];
}

export type ImportKind = 'traces_json' | 'si_objects_csv' | 'roi_boxes_csv';

export interface ImportResult extends SavedAgentState {
  kind: ImportKind;
  fileName: string;
  skipped: string[];
}

export interface MergeSummary {
  state: SavedAgentState;
  added: { reviews: number; boxes: number; runs: number };
  merged: { reviews: number; boxes: number; runs: number };
}

export const EMPTY_STATE: SavedAgentState = { reviewedSites: {}, boundingBoxes: [], agentRuns: [] };

const PROVIDERS: LlmProviderId[] = ['gemini', 'openai_compatible', 'anthropic', 'ollama'];
const ENV_CLASSES: SiEnvironmentClass[] = [
  'pore_edge_asym',
  'si_si_cluster',
  'under_coord_adatom',
  'over_coord_amorphous',
  'pyramidal_sic3',
  'planar_sic4',
  'user_roi_box',
];

// ── CSV ────────────────────────────────────────────────────────────────────

/** RFC 4180 CSV parser (quoted fields, doubled quotes, embedded commas and newlines). */
export function parseCsv(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = '';
  let quoted = false;
  const s = text.replace(/^﻿/, '');
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (quoted) {
      if (ch === '"') {
        if (s[i + 1] === '"') {
          field += '"';
          i++;
        } else quoted = false;
      } else field += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ',') {
      row.push(field);
      field = '';
    } else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && s[i + 1] === '\n') i++;
      row.push(field);
      if (row.some((f) => f !== '')) rows.push(row);
      row = [];
      field = '';
    } else field += ch;
  }
  row.push(field);
  if (row.some((f) => f !== '')) rows.push(row);
  return rows;
}

function csvObjects(text: string): Record<string, string>[] {
  const [header, ...rows] = parseCsv(text);
  if (!header) return [];
  return rows.map((r) => Object.fromEntries(header.map((h, i) => [h.trim(), (r[i] ?? '').trim()])));
}

const num = (v: string | undefined): number | null => {
  if (v === undefined || v === '') return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
};

// ── Detection ──────────────────────────────────────────────────────────────

export function detectImportKind(fileName: string, text: string): ImportKind | null {
  const head = text.replace(/^﻿/, '').trimStart();
  if (head.startsWith('{')) return 'traces_json';
  const firstLine = head.split(/\r?\n/, 1)[0] ?? '';
  const cols = parseCsv(firstLine)[0]?.map((c) => c.trim()) ?? [];
  if (cols.includes('anchor_si_idx') && cols.includes('llm_reviewed')) return 'si_objects_csv';
  if (cols.includes('x_min_A') && cols.includes('si_indices')) return 'roi_boxes_csv';
  if (/\.json$/i.test(fileName)) return 'traces_json';
  return null;
}

// ── Validation helpers ─────────────────────────────────────────────────────

function isFiniteNumber(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v);
}

function validReview(r: unknown): r is AgentSiteReview {
  const x = r as Partial<AgentSiteReview>;
  return (
    typeof x?.key === 'string' &&
    isFiniteNumber(x.frameIdx) &&
    isFiniteNumber(x.anchorSiIdx) &&
    isFiniteNumber(x.anchorSiDzA) &&
    typeof x.envClass === 'string'
  );
}

function validBox(b: unknown): b is DefectBoundingBox {
  const x = b as Partial<DefectBoundingBox>;
  return (
    typeof x?.id === 'string' &&
    isFiniteNumber(x.frameIdx) &&
    isFiniteNumber(x.xMinA) &&
    isFiniteNumber(x.yMinA) &&
    isFiniteNumber(x.xMaxA) &&
    isFiniteNumber(x.yMaxA) &&
    x.xMaxA! > x.xMinA! &&
    x.yMaxA! > x.yMinA!
  );
}

function validRun(r: unknown): r is AgentRunRecord {
  const x = r as Partial<AgentRunRecord>;
  return typeof x?.runId === 'string' && isFiniteNumber(x.frameIdx) && Array.isArray(x.turns);
}

/**
 * Parse one exported file. `knownSiteKeys` holds the `${frame}:${siIdx}` keys of the loaded
 * dataset; reviews for other keys are skipped (they belong to a different dataset or catalog).
 */
export function parseImportFile(
  fileName: string,
  text: string,
  knownSiteKeys: Set<string>,
  frameCount: number
): ImportResult {
  const kind = detectImportKind(fileName, text);
  if (!kind) throw new Error(`${fileName}: not a Traces JSON, All Si Objects CSV or ROI Boxes CSV export.`);
  const out: ImportResult = { kind, fileName, skipped: [], reviewedSites: {}, boundingBoxes: [], agentRuns: [] };
  const frameOk = (f: number) => Number.isInteger(f) && f >= 0 && f < frameCount;

  if (kind === 'traces_json') {
    let payload: { reviewedSites?: unknown[]; boundingBoxes?: unknown[]; runs?: unknown[] };
    try {
      payload = JSON.parse(text);
    } catch {
      throw new Error(`${fileName}: invalid JSON.`);
    }
    for (const r of payload.reviewedSites ?? []) {
      if (!validReview(r)) {
        out.skipped.push('malformed review');
      } else if (!knownSiteKeys.has(r.key)) {
        out.skipped.push(`review ${r.key} (site not in this dataset)`);
      } else {
        out.reviewedSites[r.key] = { ...r, origin: 'traces_json' };
      }
    }
    for (const b of payload.boundingBoxes ?? []) {
      if (validBox(b) && frameOk(b.frameIdx)) out.boundingBoxes.push(b);
      else out.skipped.push('malformed or out-of-range box');
    }
    for (const r of payload.runs ?? []) {
      if (validRun(r) && frameOk(r.frameIdx)) out.agentRuns.push(r);
      else out.skipped.push('malformed run');
    }
    return out;
  }

  if (kind === 'si_objects_csv') {
    for (const row of csvObjects(text)) {
      if (row.llm_reviewed !== 'true') continue;
      const frameIdx = num(row.frame_idx);
      const anchorSiIdx = num(row.anchor_si_idx);
      // Older exports named the surrogate columns mace_*; accept both.
      const dz = num(row.surrogate_dz_A ?? row.mace_dz_A);
      const key = row.key;
      if (frameIdx === null || anchorSiIdx === null || dz === null || !key) {
        out.skipped.push(`row ${key || '?'} (missing review fields)`);
        continue;
      }
      if (!knownSiteKeys.has(key)) {
        out.skipped.push(`review ${key} (site not in this dataset)`);
        continue;
      }
      const envClass = (ENV_CLASSES as string[]).includes(row.env_class)
        ? (row.env_class as SiEnvironmentClass)
        : 'user_roi_box';
      const provider = (PROVIDERS as string[]).includes(row.llm_provider)
        ? (row.llm_provider as LlmProviderId)
        : 'gemini';
      out.reviewedSites[key] = {
        key,
        frameIdx,
        anchorSiIdx,
        envClass,
        modelUsed: row.llm_model || 'unknown',
        providerUsed: provider,
        anchorSiDzA: dz,
        energyGainEv: 0,
        recommendedSicCutA: num(row.surrogate_rec_sic_cut_A ?? row.mace_rec_sic_cut_A) ?? 0,
        covalentBonds3d: num(row.covalent_3d) ?? 0,
        strainedBridges: num(row.strained_bridges) ?? 0,
        brokenPoreGaps: num(row.broken_pore_gaps) ?? 0,
        naiveAsymError: false,
        classificationSummary: 'Restored from All Si Objects CSV (summary only; no trace).',
        narrative: '',
        reviewedAtIso: '',
        origin: 'csv',
      };
    }
    return out;
  }

  // roi_boxes_csv
  for (const row of csvObjects(text)) {
    const box: DefectBoundingBox = {
      id: row.id,
      frameIdx: num(row.frame_idx) ?? -1,
      source: row.source === 'agent' ? 'agent' : 'user',
      label: row.label || row.id,
      category: (row.category || 'custom') as DefectBoundingBox['category'],
      xMinA: num(row.x_min_A) ?? NaN,
      yMinA: num(row.y_min_A) ?? NaN,
      xMaxA: num(row.x_max_A) ?? NaN,
      yMaxA: num(row.y_max_A) ?? NaN,
      anchorSiIdx: num(row.anchor_si_idx) ?? undefined,
      cCount: num(row.c_count) ?? 0,
      siCount: num(row.si_count) ?? 0,
      siIndices: (row.si_indices || '')
        .split(';')
        .map((v) => Number(v))
        .filter((v) => Number.isInteger(v)),
      rationale: row.rationale || undefined,
      createdAtIso: row.created_at_iso || '',
    };
    if (validBox(box) && frameOk(box.frameIdx)) out.boundingBoxes.push(box);
    else out.skipped.push(`box ${row.id || '?'} (malformed or out of range)`);
  }
  return out;
}

// ── Merge ──────────────────────────────────────────────────────────────────

/** Merge imports into the current state. Same id/key: the richer source wins (trace > CSV). */
export function mergeAgentState(current: SavedAgentState, imports: SavedAgentState[]): MergeSummary {
  const reviews = { ...current.reviewedSites };
  const boxes = new Map(current.boundingBoxes.map((b) => [b.id, b]));
  const runs = new Map(current.agentRuns.map((r) => [r.runId, r]));
  const added = { reviews: 0, boxes: 0, runs: 0 };
  const merged = { reviews: 0, boxes: 0, runs: 0 };
  const rank = (r: AgentSiteReview) => (r.origin === 'csv' ? 0 : 1);

  for (const imp of imports) {
    for (const r of Object.values(imp.reviewedSites)) {
      const prev = reviews[r.key];
      if (!prev) {
        reviews[r.key] = r;
        added.reviews++;
      } else {
        merged.reviews++;
        if (rank(r) > rank(prev)) reviews[r.key] = r;
      }
    }
    for (const b of imp.boundingBoxes) {
      if (boxes.has(b.id)) merged.boxes++;
      else added.boxes++;
      if (!boxes.has(b.id)) boxes.set(b.id, b);
    }
    for (const r of imp.agentRuns) {
      if (runs.has(r.runId)) merged.runs++;
      else added.runs++;
      if (!runs.has(r.runId)) runs.set(r.runId, r);
    }
  }

  return {
    state: { reviewedSites: reviews, boundingBoxes: [...boxes.values()], agentRuns: [...runs.values()] },
    added,
    merged,
  };
}

// ── Browser persistence ────────────────────────────────────────────────────

export function loadSavedAgentState(storage: Pick<Storage, 'getItem'> | undefined = globalThis.localStorage): SavedAgentState {
  try {
    const raw = storage?.getItem(STORAGE_KEY);
    if (!raw) return EMPTY_STATE;
    const p = JSON.parse(raw) as Partial<SavedAgentState>;
    return {
      reviewedSites: Object.fromEntries(Object.entries(p.reviewedSites ?? {}).filter(([, r]) => validReview(r))),
      boundingBoxes: (p.boundingBoxes ?? []).filter(validBox),
      agentRuns: (p.agentRuns ?? []).filter(validRun),
    };
  } catch {
    return EMPTY_STATE;
  }
}

export function saveAgentState(state: SavedAgentState, storage: Pick<Storage, 'setItem' | 'removeItem'> | undefined = globalThis.localStorage): boolean {
  try {
    const empty =
      Object.keys(state.reviewedSites).length === 0 && state.boundingBoxes.length === 0 && state.agentRuns.length === 0;
    if (empty) storage?.removeItem(STORAGE_KEY);
    else storage?.setItem(STORAGE_KEY, JSON.stringify(state));
    return true;
  } catch {
    // Quota exceeded or storage disabled: downloads remain the portable backup.
    return false;
  }
}
