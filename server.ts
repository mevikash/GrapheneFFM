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

  // Agentic MACE workflow lives in the Python agent server (python -m graphene_lab.agent.server),
  // typically on a GPU box reached through an SSH tunnel. Stream requests/responses through.
  const agentBase = (process.env.PYTHON_AGENT_URL || 'http://127.0.0.1:8765').replace(/\/+$/, '');
  app.use('/api/agent', async (req, res) => {
    const target = `${agentBase}/api/agent${req.url}`;
    const ctrl = new AbortController();
    res.on('close', () => {
      if (!res.writableFinished) ctrl.abort();
    });
    try {
      const upstream = await fetch(target, {
        method: req.method,
        headers: { 'Content-Type': 'application/json' },
        body: req.method === 'GET' || req.method === 'HEAD' ? undefined : JSON.stringify(req.body ?? {}),
        signal: ctrl.signal,
      });
      res.status(upstream.status);
      for (const h of ['content-type', 'content-disposition', 'cache-control']) {
        const v = upstream.headers.get(h);
        if (v) res.setHeader(h, v);
      }
      res.flushHeaders?.();
      if (!upstream.body) {
        res.end();
        return;
      }
      const reader = upstream.body.getReader();
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        res.write(Buffer.from(value));
      }
      res.end();
    } catch (err) {
      if (ctrl.signal.aborted) return;
      const msg = err instanceof Error ? err.message : String(err);
      if (!res.headersSent) {
        res.status(502).json({
          error: `Python agent server unreachable at ${agentBase} (${msg}). Start it with "python -m graphene_lab.agent.server" (on the GPU box, then "ssh -N -L 8765:localhost:8765 user@gpu-host") or set PYTHON_AGENT_URL.`,
        });
      } else {
        res.end();
      }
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

  // Dual-stack: browsers resolve "localhost" to ::1 first, and an IPv4-only listener makes every
  // new connection wait for the IPv6 attempt to fail (~200 ms to 2 s each on Windows).
  app.listen(PORT, '::', () => {
    console.log(`Graphene Force-Field server listening on http://localhost:${PORT} (IPv4 + IPv6)`);
  });
}

createServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
