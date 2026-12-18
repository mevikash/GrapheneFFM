# Graphene Force-Field Discovery Lab (Python Package)

Complete modular Python conversion of the **Challenge 2.2 — Graphene Force-Field Discovery** workstation for 50-frame HAADF-STEM Si-doped graphene (`3DStack13-1`, Kalinin, Dyck, Jesse & Ziatdinov, *Science Advances* 7, eabd5084, 2021).

## Reference data (MACE-MP-0 runs and STEM measurements)

The app and this package compare their results with separate MACE-MP-0 reference runs and STEM measurements on the same dataset. Their exports live in `src/data/reference/` and are refreshed with:

```bash
scripts/sync_reference_data.sh [path-to-reference-runs]
```

`graphene_lab/reference_data.py` reads them; `graphene_lab/benchmarks.py` sets each derived quantity next to DFT, the MACE-MP-0 law or the measured STEM interval and judges it by a stated tolerance (no scores). The defect engine's C–C and Si–C pairs use the MACE-MP-0 Morse fit; it remains a surrogate, and real MACE-MP-0 is used by the agentic workflow (`graphene_lab/agent`) and `atomic_mcp_server.py` when `mace-torch` is installed.

## Package Layout

```text
python/
├── pyproject.toml
├── requirements.txt
├── graphene_ff_discovery.py        # Thin CLI wrapper over graphene_lab
├── atomic_mcp_server.py            # FastMCP server (MACE xy-locked z-relaxation + bounding boxes)
├── agentic_mace_loop.py            # CLI for the agentic MACE workflow (writes JSON + HTML report)
├── graphene_lab/
│   ├── __init__.py                 # Top-level run_full_analysis orchestrator
│   ├── bond_order.py               # Lindsay & Broido (2010) sp2 C + Erhart & Albe (2005) Si-C-Si ABOP
│   ├── calibration.py              # g(r) calibration, 50-frame inter-shell valleys, smooth f_c(r)
│   ├── pmf_morse.py                # Boltzmann PMF inversion + Levenberg-Marquardt Morse fitting
│   ├── score_matching.py           # Vector force-balance RBF denoising score matching
│   ├── neural_potential.py         # Behler-Parrinello G^2 + G^4 MLP [14->20->12->1] force matching
│   ├── langevin_md.py              # BAOAB NVT Langevin MD + MSD + VACF + Hann VDOS + Lindemann
│   ├── si_dynamics.py              # Hungarian Si tracking + Kramers migration barrier
│   ├── mace_defect_engine.py       # All-frame 6-class Si taxonomy, ROI boxes & MACE-fitted Morse surrogate z-relaxation
│   ├── benchmarks.py               # Reference comparison vs. DFT / MACE-MP-0 / measured STEM, fixed tolerances
│   ├── reference_data.py           # Loader for src/data/reference/ (MACE-MP-0 reference-run exports)
│   ├── llm_provider.py             # Provider-independent BYO-LLM client (Gemini, OpenAI-compatible, Anthropic, Ollama)
│   ├── server.py                   # Serves dist/ plus the agent API on one port
│   └── agent/                      # Agentic MACE workflow (see below)
│       ├── perception.py           # Raw frame descriptors (no oddity labels): Si sites, carbon anomalies, voids, rings
│       ├── structures.py           # Agent ROIs + exact structure builder; out-of-range params rejected
│       ├── simulation.py           # ASE FIRE/BFGS + Langevin with MACE-MP-0 or labelled Morse surrogate
│       ├── ledger.py               # Append-only hash-chained simulation ledger (+ verified restore), cutoff derivation, claim checker
│       ├── session.py              # Tool implementations, budget, trace, site reviews, report assembly, resume (restore + briefing)
│       ├── loop.py                 # Provider-agnostic tool-calling loop (Gemini, OpenAI-compatible, Anthropic, Ollama)
│       ├── report.py               # Self-contained HTML report
│       ├── demo_client.py          # Offline scripted client (AGENT_ALLOW_SCRIPTED=1) for UI demos
│       └── server.py               # HTTP + SSE agent server (/api/agent/*): runs, checkpoints, saved-run list/state, resume
└── tests/
    ├── test_python_repo.py         # Stdlib + package verification suite
    └── test_agent_workflow.py      # Agent perception, validation, ledger, claim check, e2e, HTTP, saved runs + resume
```

## Quick Start

1. **Run the full 50-frame analytical + benchmark pipeline**:
   ```bash
   python3 python/graphene_ff_discovery.py --coords public/data/stem_coords.json
   ```

2. **Run the agentic MACE workflow from the command line** (writes `agent_report.json` and `agent_report.html`):
   ```bash
   export ANTHROPIC_API_KEY="..."        # or GEMINI_API_KEY / OPENAI_API_KEY / LLM_API_KEY
   python3 python/agentic_mace_loop.py --provider anthropic --model claude-sonnet-4-20250514 --frame 0 --max-rois 6
   python3 python/agentic_mace_loop.py --provider ollama --model qwen2.5:14b --base-url http://localhost:11434/v1 --frame 3
   ```
3. **Run Python unit tests**:
   ```bash
   python3 -m unittest discover -s python/tests
   ```

## Agentic MACE workflow

The LLM is responsible for the whole defect analysis of one frame:

1. **Perceive** – `get_frame_overview`, `scan_si_sites`, `scan_carbon_anomalies`, `inspect_region` return raw
   2D geometry (projected bonds, coordination, rings, voids, HAADF intensity). No site is pre-labelled as odd.
2. **Triage** – `propose_roi` (Si sites, anomalous / non-crystalline carbon, or both) with a required rationale;
   `skip_roi` to discard.
3. **Build** – `build_structure`: the agent chooses buffer width, Si z seed (default + per-atom overrides),
   vacuum, core xy mode (fixed to STEM columns / restrained / free) and buffer constraint. The structure is exactly
   the atoms in core ∪ buffer; the UI draws those atom indices.
4. **Simulate** – `run_mace_relax` (FIRE/BFGS, model, fmax, steps) and `run_mace_md` (Langevin T, steps, dt,
   friction, seed). Every result is appended to the ledger with a `result_id`.
5. **Report** – `submit_roi_finding` cites result ids; `commit_cutoff` derives a cutoff server-side from MD
   (max bonded μ+3σ, or the midpoint to the nearest non-bonded μ−3σ); `finish_run`.

### Integrity guarantees

- No tool accepts a simulation output number from the LLM. Findings, cutoffs, site reviews and reports copy
  values from the ledger on the server.
- Ledger records are hash-chained (sha256 over canonical JSON); `integrity.chain_ok` reports tampering.
- Numbers-with-units in LLM text are checked against ledger values; mismatches are flagged (not hidden).
- Out-of-range parameters are rejected with an error the LLM sees and must correct; every rejection is logged.
- Budget: max ROIs simulated per run (UI default = max Si in any frame), max simulations per ROI, max atoms.

### Backends

`GRAPHENE_SIM_BACKEND=auto|mace|surrogate` (default `auto`: MACE if `mace-torch` imports, else surrogate).
The **surrogate is not MACE**: a Morse pair potential with quintic cutoff and no angular terms; C–C and Si–C
are Morse fits to MACE-MP-0 bond scans (`src/data/reference/`), Si–Si is hand-set. Every surrogate result is
tagged `backend="surrogate"` with that description in the UI, ledger and report.

### Running on a remote GPU (e.g. RTX 3090 over SSH)

```bash
# on the GPU box
git clone https://github.com/mevikash/GrapheneFFM && cd GrapheneFFM/python
python -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121   # match your CUDA
pip install numpy ase mace-torch
export ANTHROPIC_API_KEY=...            # LLM keys live on the agent server
python -m graphene_lab.agent.server --host 127.0.0.1 --port 8765
# prints: [agent] backend=mace ... device=cuda gpu=NVIDIA GeForce RTX 3090

# on your laptop
ssh -N -L 8765:localhost:8765 user@gpu-host
bun run dev   # server.ts proxies /api/agent/* to PYTHON_AGENT_URL (default http://127.0.0.1:8765)
```

### Running MACE locally (NVIDIA GPU or CPU)

No code changes are needed: the server picks `cuda` + `float32` when `torch.cuda.is_available()`, otherwise
`cpu` + `float64` (override with `MACE_DTYPE`). CUDA requires an NVIDIA GPU (`nvidia-smi` must work);
Intel/AMD integrated graphics fall back to CPU.

```powershell
cd python
python -m venv .venv; .venv\Scripts\Activate.ps1      # Python 3.11/3.12 if 3.13 wheels are missing
# NVIDIA GPU: pick the cuXXX index matching the CUDA version shown by nvidia-smi
pip install torch --index-url https://download.pytorch.org/whl/cu124
# CPU only:
# pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy ase mace-torch
python -c "import torch; print(torch.cuda.is_available())"
$env:GRAPHENE_SIM_BACKEND="mace"   # fail loudly instead of silently falling back to the surrogate
python -m graphene_lab.agent.server --host 127.0.0.1 --port 8765
```

`GET http://127.0.0.1:8765/api/agent/health` should report `backend: mace` and the device. MACE-MP-0 weights
download to `~/.cache/mace` on first use. On CPU, relaxing a 100–300 atom ROI takes seconds to tens of seconds;
short MD is slower, so keep the ROI budget small for demos.

Reports are stored in `python/runs/<run_id>/report.{json,html}` (override with `AGENT_RUNS_DIR`) and are
downloadable from the Defect Agent tab. For an offline UI demo without an LLM key, start the agent server with
`AGENT_ALLOW_SCRIPTED=1` and pick "Scripted demo" as the provider.

### Saved runs: export, load, follow and resume

A run is checkpointed to `runs/<run_id>/report.{json,html}` after every simulation, finding and cutoff, and
written in full when it ends, so even a run that dies with the server can be inspected (status `incomplete`).

**Runs outlive the browser.** Switching app tabs, reloading or closing the page no longer stops a run: the
server keeps simulating until the agent finishes, hits its turn or wall-clock limit (`AGENT_MAX_WALL_S`,
default 5400 s), or you press **Stop**. Closing the tab therefore does **not** stop GPU work or LLM spend.
Set `AGENT_CANCEL_ON_DISCONNECT=1` to restore the old behaviour (cancel when the stream drops).

In the **Defect Agent** tab:

| Action | What it does |
|---|---|
| **Export live trace (JSON)** | Downloads everything the browser has received so far (ROIs, structures, ledger, findings, cutoffs, turns, tool calls, provider/model/settings). Works mid-run; the server report needs the run to checkpoint or finish. |
| **Saved runs → Load run** | Lists persisted and active runs (date, frame, status, ROIs, simulations, model). Loading shows the run on its frame, restores its ROI boxes and site reviews in the app, and enables the report downloads. |
| **Follow it** | Shown when a run is still active on the server (e.g. after a page reload). The panel refreshes from the server every 5 s until the run ends; **Stop** still cancels it. |
| **Resume agent** | Continues a loaded run that is not running (see below). |

**Resuming a run.** The server rebuilds the saved run's state and verifies it before the agent acts:

- ROIs are restored; every structure is rebuilt from its saved parameters and must reproduce its saved
  `structure_hash`; the ledger is reloaded verbatim and its hash chain must verify. Any mismatch (edited report,
  different frame atoms) is refused with HTTP 400 and nothing runs.
- The resume is a **new run** with `resumed_from: <parent>`; the parent report is never modified. Restored ledger
  records keep their ids and hashes, and new simulations continue the same chain (R010, R011, …).
- The provider's original conversation is not stored, so the agent starts a **fresh LLM conversation** seeded with
  a briefing: ROIs and status, structures, each ledger result's key outputs, findings, cutoffs, remaining budget
  and its last notes. It is told not to repeat simulations already in the ledger and to cite existing result ids.
- The ROI budget counts ROIs already simulated; the UI raises **Max ROIs** to at least that number. Raise it further
  to let the agent simulate more.
- Resume needs the run's own frame (the UI switches to it) and an agent server with this code; with an older
  server the run list shows bare ids and Resume stays disabled.

### Agent server HTTP API

| Method & path | Purpose |
|---|---|
| `GET /api/agent/health` | Backend (MACE / surrogate), device, provider-key presence, active run ids |
| `POST /api/agent/run-stream` | Start a run and stream server-sent events. Body: `frameAtoms`, `angstromPerPx`, `frameIdx`, `maxRois`, `maxSimsPerRoi`, `maxAtoms`, `objectiveNote`, `llm {provider, model, baseUrl}`; add `resumeFrom: <run_id>` to resume |
| `POST /api/agent/runs/{id}/cancel` | Cancel an active run |
| `GET /api/agent/runs` | Summaries of saved and active runs: `run_id`, `status`, `started_at`, `frame_idx`, `provider`, `model`, `backend`, `n_rois`, `n_findings`, `simulations_run`, `resumed_from` |
| `GET /api/agent/runs/{id}/state` | Full report as JSON (a live snapshot for an active run) |
| `GET /api/agent/runs/{id}/report.json` · `report.html` | Report downloads |

Resume errors: `404` unknown run, `409` run still active, `400` failed verification, wrong frame or invalid
request. Stream events: `run_started`, `status`, `turn`, `tool_call`, `roi`, `structure`, `sim_progress`,
`ledger_record`, `rejection`, `finding`, `site_review`, `cutoff`, `complete`, `error`; a resume replays the
restored state as `roi` / `structure` / `ledger_record` / `turn` / `tool_call` / `cutoff` / `finding` events
right after `run_started`.

### Agent server environment variables

| Variable | Default | Effect |
|---|---|---|
| `GRAPHENE_SIM_BACKEND` | `auto` | `mace`, `surrogate`, or `auto` (MACE if it imports) |
| `MACE_DTYPE` | `float64` on CPU, `float32` on CUDA | Overrides the precision used by MACE |
| `MACE_WARMUP_MODEL` | `medium` | Model loaded at server start when the backend is MACE |
| `AGENT_HOST` / `AGENT_PORT` | `127.0.0.1` / `8765` | Listen address (also `--host` / `--port`) |
| `AGENT_RUNS_DIR` | `python/runs` | Where reports and checkpoints are written |
| `AGENT_DEFAULT_MAX_ROIS` | `29` | ROI budget when the request omits `maxRois` |
| `AGENT_MAX_WALL_S` | `5400` | Wall-clock limit per run (seconds) |
| `AGENT_CANCEL_ON_DISCONNECT` | unset | `1` cancels a run when its browser stream disconnects |
| `AGENT_ALLOW_SCRIPTED` | unset | `1` enables the offline "Scripted demo" provider |
| `AGENT_HTTP_LOG` | unset | Any value turns on per-request logging |
| `LLM_PROVIDER` / `LLM_MODEL` | `gemini` / provider default | Default provider and model offered to the UI |
| `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`, `LLM_API_KEY` | – | LLM keys (kept on the agent server, never sent to the browser) |
| `OPENAI_BASE_URL`, `OLLAMA_BASE_URL` | provider defaults | Endpoints for OpenAI-compatible and local models |

After pulling changes to `graphene_lab/agent/`, restart the agent server: a running server keeps the old code
(the UI still loads runs from an older server, but run summaries, live follow and resume need the new one).