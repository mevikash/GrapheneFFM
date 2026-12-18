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
│       ├── ledger.py               # Append-only hash-chained simulation ledger, cutoff derivation, claim checker
│       ├── session.py              # Tool implementations, budget, trace, site reviews, report assembly
│       ├── loop.py                 # Provider-agnostic tool-calling loop (Gemini, OpenAI-compatible, Anthropic, Ollama)
│       ├── report.py               # Self-contained HTML report
│       ├── demo_client.py          # Offline scripted client (AGENT_ALLOW_SCRIPTED=1) for UI demos
│       └── server.py               # HTTP + SSE agent server (/api/agent/*)
└── tests/
    ├── test_python_repo.py         # Stdlib + package verification suite
    └── test_agent_workflow.py      # Agent perception, validation, ledger, claim check, e2e + HTTP tests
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
pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu129   # match your CUDA
pip install numpy ase mace-torch
export ANTHROPIC_API_KEY=...            # LLM keys live on the agent server
python -m graphene_lab.agent.server --host 127.0.0.1 --port 8765
# prints: [agent] backend=mace ... device=cuda gpu=NVIDIA GeForce RTX 3090

# on your laptop
ssh -N -L 8765:localhost:8765 user@gpu-host
bun run dev   # server.ts proxies /api/agent/* to PYTHON_AGENT_URL (default http://127.0.0.1:8765)
```

### Running MACE locally (NVIDIA GPU or CPU)

No code changes are needed: the server picks `cuda` when `torch.cuda.is_available()`, otherwise `cpu`, and uses
`float64` on both (override with `MACE_DTYPE`, see Reproducibility below). CUDA requires an NVIDIA GPU (`nvidia-smi` must work);
Intel/AMD integrated graphics fall back to CPU.

```powershell
cd python
python -m venv .venv; .venv\Scripts\Activate.ps1      # Python 3.11/3.12 if 3.13 wheels are missing
# NVIDIA GPU: pick a cuXXX index that has wheels for your Python (cu129 does for 3.12).
# torch 2.16 removed torch.jit.script, which e3nn 0.4.4 (pinned by mace-torch) needs: stay on torch < 2.10.
pip uninstall -y torch   # "Requirement already satisfied" would otherwise keep an existing CPU wheel
pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu129
# CPU only:
# pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
pip install numpy ase mace-torch
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # expect 2.9.0+cu129 True
$env:GRAPHENE_SIM_BACKEND="mace"   # fail loudly instead of silently falling back to the surrogate
python -m graphene_lab.agent.server --host 127.0.0.1 --port 8765
```

`GET http://127.0.0.1:8765/api/agent/health` should report `backend: mace` and the device. MACE-MP-0 weights
download to `~/.cache/mace` on first use. On CPU, relaxing a 100–300 atom ROI takes seconds to tens of seconds;
short MD is slower, so keep the ROI budget small for demos.

**Reproducibility.** MD is seeded (`seed`, default 7) and MACE runs in `float64` by default on every device
(`MACE_DTYPE=float32` opts in for speed, but CUDA float32 is not bitwise deterministic: two identical runs differ
around the 6th decimal of the potential energy). `tests/test_agent_workflow.py MaceReproducibilityTests` checks
run-to-run equality on one machine. Across different machines MD trajectories eventually diverge (chaos), so only
their statistics agree; the static reference values below agree to stated tolerances.

Reports are stored in `python/runs/<run_id>/report.{json,html}` (override with `AGENT_RUNS_DIR`) and are
downloadable from the Defect Agent tab. For an offline UI demo without an LLM key, start the agent server with
`AGENT_ALLOW_SCRIPTED=1` and pick "Scripted demo" as the provider.