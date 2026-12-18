# Graphene Force-Field Discovery Lab

**[▶ Open the live app](https://mevikash.github.io/GrapheneFFM/)**

[![Deploy to GitHub Pages](https://github.com/mevikash/GrapheneFFM/actions/workflows/pages.yml/badge.svg)](https://github.com/mevikash/GrapheneFFM/actions/workflows/pages.yml)

An interactive workstation for 50 frames of HAADF-STEM Si-doped graphene (`3DStack13-1`; Kalinin, Dyck, Jesse & Ziatdinov, *Sci. Adv.* 7, eabd5084, 2021).

At its centre is an **LLM agent that analyses defects on its own**. Given a STEM frame, it inspects the geometry, decides which sites are worth simulating, builds atomistic structures and runs real MACE-MP-0 relaxations and molecular dynamics. It then writes a report in which every number cites a simulation result. A second LLM feature tunes the cutoffs and bond potentials from the measured statistics. See [LLM agent](#llm-agent).

The workstation also covers:

- atom localisation and lattice calibration;
- interatomic potential fits: PMF/Morse, denoising score matching, a BP-NNP and bond-order potentials;
- Langevin MD and Si dopant dynamics;
- a comparison of the results against DFT, MACE-MP-0 reference runs and measured STEM intervals.

The live app updates automatically on every merge into `main`.

## LLM agent

### Agentic MACE defect workflow (Defect Agent tab)

The LLM carries out the whole defect analysis of one frame through tool calls to the Python agent server:

1. **Perceive.** `get_frame_overview`, `scan_si_sites`, `scan_carbon_anomalies` and `inspect_region` return the raw 2D geometry: projected bonds, coordination, rings, voids and HAADF intensity. No site is labelled as anomalous in advance; the agent has to decide.
2. **Triage.** `propose_roi` selects a region of interest (Si sites, non-crystalline carbon, or both) and requires a rationale. `skip_roi` discards one.
3. **Build.** `build_structure` turns the region into a 3D structure. The agent chooses the buffer width, the Si out-of-plane seed, the vacuum, and how strongly atoms are held to their STEM columns.
4. **Simulate.** `run_mace_relax` runs a relaxation (FIRE/BFGS) and `run_mace_md` runs Langevin MD with MACE-MP-0. Every result is appended to a ledger with a `result_id`, and `get_result` reads it back.
5. **Report.** `submit_roi_finding` must cite result ids. `commit_cutoff` derives a bond cutoff from the MD on the server, and `finish_run` writes the report (JSON and HTML).

The UI shows each step live: the agent's reasoning, tool calls, the ROI boxes on the frame, the built structures and the results.

**Why the numbers can be trusted**

- **No tool accepts a simulation number from the LLM.** Findings, cutoffs and reports copy their values from the server-side ledger.
- **The ledger is hash-chained** (sha256), and `integrity.chain_ok` reports any tampering.
- **Numbers with units in the LLM's text are checked** against the ledger, and mismatches are flagged in the report, not hidden.
- **Out-of-range parameters are rejected.** The LLM sees the error and has to correct it, and every rejection is logged.
- **Each run has budgets:** at most a set number of ROIs, simulations per ROI and atoms.
- **MACE runs in float64 and MD is seeded.** When `mace-torch` is missing, a clearly labelled Morse surrogate is used, and every result records which backend produced it.

**Bring your own LLM.** Supported providers are Gemini, Anthropic, any OpenAI-compatible endpoint (OpenAI, OpenRouter, vLLM and others) and local models through Ollama. Choose the provider in the UI or set `LLM_PROVIDER` and `LLM_MODEL`. For a demo without an API key, start the agent server with `AGENT_ALLOW_SCRIPTED=1` and pick "Scripted demo" as the provider.

**Runs persist.** A run keeps going on the server when you switch tabs or reload. It can be exported as a JSON trace at any point, and it can be loaded, followed live or **resumed**. Resuming first verifies that the restored ROIs, structures and ledger hash chain match what was saved. Details: [saved runs, follow and resume](python/README.md#saved-runs-export-load-follow-and-resume).

### LLM parameter tuning

`server.ts` sends the LLM a summary of the 50-frame dataset: atom and pair counts, the first-shell peaks and valleys of g(r), the current cutoffs and the fitted Morse parameters. The LLM returns smooth cutoff radii and pair-parameter recommendations, held within stated physical bounds, together with a summary of its reasoning.

To start it, see [Getting started](#getting-started). For a remote GPU, the HTTP API and the environment variables, see [python/README.md](python/README.md#agentic-mace-workflow).

## What works in the live app

GitHub Pages serves only static files. Everything that runs in the browser works there:

- the STEM viewer;
- the potential fits and MD;
- the MACE Reference and Validation pages;
- CSV and code exports;
- restoring saved files.

The [LLM agent](#llm-agent) features need servers, so they only work in full when you run the app locally:

- **LLM parameter tuning** needs the Node server (`server.ts`) and an API key. On Pages, the button is disabled and a note explains why.
- **The agentic MACE defect workflow** also needs the Python agent server (`python -m graphene_lab.agent.server`, ideally on a GPU with `mace-torch`). `server.ts` passes `/api/agent/*` requests on to `PYTHON_AGENT_URL`. On Pages, the Defect Agent tab shows a **recorded real run** instead (Claude with MACE-MP-0 on a GPU), and **Replay recorded run** steps through it turn by turn. The integrity panel and the report downloads also work.

The Pages build sets `VITE_DEMO_MODE=1`, which switches the app to the recorded run in `public/demo/`. To replace that run with another finished one:

```bash
scripts/update_demo_run.sh python/runs/<run_id>
```

To preview the Pages build locally, run `VITE_DEMO_MODE=1 bun run build && bunx vite preview`.

## Getting started

**No install:** the [live app](https://mevikash.github.io/GrapheneFFM/) runs everything except the LLM features in your browser.

To run the full app, including the LLM agent, you need [bun](https://bun.sh) (or Node.js) and Python 3.10–3.12. A CUDA GPU makes MACE faster but is not required.

**1. Start the app**

```bash
git clone https://github.com/mevikash/GrapheneFFM && cd GrapheneFFM
bun install          # or: npm install
cp .env.example .env # add one LLM API key, e.g. ANTHROPIC_API_KEY, GEMINI_API_KEY or OPENAI_API_KEY
bun server.ts        # or with Node: npm run dev
```

Open http://localhost:3000. The STEM viewer, potential fits, MD and LLM parameter tuning work at this point.

**2. Start the agent server** (needed for the Defect Agent tab)

```bash
cd python
python -m venv .venv && . .venv/bin/activate       # Windows: .venv\Scripts\Activate.ps1
pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu   # NVIDIA GPU: use .../whl/cu129 instead
pip install numpy ase mace-torch
python -m graphene_lab.agent.server --host 127.0.0.1 --port 8765
```

The server starts on GPU if one is available and on CPU otherwise; it prints the backend and device it is using. Keep torch below 2.10, because the e3nn version that mace-torch needs does not work with newer torch. Without `mace-torch`, the server falls back to a clearly labelled Morse surrogate. Set `GRAPHENE_SIM_BACKEND=mace` to make it fail loudly instead. More detail: [running MACE locally](python/README.md#running-mace-locally-nvidia-gpu-or-cpu).

**3. Run the agent**

1. In the app, open the **Defect Agent** tab and pick a frame.
2. Choose the provider and model.
3. Click **Run agent on Frame N**, and watch the agent propose ROIs, build structures and run MACE.

You can download the report when the run finishes. To try it without an API key, start the agent server with `AGENT_ALLOW_SCRIPTED=1` and pick "Scripted demo" as the provider.

## Development

The Node server listens on IPv4 and IPv6, so `http://localhost:3000` and `http://127.0.0.1:3000` both connect without delay. Neither server reloads its own code: restart `server.ts` after changing it, and restart the agent server after changing `python/graphene_lab/agent/`. Front-end changes reach the browser through hot reload.

**Troubleshooting**

- **A tab shows a red "failed to render" box.** Each view is wrapped in an error boundary, so one failing panel no longer blanks the whole page. The box shows the error. Use **Retry** after fixing the cause; the browser console has the stack trace.
- **The Saved runs list shows bare run ids and Resume is disabled.** The agent server is running older code; restart it.

Other commands:

```bash
bun run lint                                # type-check
bun test ./src/physics/physics.test.ts      # tests (or: npx tsx --test src/physics/physics.test.ts)
python python/tests/test_python_repo.py     # Python tests (MACE tests are skipped without mace-torch)
python python/tests/test_agent_workflow.py  # agent workflow: ledger integrity, HTTP API, saved runs, resume
bun run build                               # static build into dist/
```

## Python package

`python/` holds a matching Python version of the analysis, a command-line tool and an MCP server that can run real MACE-MP-0. See [python/README.md](python/README.md).

## Reproducing the MACE-MP-0 validation values

Every MACE-MP-0 value used as validation can be recomputed from scratch and checked against the committed results:

```bash
cd python
pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-mace-repro.txt
python -m graphene_lab.mace_reference run --out my_run      # float64; ~50 min CPU, or --device cuda (~8 min)
python -m graphene_lab.mace_reference compare my_run/results.json
```

Results, protocol and model checksum: [python/mace_reference/results.json](python/mace_reference/results.json).
Comparison with the earlier values and caveats (phonon label, Si height, Si‑C₄, edges):
[python/mace_reference/diff_vs_previous.md](python/mace_reference/diff_vs_previous.md) and
[python/README.md](python/README.md#reproducing-the-mace-validation-values).

## Status

This is a work in progress, and scientific validation is not yet established. The app's "Status of these results" section lists where each parameter comes from and what has not yet been checked.
