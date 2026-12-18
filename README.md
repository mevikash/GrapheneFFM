# Graphene Force-Field Discovery Lab

**[▶ Open the live app](https://mevikash.github.io/GrapheneFFM/)**

[![Deploy to GitHub Pages](https://github.com/mevikash/GrapheneFFM/actions/workflows/pages.yml/badge.svg)](https://github.com/mevikash/GrapheneFFM/actions/workflows/pages.yml)

An interactive workstation for 50 frames of HAADF-STEM Si-doped graphene (`3DStack13-1`; Kalinin, Dyck, Jesse & Ziatdinov, *Sci. Adv.* 7, eabd5084, 2021). It covers:

- atom localisation and lattice calibration;
- interatomic potential fits: PMF/Morse, denoising score matching, a BP-NNP and bond-order potentials;
- Langevin MD and Si dopant dynamics;
- a comparison of the results against DFT, MACE-MP-0 reference runs and measured STEM intervals.

The live app updates automatically on every merge into `main`.

## What works in the live app

GitHub Pages serves only static files. Everything that runs in the browser works there:

- the STEM viewer;
- the potential fits and MD;
- the MACE Reference and Validation pages;
- CSV and code exports;
- restoring saved files.

The **LLM parameter tuning** needs the Node server (`server.ts`) and an API key. The **agentic MACE defect workflow** additionally needs the Python agent server (`python -m graphene_lab.agent.server`, ideally on a GPU with `mace-torch`); `server.ts` proxies `/api/agent/*` to `PYTHON_AGENT_URL`. Both only work when you run the app locally. See [python/README.md](python/README.md#agentic-mace-workflow).

Agent runs in the **Defect Agent** tab:

- keep running and keep updating when you switch tabs, and keep running on the server when you reload or close the page;
- can be exported as a JSON trace at any point, including mid-run;
- are saved on the agent server, where they can be loaded, followed live if still running, or **resumed** with their ROIs, structures and hash-chained simulation ledger restored and verified.

Details: [saved runs, follow and resume](python/README.md#saved-runs-export-load-follow-and-resume).

## Run locally

```bash
bun install          # or: npm install
cp .env.example .env # add an LLM API key for the agent features (optional)
bun run dev          # starts server.ts with the app on http://localhost:3000 (or: bun server.ts)
```

For the agent workflow, also start the Python agent server ([setup](python/README.md#running-mace-locally-nvidia-gpu-or-cpu)):

```bash
cd python && python -m graphene_lab.agent.server --host 127.0.0.1 --port 8765
```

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
