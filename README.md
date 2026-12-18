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

## Run locally

```bash
bun install          # or: npm install
cp .env.example .env # add an LLM API key for the agent features (optional)
bun run dev          # starts server.ts with the app on http://localhost:3000
```

Other commands:

```bash
bun run lint                                # type-check
npx tsx --test src/physics/physics.test.ts  # tests
bun run build                               # static build into dist/
```

## Python package

`python/` holds a matching Python version of the analysis, a command-line tool and an MCP server that can run real MACE-MP-0. See [python/README.md](python/README.md).

## Status

This is a work in progress, and scientific validation is not yet established. The app's "Status of these results" section lists where each parameter comes from and what has not yet been checked.
