# Graphene Force-Field Discovery Lab (Python Package)

Complete modular Python conversion of the **Challenge 2.2 — Graphene Force-Field Discovery** workstation for 50-frame HAADF-STEM Si-doped graphene (`3DStack13-1`, Kalinin, Dyck, Jesse & Ziatdinov, *Science Advances* 7, eabd5084, 2021).

## Reference data (MACE-MP-0 runs and STEM measurements)

The app and this package compare their results with separate MACE-MP-0 reference runs and STEM measurements on the same dataset. Their exports live in `src/data/reference/` and are refreshed with:

```bash
scripts/sync_reference_data.sh [path-to-reference-runs]
```

`graphene_lab/reference_data.py` reads them; `graphene_lab/benchmarks.py` sets each derived quantity next to DFT, the MACE-MP-0 law or the measured STEM interval and judges it by a stated tolerance (no scores). The defect engine's C–C and Si–C pairs use the MACE-MP-0 Morse fit; it remains a surrogate, and real MACE is used only through `atomic_mcp_server.py` with `mace-torch` installed.

## Package Layout

```text
python/
├── pyproject.toml
├── requirements.txt
├── graphene_ff_discovery.py        # Thin CLI wrapper over graphene_lab
├── atomic_mcp_server.py            # FastMCP server (MACE xy-locked z-relaxation + bounding boxes)
├── agentic_mace_loop.py            # BYO-LLM + Atomic-MCP orchestrator (--all-frames batch support)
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
│   └── server.py                   # Python HTTP/SSE backend mirroring /api/* endpoints
└── tests/
    └── test_python_repo.py         # Stdlib + package verification suite
```

## Quick Start

1. **Run the full 50-frame analytical + benchmark pipeline**:
   ```bash
   python3 python/graphene_ff_discovery.py --coords public/data/stem_coords.json
   ```

2. **Run the provider-independent MACE-MCP LLM agent** (nothing preconfigured; select frames, sites, or `--all-frames`):
   ```bash
   # Gemini
   export GEMINI_API_KEY="..."
   python3 python/agentic_mace_loop.py --provider gemini --model gemini-3.5-flash-lite --frame 0

   # OpenAI-Compatible (OpenAI, OpenRouter, DeepSeek, Groq, vLLM)
   export OPENAI_API_KEY="..."
   python3 python/agentic_mace_loop.py --provider openai_compatible --model gpt-4o --base-url https://api.openai.com/v1 --all-frames

   # Anthropic Claude
   export ANTHROPIC_API_KEY="..."
   python3 python/agentic_mace_loop.py --provider anthropic --model claude-3-7-sonnet-latest --frame 0

   # Local Ollama
   python3 python/agentic_mace_loop.py --provider ollama --model qwen2.5:14b --base-url http://localhost:11434 --frame 0
   ```

3. **Run Python unit tests**:
   ```bash
   python3 -m unittest discover -s python/tests
   ```
