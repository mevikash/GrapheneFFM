# Reference data provenance

## MACE values: recomputed in this repo

Every MACE-MP-0 value in these files (Morse fits and scans, Hessian stiffness, `structures.mace`, the `mace` /
`mace_dev_pct` literature columns) was written by `python -m graphene_lab.mace_reference apply` from
`python/mace_reference/results.json`, produced by `python -m graphene_lab.mace_reference run`.
Reproduce and check with `python -m graphene_lab.mace_reference compare <your results.json>` (see python/README.md).

- results.json sha256: ea6bdf27b2793102c596edb445de9a64afc96bf3560353399d32a3a13cef41ba (generated 2026-12-18T05:15:56Z)
- model: https://github.com/ACEsuit/mace-mp/releases/download/mace_mp_0/2023-12-03-mace-128-L1_epoch-199.model
- model sha256: 01bfe22100139f424713cf921144e5509cbe353d67aa9fa1be9c6e1e0ed35845
- float64, cuda; versions: torch 2.9.0+cu129, mace-torch 0.3.17, e3nn 0.4.4, ase 3.30.0, numpy 2.5.5, scipy 1.18.1
- comparison with the previous values: python/mace_reference/diff_vs_previous.md

## Not recomputed (original reference export, copied by scripts/sync_reference_data.sh on 2026-12-17)

- All Tersoff columns (tersoff, tersoff_dev_pct, law rows with method=tersoff, structures.tersoff, structures.vff)
- step6 'MACE + measured noise' statistics (step6M, labels, edges.bulk/pentagon mace, shells, hists)
- STEM-derived quantities (calibration, noise, obs_inputs, dynamics, disp_hist, roleB)
- Validation-table rows built on step6 statistics, roleA or roleB (the static MACE rows are rewritten from results.json)

The original export's data.json sha256 was 99ecf1317e627433771f88fbca0109315bc56b8175e5f3e8f77fb4a4801e215b.
