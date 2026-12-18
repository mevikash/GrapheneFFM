# Recomputed MACE values vs the original reference export

New: `results.json` (2026-12-18T05:15:56Z, 20231203mace128L1_epoch199model, float64, cuda). Old: the values previously in `src/data/reference/` (copied from an external project with no recorded protocol).

| quantity | old | new | Δ | Δ% | |
|---|---:|---:|---:|---:|---|
| lattice_a_A | — | 2.4707 | | | |
| CC_bulk_A | 1.4265 | 1.4265 | -0.0000 | -0.00 |  |
| youngs_2d_N_m | 267.3284 | 266.8805 | -0.4479 | -0.17 |  |
| poisson | 0.3472 | 0.3467 | -0.0005 | -0.14 |  |
| phonon_gamma_max_meV | 173.6522 | 154.5227 | -19.1295 | -11.02 | **> 1 %** |
| phonon_grid_max_meV | — | 173.3585 | | | |
| SiC3_SiC_3D_A | 1.8040 | 1.8043 | +0.0003 | +0.02 |  |
| SiC3_SiC_proj_A | 1.5900 | 1.5905 | +0.0005 | +0.03 |  |
| SiC3_SiC_proj_norm_A | 1.5829 | 1.5833 | +0.0004 | +0.02 |  |
| SiC3_si_height_A | 1.7149 | 1.6810 | -0.0339 | -1.98 | **> 1 %** |
| SiC3_dz_nbrs_A | 0.8520 | 0.8520 | -0.0000 | -0.00 |  |
| morse_CC_r0_A | 1.4276 | 1.4281 | +0.0005 | +0.03 |  |
| morse_CC_a_per_A | 1.2187 | 1.1742 | -0.0445 | -3.65 | **> 1 %** |
| morse_CC_De_eV | 11.1217 | 11.8120 | +0.6903 | +6.21 | **> 1 %** |
| morse_CC_k_eV_A2 | 33.0341 | 32.5695 | -0.4646 | -1.41 | **> 1 %** |
| morse_SiC_r0_A | 1.8043 | 1.8043 | +0.0000 | +0.00 |  |
| morse_SiC_a_per_A | 1.5148 | 1.5202 | +0.0054 | +0.36 |  |
| morse_SiC_De_eV | 3.8186 | 3.7956 | -0.0230 | -0.60 |  |
| morse_SiC_k_eV_A2 | 17.5242 | 17.5442 | +0.0200 | +0.11 |  |
| hessian_pristine_CC_3D | 29.2892 | 29.2655 | -0.0237 | -0.08 |  |
| hessian_SiC3_CC_3D | 29.2055 | 29.1874 | -0.0181 | -0.06 |  |
| hessian_SiC3_CC_first_shell | — | 30.3850 | | | |
| hessian_SiC3_SiC_3D | 16.9972 | 16.9852 | -0.0120 | -0.07 |  |
| hessian_SiC3_SiC_proj | 5.4550 | 5.4655 | +0.0105 | +0.19 |  |
| SiC4_SiC_A | 1.9017 | 1.9014 | -0.0003 | -0.02 |  |
| SiC4_corrugation_A | 0.0230 | 0.0018 | -0.0212 | -92.23 | **> 1 %** |
| SiC4_dE_corr_flat_eV | 0.0004 | 0.0000 | -0.0004 | -94.89 | **> 1 %** |
| edge_zigzag_SiC_A | 1.8225 | 1.8229 | +0.0004 | +0.02 |  |
| edge_pentagon_SiC_A | 1.8468 | 1.8366 | -0.0102 | -0.55 |  |
| edge_pentagon_CSiC_deg | 97.9254 | 96.0654 | -1.8600 | -1.90 | **> 1 %** |
| ratio_morse_SiC_CC | 0.5305 | 0.5387 | +0.0082 | +1.54 | **> 1 %** |
| ratio_hessian_SiC_CC | 0.5820 | 0.5819 | -0.0001 | -0.01 |  |
