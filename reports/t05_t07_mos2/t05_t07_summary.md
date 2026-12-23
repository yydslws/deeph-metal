# P0 MoS₂-500 Offline T05–T07 & Route C Summary

- **Dataset**: `MoS2_train` (`n = 100`: `60 router_dev` + `40 calibration`, **0 `locked_test` rows**; 75 atoms, `N_ao = 1125`, `occupation = 650`, `2×2×1` k-mesh, FP64 Bloch eigensolve, `deeph-1.0.6` on RTX 4090s).
- **Semiconductor gap check (§3.3)**: All 100 structures are gapped semiconductors (`E_g ∈ [1.391, 1.676]` eV), so metallic `|e*| <= 0.25 eV` window `E_W_meV` is honestly `NaN` in `results.csv`; per §3.3 we report **VBM error, CBM error, Band-Gap error, Max-Edge error `max(VBM, CBM)`, and Full-Band MAE**.

## 1. T05 Capacity Ladder (`outputs_underfit` → `balanced` → `E` → `G`)

| Action | Aligned H-MAE (meV) | VBM err (meV) | CBM err (meV) | Band-Gap err (meV) | Max-Edge err (meV) | P95 Edge (meV) | Full-Band MAE (meV) | Edge >10 meV | Edge >5 meV | Infer ms/struct | Spearman(`D_M`, Edge) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `underfit` | `2.295` | `5.86` | `6.02` | `9.73` | **`8.44`** | `17.72` | `156.09` | `29.0%` | `78.0%` | `2533` | `0.406` |
| `balanced` | `0.547` | `1.30` | `1.25` | `2.51` | **`1.64`** | `2.60` | `16.39` | `0.0%` | `0.0%` | `1762` | `0.055` |
| `model_E` | `0.164` | `0.27` | `0.28` | `0.51` | **`0.35`** | `0.64` | `6.22` | `0.0%` | `0.0%` | `1936` | `0.040` |
| `model_G` | `0.125` | `0.16` | `0.23` | `0.34` | **`0.25`** | `0.56` | `3.64` | `0.0%` | `0.0%` | `2654` | `0.697` |

## 2. T07 Two-Model Upgrade Replay (Max-Edge Error, 2000-Resample Parent-Grouped Bootstrap)

| Upgrade Pair | @10 meV (fix / unfix / harm / ok) | @10 meV Risk | @10 meV Seq Gate | @10 meV Inc Gate | @5 meV (fix / unfix / harm / ok) | Mean Gain (meV, 95% CI) |
|---|---|---|---|---|---|---|
| `underfit_to_balanced` | `29/0/0/71` | `29% -> 0%` | `FAIL` | `FAIL` | `78/0/0/22` | `+6.80 [+5.92, +7.68]` |
| `underfit_to_model_G` | `29/0/0/71` | `29% -> 0%` | `FAIL` | `PASS` | `78/0/0/22` | `+8.19 [+7.32, +9.06]` |
| `balanced_to_model_G` | `0/0/0/100` | `0% -> 0%` | `FAIL` | `FAIL` | `0/0/0/100` | `+1.39 [+1.24, +1.53]` |
| `model_E_to_model_G` | `0/0/0/100` | `0% -> 0%` | `FAIL` | `FAIL` | `0/0/0/100` | `+0.10 [+0.05, +0.14]` |

## 3. §6.3 Figures Manifest (`reports/t05_t07_mos2/figures/`)
- `fig1_hmae_vs_ew`: `rendered` (ok)
- `fig2_gaps_vs_error`: `missing_data` (Missing cluster gap diagnostics (`intra_gap_min_meV`, `inter_gap_min_meV`).
Pass --details-json from evaluator.py (T05/T06 perturbation study).)
- `fig3_e2_vs_e8`: `missing_data` (No paired structures with both K=2 and K=8 rows found in results.csv (requires T07/T09).)
- `fig4_cost_vs_risk`: `rendered` (ok)
- `fig5_divergence_signals`: `rendered` (ok)
- `fig6_failure_cases`: `missing_data` (Missing zoomed k-path band arrays (`case_studies_json` not provided).
Worst observed structures in results.csv: 923 (26.80 meV), 940 (23.15 meV), 627 (21.67 meV))
