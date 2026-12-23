# T05–T07 / Route A & C Offline Evaluation Summary

- **Merged rows**: `400` (`400` valid, `0` failed — zero silently dropped)
- **Primary spectral metric mode**: `band_edge_max_error_meV`
- **Tolerance**: `10 meV`
- **Merged CSV**: `/data/run01/sczd420/work/LiWensheng/deeph-metal/runs/t05_t07_mos2/reports_underfit_to_balanced/results.csv`

## 0. Gapped Semiconductor Band-Edge Summary (§3.3)

| Action | n | Mean H-MAE aligned (meV) | Mean VBM err (meV) | Mean CBM err (meV) | Mean Band-Gap err (meV) | Mean Max-Edge err (meV) | Mean Full-Band MAE (meV) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `balanced_K1` | 100 | 0.547 | 1.304 | 1.246 | 2.512 | 1.639 | 16.394 |
| `model_E_K1` | 100 | 0.164 | 0.270 | 0.282 | 0.513 | 0.351 | 6.222 |
| `model_G_K1` | 100 | 0.125 | 0.157 | 0.227 | 0.344 | 0.253 | 3.642 |
| `underfit_K1` | 100 | 2.295 | 5.864 | 6.019 | 9.729 | 8.440 | 156.087 |

## 1. T06 Counterexamples & Mechanism Regression
- Valid rows: `400`, Low-H-MAE threshold: `0.291 meV`, Spearman(H-MAE, E_W): `0.887`
- Counterexamples (low H-MAE & E_W > tol): `0` (well-conditioned S: `0`, ill-conditioned S: `0`)
- Mechanism OLS status: `insufficient_samples` (`n=0`, `R^2=nan`)

## 2. T07 / T09 Upgrade Replay & Route A Gate (§4.A)
- Paired structures (`underfit_K1` -> `balanced_K1`): `n=100`
- 4-cell counts: **fixable=29**, **unfixable=0**, **harmed=0**, **already_ok=71**
- `r_a=0.290`, `r_b=0.000`, `p_fix - p_harm=+0.290`, mean continuous gain `E_a - E_b = +6.801 meV`
- **Route A Gate**: `FAIL` — `oracle_below_gate: best_rel_red=0.0%, best_abs_drop=0.00pp, best_time_saving=0.0%`

## 3. T11 / Route C Routing, Calibration & Parent-Grouped Bootstrap (§6.2)
- Status: `ok`
- Paired parent-grouped bootstrap (`E_a - E_b`, 2000 resamples, `n_groups=100`): `+6.801 meV` (95% CI `[+5.922, +7.677]`, `exploratory_only=False`)
- Independent calibration (`target_risk=5.00%`): coverage=`0.000`, selective_risk=`nan`, one-sided 95% UB=`nan` (group UB=`nan`)

## 4. §6.3 Figures Manifest
- `fig1_hmae_vs_ew`: `missing_data` (No valid rows with finite H_MAE and E_W_meV in results.csv.)
- `fig2_gaps_vs_error`: `missing_data` (Missing cluster gap diagnostics (`intra_gap_min_meV`, `inter_gap_min_meV`).
Pass --details-json from evaluator.py (T05/T06 perturbation study).)
- `fig3_e2_vs_e8`: `missing_data` (No paired structures with both K=2 and K=8 rows found in results.csv (requires T07/T09).)
- `fig4_cost_vs_risk`: `missing_data` (Requires >= 2 distinct actions/policies in results.csv to compare cost-risk trade-offs (found 0).)
- `fig5_divergence_signals`: `missing_data` (No finite D_M, D_PP, or D_PQ values in results.csv (requires multi-step loop / T08-T11).)
- `fig6_failure_cases`: `missing_data` (Missing zoomed k-path band arrays (`case_studies_json` not provided).)
