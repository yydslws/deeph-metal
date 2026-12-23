# T10 Offline Route B First-Order Response & Route D k-Sampling Variance Report

- **Split / Guard**: `router_dev` ONLY (`locked_test` strictly unread via `load_split_ids(..., allow_locked_test=False)`)
- **FP64 Bloch k-mesh**: `6x6x6` (`216` k-points)
- **Smearing temperatures**: `25 meV, 100 meV`
- **Residual scale sweep**: `alpha in [0.1, 0.25, 0.5, 1.0, 2.0]`
- **Route D k-budget**: `n_train_k = 4` (`300` MC trials + exact analytical HT variance)
- **Runtime**: `52.7 s`

## Model Residuals: `mp12k-AdamW` (N = 20: 10 simple + 10 d-band metals, median `||dA||_2 = 15388.16 meV`)

### 1. First-Order `G_mn * (B - Delta_mu I)` vs Exact Re-Diagonalized `Delta f_tau` (Global Gauge Removed per §4.B)

| tau | alpha | Rel Err (shared `Delta_mu`) | Rel Err (`Delta_mu = 0`, gauge-aligned) | Cos Sim (shared) | Cos Sim (`Delta_mu=0`, aligned) | `|Delta_mu_1st - exact|` (meV) |
|---|---:|---:|---:|---:|---:|---:|
| `25meV` | `0.1` | 1.05% | 2799.14% | 1.0000 | 0.0585 | 0.0135 |
| `25meV` | `0.25` | 2.62% | 2747.16% | 0.9997 | 0.0600 | 0.0830 |
| `25meV` | `0.5` | 5.21% | 2619.49% | 0.9988 | 0.0634 | 0.3188 |
| `25meV` | `1` | 11.11% | 2623.97% | 0.9945 | 0.0692 | 1.3207 |
| `25meV` | `2` | 26.40% | 1973.96% | 0.9790 | 0.0798 | 10.7605 |
| `100meV` | `0.1` | 0.78% | 1335.70% | 1.0000 | 0.0966 | 0.0105 |
| `100meV` | `0.25` | 1.96% | 1330.73% | 0.9998 | 0.0970 | 0.0658 |
| `100meV` | `0.5` | 3.96% | 1321.59% | 0.9993 | 0.0974 | 0.2644 |
| `100meV` | `1` | 8.12% | 1298.62% | 0.9971 | 0.0974 | 1.0696 |
| `100meV` | `2` | 17.06% | 809.24% | 0.9884 | 0.1230 | 6.5286 |

### 2. Route D Offline k-Sampling Variance at `n_train_k = 4` (§4.D)

| Strategy | Median Var Ratio vs `uniform` | Mean Var Ratio vs `uniform` | Median Rel Std | Mean MC Rel Bias |
|---|---:|---:|---:|---:|
| `uniform` | **1.000x** | 1.000x | 37.0% | 3.68% |
| `fermi_importance` | **2.730x** | 12.851x | 69.3% | 2.85% |
| `residual_weighted` | **0.093x** | 0.194x | 12.8% | 0.51% |
| `mixed` | **0.390x** | 1.924x | 29.6% | 1.15% |

## Model Residuals: `mp12k-A-prefix-routing` (N = 20: 10 simple + 10 d-band metals, median `||dA||_2 = 11783.10 meV`)

### 1. First-Order `G_mn * (B - Delta_mu I)` vs Exact Re-Diagonalized `Delta f_tau` (Global Gauge Removed per §4.B)

| tau | alpha | Rel Err (shared `Delta_mu`) | Rel Err (`Delta_mu = 0`, gauge-aligned) | Cos Sim (shared) | Cos Sim (`Delta_mu=0`, aligned) | `|Delta_mu_1st - exact|` (meV) |
|---|---:|---:|---:|---:|---:|---:|
| `25meV` | `0.1` | 0.49% | 557.59% | 1.0000 | 0.2389 | 0.0043 |
| `25meV` | `0.25` | 1.24% | 562.70% | 0.9999 | 0.2392 | 0.0270 |
| `25meV` | `0.5` | 2.50% | 572.00% | 0.9997 | 0.2387 | 0.1095 |
| `25meV` | `1` | 5.08% | 593.43% | 0.9988 | 0.2329 | 0.4524 |
| `25meV` | `2` | 10.12% | 646.55% | 0.9953 | 0.2281 | 2.0485 |
| `100meV` | `0.1` | 0.42% | 373.68% | 1.0000 | 0.3250 | 0.0031 |
| `100meV` | `0.25` | 1.05% | 373.40% | 0.9999 | 0.3246 | 0.0192 |
| `100meV` | `0.5` | 2.11% | 372.93% | 0.9998 | 0.3240 | 0.0781 |
| `100meV` | `1` | 4.23% | 371.93% | 0.9992 | 0.3226 | 0.3219 |
| `100meV` | `2` | 8.38% | 369.76% | 0.9970 | 0.3194 | 1.3568 |

### 2. Route D Offline k-Sampling Variance at `n_train_k = 4` (§4.D)

| Strategy | Median Var Ratio vs `uniform` | Mean Var Ratio vs `uniform` | Median Rel Std | Mean MC Rel Bias |
|---|---:|---:|---:|---:|
| `uniform` | **1.000x** | 1.000x | 56.7% | 5.14% |
| `fermi_importance` | **1.089x** | 6.317x | 66.3% | 2.41% |
| `residual_weighted` | **0.058x** | 0.117x | 13.5% | 0.66% |
| `mixed` | **0.148x** | 0.894x | 25.1% | 1.37% |

