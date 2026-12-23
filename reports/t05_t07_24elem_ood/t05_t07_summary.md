# T05–T07 & Route A/C Report — ood24

- Structures evaluated per model: `100` (`router_dev=60`, `calibration=40`, `locked_test=0` unread)
- Wall time (FP64 spectral eval + analysis): `148.37 s`

## 1. T05 Model Summary (Near-Fermi $W=0.25$ eV, $\delta=10$ meV)

| Action | Valid | Raw H-MAE (meV) | Aligned H-MAE (meV) | Mean $E_W$ (meV) | Median $E_W$ (meV) | Mean $E_{95}$ (meV) | Fail $>10$ meV | Fail $>5$ meV | Fail $>20$ meV | Infer ms/struct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `adamw` | 94/100 | 94.724 | 4.788 | 30.18 | 6.62 | 65.38 | 36.2% | 75.5% | 23.4% | 860.4 |
| `d128` | 94/100 | 94.885 | 4.679 | 22.36 | 4.12 | 44.75 | 21.3% | 38.3% | 16.0% | 856.9 |
| `prefix` | 94/100 | 94.703 | 4.883 | 22.48 | 3.87 | 43.86 | 20.2% | 40.4% | 18.1% | 943.5 |
| `lbase` | 94/100 | 96.027 | 11.291 | 31.48 | 4.17 | 63.63 | 26.6% | 39.4% | 24.5% | 1020.2 |

## 2. T06 Counterexamples & Mechanism OLS
- All-models Spearman(H-MAE, $E_W$): `0.739`; Counterexamples (low H-MAE & $E_W > 10$ meV): `0` (well-conditioned S: `0`, ill-conditioned S: `0`)
- `prefix`-only Spearman(H-MAE, $E_W$): `0.603`; Counterexamples: `0` (well-conditioned S: `0`)
- Mechanism OLS: `status=ok`, `n=344`, `R^2=0.584`

## 3. T07 Upgrade Replay & Route A Oracle Upper Bound (§4.A)

| Upgrade Pair | $n$ | Fixable | Unfixable | Harmed | Already OK | $r_a$ | $r_b$ | $p_{fix}-p_{harm}$ | Mean $E_a-E_b$ (meV) | Route A Gate (Seq) | Route A Gate (Inc) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `adamw_to_prefix` | 94 | 16 | 18 | 1 | 59 | 36.2% | 20.2% | +16.0% | +7.69 | FAIL | PASS |
| `d128_to_prefix` | 94 | 2 | 18 | 1 | 73 | 21.3% | 20.2% | +1.1% | -0.12 | FAIL | FAIL |
| `adamw_to_lbase` | 94 | 11 | 23 | 2 | 58 | 36.2% | 26.6% | +9.6% | -1.30 | FAIL | FAIL |

## 4. T11 / Route C Selective Risk-Coverage (Calibrated on `calibration`, Evaluated on `router_dev`)
- **`adamw`** (score=`disagree_adamw_d128_meV`, dev base fail=`35.0%`, Spearman(disagree, $E_W$)=`nan`, Spearman($\log\kappa(S)$, $E_W$)=`nan`):
  - Disagreement @5% target: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
  - Disagreement @10% target: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
  - $\kappa(S)$ baseline @5% target: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
- **`d128`** (score=`disagree_d128_prefix_meV`, dev base fail=`21.7%`, Spearman(disagree, $E_W$)=`nan`, Spearman($\log\kappa(S)$, $E_W$)=`nan`):
  - Disagreement @5% target: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
  - Disagreement @10% target: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
  - $\kappa(S)$ baseline @5% target: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
- **`prefix`** (score=`disagree_prefix_lbase_meV`, dev base fail=`21.7%`, Spearman(disagree, $E_W$)=`nan`, Spearman($\log\kappa(S)$, $E_W$)=`nan`):
  - Disagreement @5% target: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
  - Disagreement @10% target: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
  - $\kappa(S)$ baseline @5% target: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`

## 5. Finite-Filtered Route C Selective Risk-Coverage (Excluding 6 Empty-Window Intermetallics)

- **`adamw`** (`n_cal=36`, `n_dev=58`, base fail=`36.2%`, Spearman(disagree, $E_W$)=**`0.846`** vs $\log\kappa(S)$=`-0.472`):
  - Disagreement @15% target UB: coverage=**`0.0%`**, sel_risk=**`nan%`**, 95% UB=`nan%`
  - $\kappa(S)$ baseline @15% target UB: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
- **`d128`** (`n_cal=36`, `n_dev=58`, base fail=`22.4%`, Spearman(disagree, $E_W$)=**`0.682`** vs $\log\kappa(S)$=`-0.542`):
  - Disagreement @15% target UB: coverage=**`67.2%`**, sel_risk=**`0.0%`**, 95% UB=`7.4%`
  - $\kappa(S)$ baseline @15% target UB: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
- **`prefix`** (`n_cal=36`, `n_dev=58`, base fail=`22.4%`, Spearman(disagree, $E_W$)=**`0.586`** vs $\log\kappa(S)$=`-0.380`):
  - Disagreement @15% target UB: coverage=**`67.2%`**, sel_risk=**`0.0%`**, 95% UB=`7.4%`
  - $\kappa(S)$ baseline @15% target UB: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
