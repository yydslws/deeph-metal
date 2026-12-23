# T05–T07 & Route A/C Report — opend

- Structures evaluated per model: `60` (`router_dev=39`, `calibration=21`, `locked_test=0` unread)
- Wall time (FP64 spectral eval + analysis): `251.14 s`

## 1. T05 Model Summary (Near-Fermi $W=0.25$ eV, $\delta=10$ meV)

| Action | Valid | Raw H-MAE (meV) | Aligned H-MAE (meV) | Mean $E_W$ (meV) | Median $E_W$ (meV) | Mean $E_{95}$ (meV) | Fail $>10$ meV | Fail $>5$ meV | Fail $>20$ meV | Infer ms/struct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `adamw` | 60/60 | 212.206 | 119.401 | 904.65 | 573.70 | 2089.40 | 100.0% | 100.0% | 100.0% | 1129.7 |
| `d128` | 60/60 | 218.001 | 114.274 | 204.44 | 159.54 | 496.35 | 100.0% | 100.0% | 100.0% | 1148.9 |
| `prefix` | 60/60 | 218.045 | 114.263 | 206.91 | 148.60 | 494.41 | 100.0% | 100.0% | 100.0% | 1151.0 |
| `lbase` | 60/60 | 218.533 | 114.620 | 330.10 | 171.04 | 858.65 | 100.0% | 100.0% | 100.0% | 1167.3 |

## 2. T06 Counterexamples & Mechanism OLS
- All-models Spearman(H-MAE, $E_W$): `0.169`; Counterexamples (low H-MAE & $E_W > 10$ meV): `120` (well-conditioned S: `120`, ill-conditioned S: `0`)
- `prefix`-only Spearman(H-MAE, $E_W$): `0.225`; Counterexamples: `30` (well-conditioned S: `30`)
- Mechanism OLS: `status=ok`, `n=196`, `R^2=0.023`

## 3. T07 Upgrade Replay & Route A Oracle Upper Bound (§4.A)

| Upgrade Pair | $n$ | Fixable | Unfixable | Harmed | Already OK | $r_a$ | $r_b$ | $p_{fix}-p_{harm}$ | Mean $E_a-E_b$ (meV) | Route A Gate (Seq) | Route A Gate (Inc) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `adamw_to_prefix` | 60 | 0 | 60 | 0 | 0 | 100.0% | 100.0% | +0.0% | +697.74 | FAIL | FAIL |
| `d128_to_prefix` | 60 | 0 | 60 | 0 | 0 | 100.0% | 100.0% | +0.0% | -2.47 | FAIL | FAIL |
| `adamw_to_lbase` | 60 | 0 | 60 | 0 | 0 | 100.0% | 100.0% | +0.0% | +574.55 | FAIL | FAIL |

## 4. T11 / Route C Selective Risk-Coverage (Calibrated on `calibration`, Evaluated on `router_dev`)
- **`adamw`** (score=`disagree_adamw_d128_meV`, dev base fail=`100.0%`, Spearman(disagree, $E_W$)=`0.054`, Spearman($\log\kappa(S)$, $E_W$)=`-0.105`):
  - Disagreement @5% target: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
  - Disagreement @10% target: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
  - $\kappa(S)$ baseline @5% target: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
- **`d128`** (score=`disagree_d128_prefix_meV`, dev base fail=`100.0%`, Spearman(disagree, $E_W$)=`0.227`, Spearman($\log\kappa(S)$, $E_W$)=`0.093`):
  - Disagreement @5% target: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
  - Disagreement @10% target: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
  - $\kappa(S)$ baseline @5% target: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
- **`prefix`** (score=`disagree_prefix_lbase_meV`, dev base fail=`100.0%`, Spearman(disagree, $E_W$)=`-0.089`, Spearman($\log\kappa(S)$, $E_W$)=`-0.151`):
  - Disagreement @5% target: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
  - Disagreement @10% target: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
  - $\kappa(S)$ baseline @5% target: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
