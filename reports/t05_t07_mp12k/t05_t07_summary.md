# T05–T07 & Route A/C Report — mp12k

- Structures evaluated per model: `153` (`router_dev=92`, `calibration=61`, `locked_test=0` unread)
- Wall time (FP64 spectral eval + analysis): `468.13 s`

## 1. T05 Model Summary (Near-Fermi $W=0.25$ eV, $\delta=10$ meV)

| Action | Valid | Raw H-MAE (meV) | Aligned H-MAE (meV) | Mean $E_W$ (meV) | Median $E_W$ (meV) | Mean $E_{95}$ (meV) | Fail $>10$ meV | Fail $>5$ meV | Fail $>20$ meV | Infer ms/struct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `adamw` | 153/153 | 99.132 | 0.788 | 10.18 | 5.59 | 22.30 | 23.5% | 56.2% | 9.2% | 720.7 |
| `d128` | 153/153 | 99.114 | 0.499 | 6.14 | 3.23 | 13.56 | 9.2% | 26.8% | 3.3% | 717.4 |
| `prefix` | 153/153 | 99.105 | 0.477 | 5.93 | 2.99 | 12.54 | 7.8% | 24.8% | 3.9% | 717.5 |
| `lbase` | 153/153 | 99.104 | 0.494 | 6.50 | 3.35 | 13.87 | 8.5% | 28.8% | 3.3% | 732.9 |

## 2. T06 Counterexamples & Mechanism OLS
- All-models Spearman(H-MAE, $E_W$): `0.619`; Counterexamples (low H-MAE & $E_W > 10$ meV): `5` (well-conditioned S: `5`, ill-conditioned S: `0`)
- `prefix`-only Spearman(H-MAE, $E_W$): `0.576`; Counterexamples: `1` (well-conditioned S: `1`)
- Mechanism OLS: `status=ok`, `n=544`, `R^2=0.164`

## 3. T07 Upgrade Replay & Route A Oracle Upper Bound (§4.A)

| Upgrade Pair | $n$ | Fixable | Unfixable | Harmed | Already OK | $r_a$ | $r_b$ | $p_{fix}-p_{harm}$ | Mean $E_a-E_b$ (meV) | Route A Gate (Seq) | Route A Gate (Inc) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `adamw_to_prefix` | 153 | 24 | 12 | 0 | 117 | 23.5% | 7.8% | +15.7% | +4.25 | FAIL | FAIL |
| `d128_to_prefix` | 153 | 4 | 10 | 2 | 137 | 9.2% | 7.8% | +1.3% | +0.22 | FAIL | FAIL |
| `adamw_to_lbase` | 153 | 24 | 12 | 1 | 116 | 23.5% | 8.5% | +15.0% | +3.68 | FAIL | FAIL |

## 4. T11 / Route C Selective Risk-Coverage (Calibrated on `calibration`, Evaluated on `router_dev`)
- **`adamw`** (score=`disagree_adamw_d128_meV`, dev base fail=`23.9%`, Spearman(disagree, $E_W$)=`0.481`, Spearman($\log\kappa(S)$, $E_W$)=`0.051`):
  - Disagreement @5% target: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
  - Disagreement @10% target: coverage=`43.5%`, sel_risk=`10.0%`, 95% UB=`21.4%`
  - $\kappa(S)$ baseline @5% target: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
- **`d128`** (score=`disagree_d128_prefix_meV`, dev base fail=`9.8%`, Spearman(disagree, $E_W$)=`0.386`, Spearman($\log\kappa(S)$, $E_W$)=`0.110`):
  - Disagreement @5% target: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
  - Disagreement @10% target: coverage=`46.7%`, sel_risk=`4.7%`, 95% UB=`13.9%`
  - $\kappa(S)$ baseline @5% target: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
- **`prefix`** (score=`disagree_prefix_lbase_meV`, dev base fail=`7.6%`, Spearman(disagree, $E_W$)=`0.351`, Spearman($\log\kappa(S)$, $E_W$)=`0.077`):
  - Disagreement @5% target: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
  - Disagreement @10% target: coverage=`52.2%`, sel_risk=`4.2%`, 95% UB=`12.5%`
  - $\kappa(S)$ baseline @5% target: coverage=`0.0%`, sel_risk=`nan%`, 95% UB=`nan%`
