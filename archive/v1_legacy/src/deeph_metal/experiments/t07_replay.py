"""T07 & T09 two-action upgrade replay, exact oracle allocation upper bound, fixed-mix envelope, and Route A gate.

Implements §4.A and §5 T07 / T09:
- 4-cell table `[fixable, unfixable, harmed, already_ok]`
- Net probability gain `p_fix - p_harm` (may be negative) and continuous gain `E_a - E_b`
- Exact oracle allocation upper bound without waiving base action-a cost:
  - Equal-cost sorting AND heterogeneous-cost exact 0-1 knapsack DP
- Input-independent fixed-strategy randomized mixture lower convex hull
- Route A §4 pass/fail gate: >= 20% relative failure reduction AND >= 2 pp absolute drop
  at matched real cost, OR >= 20% time saving at equal risk.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass
class PairedActionRecord:
    """Per-structure paired outputs for cheap action `a` and upgraded action `b`."""

    structure_id: str
    parent_id: str
    E_a: float
    E_b: float
    cost_a: float
    cost_b: float
    upgrade_delta_cost: float | None = None
    material: str = "unknown"
    seed: int = 0

    def delta_cost(self, cost_mode: str = "sequential") -> float:
        """Incremental cost to upgrade from `a` to `b` after already paying `cost_a`.

        - `sequential` (default, §4.A conservative 2+8 rule): pay full `cost_b` on top of `cost_a`.
        - `incremental` (prefix/cached trajectory): pay `max(0, cost_b - cost_a)`.
        """
        if self.upgrade_delta_cost is not None:
            return max(0.0, float(self.upgrade_delta_cost))
        if cost_mode == "sequential":
            return max(0.0, float(self.cost_b))
        if cost_mode == "incremental":
            return max(0.0, float(self.cost_b) - float(self.cost_a))
        raise ValueError(f"Unsupported cost_mode: {cost_mode!r}")


def pair_results_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    action_a: tuple[str, int] = ("loop", 2),
    action_b: tuple[str, int] = ("loop", 8),
    cost_col: str = "total_ms",
) -> list[PairedActionRecord]:
    """Pair rows from `results.csv` matching `(structure_id, seed)` across two `(action, K)` settings."""
    bucket_a: dict[tuple[str, int], Mapping[str, Any]] = {}
    bucket_b: dict[tuple[str, int], Mapping[str, Any]] = {}
    for r in rows:
        if str(r.get("failure_reason", "")).strip():
            continue
        act = str(r.get("action", ""))
        K = int(float(r.get("K", 1)))
        key = (str(r.get("structure_id", "")), int(float(r.get("seed", 0))))
        if (act, K) == action_a:
            bucket_a[key] = r
        elif (act, K) == action_b:
            bucket_b[key] = r

    paired: list[PairedActionRecord] = []
    for key in sorted(set(bucket_a.keys()) & set(bucket_b.keys())):
        ra, rb = bucket_a[key], bucket_b[key]
        ea = float(ra.get("E_W_meV", float("nan")))
        eb = float(rb.get("E_W_meV", float("nan")))
        ca = float(ra.get(cost_col, float("nan")))
        cb = float(rb.get(cost_col, float("nan")))
        if not (np.isfinite(ea) and np.isfinite(eb) and np.isfinite(ca) and np.isfinite(cb)):
            continue
        paired.append(
            PairedActionRecord(
                structure_id=key[0],
                parent_id=str(ra.get("parent_id", key[0])),
                E_a=ea,
                E_b=eb,
                cost_a=ca,
                cost_b=cb,
                material=str(ra.get("material", "unknown")),
                seed=key[1],
            )
        )
    return paired


def compute_four_cell_table(
    records: Sequence[PairedActionRecord],
    *,
    tolerance_meV: float = 10.0,
) -> dict[str, Any]:
    """Compute the §5 T07 / §4.A four-cell table and net gains."""
    n = len(records)
    if n == 0:
        return {
            "n": 0,
            "tolerance_meV": float(tolerance_meV),
            "counts": {"fixable": 0, "unfixable": 0, "harmed": 0, "already_ok": 0},
            "r_a": float("nan"),
            "r_b": float("nan"),
            "p_fix": float("nan"),
            "p_harm": float("nan"),
            "net_prob_gain": float("nan"),
            "mean_continuous_gain_meV": float("nan"),
            "median_continuous_gain_meV": float("nan"),
        }

    ea = np.array([r.E_a for r in records], dtype=np.float64)
    eb = np.array([r.E_b for r in records], dtype=np.float64)
    tol = float(tolerance_meV)
    bad_a = ea > tol
    bad_b = eb > tol

    n_fix = int(np.sum(bad_a & (~bad_b)))
    n_unfix = int(np.sum(bad_a & bad_b))
    n_harm = int(np.sum((~bad_a) & bad_b))
    n_ok = int(np.sum((~bad_a) & (~bad_b)))
    gains = ea - eb

    p_fix = n_fix / n
    p_harm = n_harm / n
    return {
        "n": n,
        "tolerance_meV": tol,
        "counts": {
            "fixable": n_fix,
            "unfixable": n_unfix,
            "harmed": n_harm,
            "already_ok": n_ok,
        },
        "r_a": float(np.mean(bad_a)),
        "r_b": float(np.mean(bad_b)),
        "p_fix": float(p_fix),
        "p_harm": float(p_harm),
        "net_prob_gain": float(p_fix - p_harm),
        "mean_continuous_gain_meV": float(np.mean(gains)),
        "median_continuous_gain_meV": float(np.median(gains)),
    }


def solve_exact_knapsack_01(
    values: np.ndarray,
    costs: np.ndarray,
    budget: float,
    *,
    cost_resolution: int = 1000,
) -> tuple[float, float, list[int]]:
    """Solve exact 0-1 knapsack max sum(v_i x_i) s.t. sum(c_i x_i) <= budget via integer-scaled DP.

    Only items with `v_i > 0` are considered. If all costs are already integer (within 1e-9),
    uses unit scale=1; otherwise scales costs to integer units of `budget / cost_resolution`
    (rounding costs UP so budget is strictly respected).
    """
    v = np.asarray(values, dtype=np.float64)
    c = np.asarray(costs, dtype=np.float64)
    B = float(budget)
    if B < 0.0 or v.size == 0:
        return 0.0, 0.0, []

    pos_idx = [i for i in range(v.size) if v[i] > 0.0 and c[i] <= B + 1e-12]
    if not pos_idx:
        return 0.0, 0.0, []

    # Fast exact path: zero-cost positive-value items are always taken
    free_idx = [i for i in pos_idx if c[i] <= 1e-12]
    paid_idx = [i for i in pos_idx if c[i] > 1e-12]
    if not paid_idx:
        return float(np.sum(v[free_idx])), 0.0, free_idx

    # Fast exact path: unit/equal values -> ascending cost sort is strictly optimal!
    paid_vals = v[paid_idx]
    if np.allclose(paid_vals, paid_vals[0], rtol=1e-12, atol=1e-12):
        order = sorted(paid_idx, key=lambda i: (c[i], -v[i]))
        chosen = list(free_idx)
        used = 0.0
        total_val = float(np.sum(v[free_idx]))
        for i in order:
            if used + c[i] <= B + 1e-12:
                chosen.append(i)
                used += float(c[i])
                total_val += float(v[i])
        return total_val, used, chosen

    # General heterogeneous-value, heterogeneous-cost exact 0-1 knapsack DP
    all_int = bool(
        abs(B - round(B)) < 1e-9 and all(abs(c[i] - round(c[i])) < 1e-9 for i in paid_idx) and round(B) <= 50000
    )
    if all_int:
        cap = int(round(B))
        w_int = [int(round(c[i])) for i in paid_idx]
    else:
        cap = max(1, int(cost_resolution))
        unit = B / cap
        w_int = [int(np.ceil(c[i] / unit - 1e-12)) for i in paid_idx]

    m = len(paid_idx)
    dp = np.zeros((m + 1, cap + 1), dtype=np.float64)
    for idx_pos in range(1, m + 1):
        wi = w_int[idx_pos - 1]
        vi = float(v[paid_idx[idx_pos - 1]])
        dp[idx_pos] = dp[idx_pos - 1]
        if wi <= cap:
            cand = dp[idx_pos - 1, : cap + 1 - wi] + vi
            dp[idx_pos, wi:] = np.maximum(dp[idx_pos, wi:], cand)

    # Backtrack chosen indices
    chosen = list(free_idx)
    rem = cap
    for idx_pos in range(m, 0, -1):
        wi = w_int[idx_pos - 1]
        if wi <= rem and dp[idx_pos, rem] > dp[idx_pos - 1, rem] + 1e-12:
            chosen.append(paid_idx[idx_pos - 1])
            rem -= wi
    chosen.sort()
    used_cost = float(np.sum(c[chosen]))
    total_val = float(np.sum(v[chosen]))
    return total_val, used_cost, chosen


def compute_oracle_allocation_curve(
    records: Sequence[PairedActionRecord],
    *,
    tolerance_meV: float = 10.0,
    cost_mode: str = "sequential",
    n_budget_points: int = 25,
    budgets_per_structure: Sequence[float] | None = None,
    objective: str = "binary",
) -> dict[str, Any]:
    """Compute exact oracle allocation upper bound curve across budgets (never waiving base action-a cost).

    Parameters
    ----------
    objective:
        - `"binary"`: minimize exceed-tolerance failure rate `P(E > delta)` (gain `g_i = 1(E_a>d) - 1(E_b>d)`).
        - `"continuous"`: minimize mean `E_W` (gain `g_i = E_a - E_b`).
    """
    n = len(records)
    if n == 0:
        return {"n": 0, "cost_mode": cost_mode, "objective": objective, "points": []}

    ea = np.array([r.E_a for r in records], dtype=np.float64)
    eb = np.array([r.E_b for r in records], dtype=np.float64)
    ca = np.array([r.cost_a for r in records], dtype=np.float64)
    dc = np.array([r.delta_cost(cost_mode) for r in records], dtype=np.float64)
    tol = float(tolerance_meV)

    base_total_cost = float(np.sum(ca))
    base_risk = float(np.mean(ea > tol))
    base_mean_e = float(np.mean(ea))

    if objective == "binary":
        gains = (ea > tol).astype(np.float64) - (eb > tol).astype(np.float64)
    elif objective == "continuous":
        gains = ea - eb
    else:
        raise ValueError(f"Unsupported objective: {objective!r}")

    # Maximum useful incremental budget is the sum of delta_cost over positive-gain items
    pos_mask = gains > 0.0
    max_useful_inc = float(np.sum(dc[pos_mask]))
    all_upgrade_total_cost = base_total_cost + float(np.sum(dc))
    direct_all_b_total_cost = float(np.sum([r.cost_b for r in records]))
    max_total_cost = max(base_total_cost + max_useful_inc, direct_all_b_total_cost, all_upgrade_total_cost)

    if budgets_per_structure is not None:
        total_budgets = [float(b) * n for b in budgets_per_structure]
    else:
        total_budgets = np.linspace(base_total_cost, max_total_cost, int(n_budget_points)).tolist()

    points: list[dict[str, Any]] = []
    for B_tot in total_budgets:
        if B_tot + 1e-12 < base_total_cost:
            continue
        B_inc = max(0.0, B_tot - base_total_cost)
        val, used_inc, chosen = solve_exact_knapsack_01(gains, dc, B_inc)
        chosen_mask = np.zeros(n, dtype=bool)
        if chosen:
            chosen_mask[chosen] = True
        final_e = np.where(chosen_mask, eb, ea)
        risk = float(np.mean(final_e > tol))
        mean_e = float(np.mean(final_e))
        actual_cost_per_struct = (base_total_cost + used_inc) / n
        points.append(
            {
                "budget_per_structure": B_tot / n,
                "actual_cost_per_structure": actual_cost_per_struct,
                "upgrade_fraction": float(np.mean(chosen_mask)),
                "risk": risk,
                "mean_E_W_meV": mean_e,
                "failures_avoided": float(np.sum(ea > tol) - np.sum(final_e > tol)),
            }
        )

    return {
        "n": n,
        "cost_mode": cost_mode,
        "objective": objective,
        "base_cost_per_structure": base_total_cost / n,
        "base_risk": base_risk,
        "base_mean_E_W_meV": base_mean_e,
        "points": points,
    }


def compute_fixed_mixture_envelope(
    fixed_points: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Compute the input-independent randomized mixture lower convex hull of `(cost, risk)` points.

    Returns vertices sorted by increasing cost and strictly decreasing risk (the Pareto lower
    envelope achievable by randomly mixing fixed strategies without looking at inputs).
    """
    if not fixed_points:
        return []
    # Deduplicate by cost keeping minimum risk at equal cost
    by_cost: dict[float, float] = {}
    for c, r in fixed_points:
        cf, rf = float(c), float(r)
        if cf not in by_cost or rf < by_cost[cf]:
            by_cost[cf] = rf
    pts = sorted(by_cost.items(), key=lambda x: x[0])

    # Lower convex hull (Andrew's monotone chain)
    hull: list[tuple[float, float]] = []
    for p in pts:
        while len(hull) >= 2:
            x1, y1 = hull[-2]
            x2, y2 = hull[-1]
            x3, y3 = p
            # Cross product <= 0 means right turn or collinear -> pop middle point
            cross = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)
            if cross <= 1e-15:
                hull.pop()
            else:
                break
        hull.append(p)

    # Enforce monotone non-increasing risk (paying more cannot be worse than ignoring extra budget)
    mono: list[tuple[float, float]] = [hull[0]]
    for c, r in hull[1:]:
        if r < mono[-1][1] - 1e-15:
            mono.append((c, r))
    return mono


def eval_envelope_risk_at_cost(envelope: Sequence[tuple[float, float]], cost: float) -> float:
    """Evaluate fixed-mixture lower envelope risk at a given per-structure cost."""
    if not envelope:
        return float("nan")
    c = float(cost)
    if c < envelope[0][0] - 1e-12:
        return float("nan")
    if c >= envelope[-1][0]:
        return float(envelope[-1][1])
    for i in range(len(envelope) - 1):
        c0, r0 = envelope[i]
        c1, r1 = envelope[i + 1]
        if c0 - 1e-12 <= c <= c1 + 1e-12:
            if abs(c1 - c0) < 1e-15:
                return min(r0, r1)
            t = (c - c0) / (c1 - c0)
            return float(r0 + t * (r1 - r0))
    return float(envelope[-1][1])


def eval_envelope_cost_at_risk(envelope: Sequence[tuple[float, float]], target_risk: float) -> float:
    """Minimum fixed-mixture cost required to achieve `risk <= target_risk`."""
    if not envelope:
        return float("nan")
    r_tgt = float(target_risk)
    if r_tgt >= envelope[0][1] - 1e-12:
        return float(envelope[0][0])
    if r_tgt < envelope[-1][1] - 1e-12:
        return float("inf")
    for i in range(len(envelope) - 1):
        c0, r0 = envelope[i]
        c1, r1 = envelope[i + 1]
        if r0 >= r_tgt >= r1:
            if abs(r0 - r1) < 1e-15:
                return float(c0)
            t = (r0 - r_tgt) / (r0 - r1)
            return float(c0 + t * (c1 - c0))
    return float(envelope[-1][0])


def evaluate_route_a_gate(
    records: Sequence[PairedActionRecord],
    *,
    tolerance_meV: float = 10.0,
    cost_mode: str = "sequential",
    rel_risk_reduction_min: float = 0.20,
    abs_risk_drop_min: float = 0.02,
    time_saving_min: float = 0.20,
    extra_fixed_points: Sequence[tuple[float, float]] = (),
    n_budget_points: int = 41,
) -> dict[str, Any]:
    """Evaluate §4.A go/no-go gate comparing exact oracle allocation vs fixed-mixture lower envelope."""
    table = compute_four_cell_table(records, tolerance_meV=tolerance_meV)
    if table["n"] == 0:
        return {
            "passed": False,
            "reason": "no_paired_records",
            "four_cell": table,
        }

    mean_cost_a = float(np.mean([r.cost_a for r in records]))
    mean_cost_b = float(np.mean([r.cost_b for r in records]))
    fixed_pts = [(mean_cost_a, table["r_a"]), (mean_cost_b, table["r_b"])] + list(extra_fixed_points)
    envelope = compute_fixed_mixture_envelope(fixed_pts)

    oracle = compute_oracle_allocation_curve(
        records,
        tolerance_meV=tolerance_meV,
        cost_mode=cost_mode,
        n_budget_points=n_budget_points,
        objective="binary",
    )

    best_rel_red = 0.0
    best_abs_drop = 0.0
    best_risk_budget = float("nan")
    risk_criterion_met = False

    best_time_saving = 0.0
    best_time_risk = float("nan")
    time_criterion_met = False

    for pt in oracle["points"]:
        c_act = float(pt["actual_cost_per_structure"])
        r_ora = float(pt["risk"])
        r_fix = eval_envelope_risk_at_cost(envelope, c_act)
        if np.isfinite(r_fix):
            abs_drop = r_fix - r_ora
            rel_red = (abs_drop / r_fix) if r_fix > 1e-12 else 0.0
            if abs_drop > best_abs_drop or (abs(abs_drop - best_abs_drop) < 1e-12 and rel_red > best_rel_red):
                best_abs_drop = abs_drop
                best_rel_red = rel_red
                best_risk_budget = c_act
            if rel_red >= rel_risk_reduction_min - 1e-12 and abs_drop >= abs_risk_drop_min - 1e-12:
                risk_criterion_met = True

        # Criterion 2: time saving at equal risk
        c_fix = eval_envelope_cost_at_risk(envelope, r_ora)
        if np.isfinite(c_fix) and c_fix > 1e-12:
            ts = (c_fix - c_act) / c_fix
            if ts > best_time_saving:
                best_time_saving = ts
                best_time_risk = r_ora
            if ts >= time_saving_min - 1e-12:
                time_criterion_met = True

    passed = bool(risk_criterion_met or time_criterion_met)
    if passed:
        reasons = []
        if risk_criterion_met:
            reasons.append(
                f"risk_reduction_ok (rel={best_rel_red:.1%} >= {rel_risk_reduction_min:.0%}, "
                f"abs={best_abs_drop*100:.2f}pp >= {abs_risk_drop_min*100:.1f}pp)"
            )
        if time_criterion_met:
            reasons.append(f"time_saving_ok ({best_time_saving:.1%} >= {time_saving_min:.0%})")
        reason_str = "; ".join(reasons)
    else:
        reason_str = (
            f"oracle_below_gate: best_rel_red={best_rel_red:.1%}, best_abs_drop={best_abs_drop*100:.2f}pp, "
            f"best_time_saving={best_time_saving:.1%}"
        )

    return {
        "passed": passed,
        "risk_criterion_met": risk_criterion_met,
        "time_criterion_met": time_criterion_met,
        "best_rel_risk_reduction": float(best_rel_red),
        "best_abs_risk_drop": float(best_abs_drop),
        "best_risk_budget": float(best_risk_budget),
        "best_time_saving": float(best_time_saving),
        "best_time_risk": float(best_time_risk),
        "reason": reason_str,
        "four_cell": table,
        "fixed_envelope": envelope,
        "oracle_curve": oracle,
    }
