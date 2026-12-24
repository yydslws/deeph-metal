"""T11 & Route C parent-grouped routing models, feature ablation, selective calibration, and bootstrap CIs.

Implements §4.A.4, §4.C, §5 T11, and §6.2:
- Strict zero-leakage feature guard (bans true window, true mu, action-b outputs, and ground-truth labels)
- Deterministic parent-grouped K-fold cross-fitting (`parent_id` never crosses folds)
- Logistic regression + gradient-boosted trees predicting `r_a`, `p_fix`, `p_harm`, and `E_a - E_b`
  (uses scikit-learn when installed, with pure NumPy/SciPy fallback so cluster/minimal envs work)
- Sequential feature ablation `[geometry -> D_M -> cond_S -> coarse_spectral -> D_PP/D_PQ]`
- Independent-calibration selective risk-coverage with exact one-sided 95% Clopper-Pearson
  binomial upper bound (yielding `1 - 0.05**(1/n)` at `k=0`, `< 5%` at `n=59`)
- 2000-resample parent-grouped paired bootstrap confidence intervals (§6.2.5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.optimize as opt
import scipy.stats as stats

try:
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor  # type: ignore
    from sklearn.linear_model import LogisticRegression, Ridge  # type: ignore

    HAS_SKLEARN = True
except ImportError:  # pragma: no cover
    HAS_SKLEARN = False


class FeatureLeakageError(ValueError):
    """Raised when forbidden ground-truth or action-b columns appear in deployable features."""


# Exact forbidden column names and substrings (§4.A.4: never use true window, true mu, or action-b outputs!)
FORBIDDEN_EXACT_FEATURES: frozenset[str] = frozenset(
    {
        "E_W_meV",
        "E95_meV",
        "E_a",
        "E_b",
        "E_a_meV",
        "E_b_meV",
        "E_gain",
        "H_MAE_raw_meV",
        "H_MAE_aligned_meV",
        "projector_error",
        "smooth_projector_error",
        "occupation_mismatch",
        "rank_delta",
        "mu_ref",
        "mu_ref_eV",
        "true_mu",
        "true_window",
        "accept",
        "fallback",
        "failure_reason",
        "fixable",
        "unfixable",
        "harmed",
        "already_ok",
        "label",
        "target",
        "y",
        "y_risk",
        "y_fix",
        "y_harm",
    }
)

FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "true_",
    "_true",
    "ref_",
    "_ref",
    "ground_truth",
    "action_b",
    "oracle",
    "e_b_",
    "_e_b",
)

DEFAULT_ABLATION_STAGES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("geometry", ("n_orb", "n_atoms", "volume", "strain", "min_dist")),
    ("D_M", ("D_M",)),
    ("cond_S", ("cond_S_max", "log10_cond_S_max")),
    ("coarse_spectral", ("coarse_dos_ef", "coarse_min_gap_meV", "coarse_window_rank")),
    ("projected_divergence", ("D_PP", "D_PQ")),
)


def assert_no_feature_leakage(feature_names: Sequence[str]) -> None:
    """Validate that no feature name leaks ground-truth targets, true mu/window, or action-b outputs."""
    violations: list[str] = []
    for name in feature_names:
        low = str(name).strip().lower()
        if name in FORBIDDEN_EXACT_FEATURES or low in {f.lower() for f in FORBIDDEN_EXACT_FEATURES}:
            violations.append(name)
            continue
        if any(sub in low for sub in FORBIDDEN_SUBSTRINGS):
            violations.append(name)
    if violations:
        raise FeatureLeakageError(
            f"Forbidden ground-truth / action-b leakage features detected: {violations}"
        )


def parent_grouped_kfold(
    parent_ids: Sequence[str],
    *,
    n_splits: int = 5,
    seed: int = 0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic group K-fold partitioning by `parent_id` with zero cross-fold leakage."""
    pids = [str(p) for p in parent_ids]
    uniq_groups = sorted(set(pids))
    if len(uniq_groups) < 2:
        raise ValueError(f"Need at least 2 distinct parent_ids for grouped K-fold, got {len(uniq_groups)}")
    k = min(int(n_splits), len(uniq_groups))
    rng = np.random.default_rng(int(seed))
    shuffled = list(uniq_groups)
    rng.shuffle(shuffled)

    # Greedy bin packing by group size for balanced folds
    group_indices: dict[str, list[int]] = {}
    for idx, pid in enumerate(pids):
        group_indices.setdefault(pid, []).append(idx)
    ordered_groups = sorted(shuffled, key=lambda g: len(group_indices[g]), reverse=True)

    fold_groups: list[list[str]] = [[] for _ in range(k)]
    fold_sizes = [0] * k
    for g in ordered_groups:
        target_fold = int(np.argmin(fold_sizes))
        fold_groups[target_fold].append(g)
        fold_sizes[target_fold] += len(group_indices[g])

    n = len(pids)
    all_idx = np.arange(n, dtype=np.int64)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for f_idx in range(k):
        val_set = set(fold_groups[f_idx])
        val_mask = np.array([pids[i] in val_set for i in range(n)], dtype=bool)
        tr_idx = all_idx[~val_mask]
        va_idx = all_idx[val_mask]
        # Hard invariant: zero parent overlap
        assert not (set(pids[i] for i in tr_idx) & set(pids[i] for i in va_idx))
        folds.append((tr_idx, va_idx))
    return folds


# ---------------------------------------------------------------------------
# Lightweight NumPy/SciPy fallback models (used if scikit-learn is absent)
# ---------------------------------------------------------------------------


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


class _FallbackLogistic:
    def __init__(self, l2: float = 1.0) -> None:
        self.l2 = float(l2)
        self.w = np.zeros(0)
        self.b = 0.0
        self.const_prob: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_FallbackLogistic":
        y_arr = np.asarray(y, dtype=np.float64)
        uniq = np.unique(y_arr)
        if uniq.size < 2:
            self.const_prob = float(uniq[0]) if uniq.size == 1 else 0.0
            return self
        self.const_prob = None
        n, d = X.shape

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            w = params[:d]
            b = params[d]
            z = X @ w + b
            p = _sigmoid(z)
            # Stable log loss
            ll = float(np.mean(np.logaddexp(0.0, z) - y_arr * z)) + 0.5 * (self.l2 / n) * float(np.dot(w, w))
            diff = (p - y_arr) / n
            gw = X.T @ diff + (self.l2 / n) * w
            gb = float(np.sum(diff))
            return ll, np.concatenate([gw, [gb]])

        res = opt.minimize(loss_and_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B")
        self.w = res.x[:d]
        self.b = float(res.x[d])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.const_prob is not None:
            return np.full(X.shape[0], self.const_prob, dtype=np.float64)
        return _sigmoid(X @ self.w + self.b)


class _FallbackRidge:
    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = float(alpha)
        self.w = np.zeros(0)
        self.b = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_FallbackRidge":
        n, d = X.shape
        x_mean = np.mean(X, axis=0)
        y_mean = float(np.mean(y))
        Xc = X - x_mean
        yc = y - y_mean
        A = Xc.T @ Xc + self.alpha * np.eye(d)
        self.w = np.linalg.solve(A, Xc.T @ yc)
        self.b = y_mean - float(np.dot(x_mean, self.w))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w + self.b


class _FallbackBoostedStumps:
    """Simple gradient-boosted decision stumps (works for both classification log-loss and MSE regression)."""

    def __init__(self, *, task: str = "classification", n_estimators: int = 30, lr: float = 0.15) -> None:
        self.task = task
        self.n_estimators = int(n_estimators)
        self.lr = float(lr)
        self.init_score = 0.0
        self.const_val: float | None = None
        self.stumps: list[tuple[int, float, float, float]] = []

    def _fit_stump(self, X: np.ndarray, resid: np.ndarray) -> tuple[int, float, float, float]:
        n, d = X.shape
        best_sse = float("inf")
        best = (0, 0.0, float(np.mean(resid)), float(np.mean(resid)))
        for j in range(d):
            col = X[:, j]
            qs = np.unique(np.quantile(col, np.linspace(0.1, 0.9, 9)))
            for thr in qs:
                left = col <= thr
                n_l = int(np.sum(left))
                if n_l == 0 or n_l == n:
                    continue
                vl = float(np.mean(resid[left]))
                vr = float(np.mean(resid[~left]))
                pred = np.where(left, vl, vr)
                sse = float(np.sum((resid - pred) ** 2))
                if sse < best_sse:
                    best_sse = sse
                    best = (j, float(thr), vl, vr)
        return best

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_FallbackBoostedStumps":
        y_arr = np.asarray(y, dtype=np.float64)
        self.stumps = []
        if self.task == "classification":
            uniq = np.unique(y_arr)
            if uniq.size < 2:
                self.const_val = float(uniq[0]) if uniq.size == 1 else 0.0
                return self
            self.const_val = None
            p0 = float(np.clip(np.mean(y_arr), 1e-4, 1.0 - 1e-4))
            self.init_score = float(np.log(p0 / (1.0 - p0)))
            f = np.full(y_arr.shape[0], self.init_score, dtype=np.float64)
            for _ in range(self.n_estimators):
                resid = y_arr - _sigmoid(f)
                stump = self._fit_stump(X, resid)
                self.stumps.append(stump)
                j, thr, vl, vr = stump
                f += self.lr * np.where(X[:, j] <= thr, vl, vr)
        else:
            self.const_val = None
            self.init_score = float(np.mean(y_arr))
            f = np.full(y_arr.shape[0], self.init_score, dtype=np.float64)
            for _ in range(self.n_estimators):
                resid = y_arr - f
                stump = self._fit_stump(X, resid)
                self.stumps.append(stump)
                j, thr, vl, vr = stump
                f += self.lr * np.where(X[:, j] <= thr, vl, vr)
        return self

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        f = np.full(X.shape[0], self.init_score, dtype=np.float64)
        for j, thr, vl, vr in self.stumps:
            f += self.lr * np.where(X[:, j] <= thr, vl, vr)
        return f

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.const_val is not None:
            return np.full(X.shape[0], self.const_val, dtype=np.float64)
        return _sigmoid(self.predict_raw(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_raw(X)


def _fit_predict_binary(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    *,
    model_type: str,
    seed: int,
) -> np.ndarray:
    y_int = np.asarray(y_tr, dtype=np.int64)
    uniq = np.unique(y_int)
    if uniq.size < 2:
        return np.full(X_va.shape[0], float(uniq[0]) if uniq.size == 1 else 0.0, dtype=np.float64)

    # Fold-local standardization (fit strictly on train fold!)
    mu = np.mean(X_tr, axis=0)
    sd = np.std(X_tr, axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    X_tr_s = (X_tr - mu) / sd
    X_va_s = (X_va - mu) / sd

    if model_type == "logistic":
        if HAS_SKLEARN:
            clf = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
            clf.fit(X_tr_s, y_int)
            return np.asarray(clf.predict_proba(X_va_s)[:, 1], dtype=np.float64)
        return _FallbackLogistic(l2=1.0).fit(X_tr_s, y_int).predict_proba(X_va_s)

    if model_type == "gbdt":
        if HAS_SKLEARN:
            clf = GradientBoostingClassifier(
                n_estimators=40, max_depth=2, learning_rate=0.08, random_state=seed
            )
            clf.fit(X_tr_s, y_int)
            return np.asarray(clf.predict_proba(X_va_s)[:, 1], dtype=np.float64)
        return _FallbackBoostedStumps(task="classification").fit(X_tr_s, y_int).predict_proba(X_va_s)

    raise ValueError(f"Unknown model_type: {model_type!r}")


def _fit_predict_regression(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    *,
    model_type: str,
    seed: int,
) -> np.ndarray:
    mu = np.mean(X_tr, axis=0)
    sd = np.std(X_tr, axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    X_tr_s = (X_tr - mu) / sd
    X_va_s = (X_va - mu) / sd

    if model_type == "logistic":  # linear/ridge counterpart for continuous gain
        if HAS_SKLEARN:
            reg = Ridge(alpha=1.0)
            reg.fit(X_tr_s, y_tr)
            return np.asarray(reg.predict(X_va_s), dtype=np.float64)
        return _FallbackRidge(alpha=1.0).fit(X_tr_s, y_tr).predict(X_va_s)

    if model_type == "gbdt":
        if HAS_SKLEARN:
            reg = GradientBoostingRegressor(
                n_estimators=40, max_depth=2, learning_rate=0.08, random_state=seed
            )
            reg.fit(X_tr_s, y_tr)
            return np.asarray(reg.predict(X_va_s), dtype=np.float64)
        return _FallbackBoostedStumps(task="regression").fit(X_tr_s, y_tr).predict(X_va_s)

    raise ValueError(f"Unknown model_type: {model_type!r}")


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based AUROC (handles ties; returns NaN if only 1 class present)."""
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(ys)
    pos_rank_sum = float(np.sum(ranks[yt == 1]))
    return float((pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))


def cross_fit_routing_models(
    X: np.ndarray,
    feature_names: Sequence[str],
    parent_ids: Sequence[str],
    E_a: np.ndarray,
    E_b: np.ndarray,
    *,
    tolerance_meV: float = 10.0,
    model_types: Sequence[str] = ("logistic", "gbdt"),
    n_splits: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    """Parent-grouped cross-fitted models predicting r_a, p_fix, p_harm, net_gain, and E_a - E_b.

    Strictly checks `feature_names` for zero leakage before fitting.
    """
    assert_no_feature_leakage(feature_names)
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[1] != len(feature_names):
        raise ValueError(f"X shape {X_arr.shape} incompatible with {len(feature_names)} feature names")
    n = X_arr.shape[0]
    ea = np.asarray(E_a, dtype=np.float64).ravel()
    eb = np.asarray(E_b, dtype=np.float64).ravel()
    tol = float(tolerance_meV)

    y_risk = (ea > tol).astype(np.int64)
    y_fix = ((ea > tol) & (eb <= tol)).astype(np.int64)
    y_harm = ((ea <= tol) & (eb > tol)).astype(np.int64)
    y_gain = ea - eb

    # Impute any NaNs per-fold using train-fold column medians
    folds = parent_grouped_kfold(parent_ids, n_splits=n_splits, seed=seed)

    out_models: dict[str, Any] = {}
    for mtype in model_types:
        pred_ra = np.zeros(n, dtype=np.float64)
        pred_fix = np.zeros(n, dtype=np.float64)
        pred_harm = np.zeros(n, dtype=np.float64)
        pred_gain = np.zeros(n, dtype=np.float64)

        for f_idx, (tr, va) in enumerate(folds):
            X_tr = X_arr[tr].copy()
            X_va = X_arr[va].copy()
            for j in range(X_tr.shape[1]):
                col_tr = X_tr[:, j]
                med = float(np.nanmedian(col_tr)) if np.any(np.isfinite(col_tr)) else 0.0
                X_tr[~np.isfinite(X_tr[:, j]), j] = med
                X_va[~np.isfinite(X_va[:, j]), j] = med

            f_seed = int(seed) + 31 * f_idx
            pred_ra[va] = _fit_predict_binary(X_tr, y_risk[tr], X_va, model_type=mtype, seed=f_seed)
            pred_fix[va] = _fit_predict_binary(X_tr, y_fix[tr], X_va, model_type=mtype, seed=f_seed)
            pred_harm[va] = _fit_predict_binary(X_tr, y_harm[tr], X_va, model_type=mtype, seed=f_seed)
            pred_gain[va] = _fit_predict_regression(X_tr, y_gain[tr], X_va, model_type=mtype, seed=f_seed)

        net_gain = pred_fix - pred_harm
        out_models[mtype] = {
            "r_a_hat": pred_ra,
            "p_fix_hat": pred_fix,
            "p_harm_hat": pred_harm,
            "net_gain_hat": net_gain,
            "cont_gain_hat": pred_gain,
            "metrics": {
                "auroc_r_a": compute_auroc(y_risk, pred_ra),
                "auroc_p_fix": compute_auroc(y_fix, pred_fix),
                "auroc_p_harm": compute_auroc(y_harm, pred_harm),
                "brier_r_a": float(np.mean((pred_ra - y_risk) ** 2)),
                "rmse_cont_gain_meV": float(np.sqrt(np.mean((pred_gain - y_gain) ** 2))),
                "spearman_cont_gain": float(stats.spearmanr(pred_gain, y_gain).statistic) if n >= 3 else float("nan"),
            },
        }

    return {
        "n_samples": n,
        "n_groups": len(set(parent_ids)),
        "n_folds": len(folds),
        "backend": "sklearn" if HAS_SKLEARN else "numpy_fallback",
        "feature_names": list(feature_names),
        "models": out_models,
    }


def run_feature_ablation(
    records: Sequence[Mapping[str, Any]],
    *,
    stages: Sequence[tuple[str, Sequence[str]]] = DEFAULT_ABLATION_STAGES,
    tolerance_meV: float = 10.0,
    model_types: Sequence[str] = ("logistic", "gbdt"),
    n_splits: int = 5,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Sequential feature ablation: geometry -> D_M -> cond_S -> coarse_spectral -> D_PP/D_PQ."""
    parent_ids = [str(r.get("parent_id", r.get("structure_id", f"p{i}"))) for i, r in enumerate(records)]
    ea = np.array([float(r["E_a"]) for r in records], dtype=np.float64)
    eb = np.array([float(r["E_b"]) for r in records], dtype=np.float64)

    accumulated: list[str] = []
    ablation_results: list[dict[str, Any]] = []

    for stage_name, cols in stages:
        assert_no_feature_leakage(cols)
        added_now: list[str] = []
        for col in cols:
            if col in accumulated:
                continue
            vals = [float(r.get(col, float("nan"))) for r in records]
            if any(np.isfinite(v) for v in vals):
                accumulated.append(col)
                added_now.append(col)
        if not accumulated:
            ablation_results.append(
                {
                    "stage": stage_name,
                    "added_features": [],
                    "active_features": [],
                    "status": "skipped_no_features",
                }
            )
            continue

        X = np.column_stack(
            [np.array([float(r.get(c, float("nan"))) for r in records], dtype=np.float64) for c in accumulated]
        )
        fit = cross_fit_routing_models(
            X,
            accumulated,
            parent_ids,
            ea,
            eb,
            tolerance_meV=tolerance_meV,
            model_types=model_types,
            n_splits=n_splits,
            seed=seed,
        )
        ablation_results.append(
            {
                "stage": stage_name,
                "added_features": added_now,
                "active_features": list(accumulated),
                "status": "ok",
                "metrics_by_model": {m: fit["models"][m]["metrics"] for m in model_types},
            }
        )
    return ablation_results


# ---------------------------------------------------------------------------
# Selective risk-coverage & independent calibration (§6.2.3 - §6.2.4)
# ---------------------------------------------------------------------------


def binomial_upper_bound(k_bad: int, n_accepted: int, *, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson binomial upper bound (§6.2.4).

    At k_bad = 0: equals `1 - alpha**(1 / n_accepted)` (e.g. at n=59, alpha=0.05 -> 0.0495 < 5%).
    Returns NaN if `n_accepted == 0`.
    """
    n = int(n_accepted)
    k = int(k_bad)
    if n <= 0:
        return float("nan")
    if k < 0 or k > n:
        raise ValueError(f"k_bad={k} must be in [0, {n}]")
    if k == n:
        return 1.0
    if k == 0:
        return float(1.0 - float(alpha) ** (1.0 / n))
    return float(stats.beta.ppf(1.0 - float(alpha), k + 1, n - k))


def evaluate_selective_policy(
    risk_scores: np.ndarray,
    is_bad: np.ndarray,
    threshold: float,
    *,
    parent_ids: Sequence[str] | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Evaluate selective accept policy `accept = (risk_scores <= threshold)` (§6.2.3-§6.2.4)."""
    scores = np.asarray(risk_scores, dtype=np.float64).ravel()
    bad = np.asarray(is_bad, dtype=bool).ravel()
    n_total = scores.size
    accepted = scores <= float(threshold)
    n_acc = int(np.sum(accepted))
    n_acc_bad = int(np.sum(accepted & bad))

    coverage = float(n_acc / n_total) if n_total > 0 else float("nan")
    risk = float(n_acc_bad / n_acc) if n_acc > 0 else float("nan")
    ub = binomial_upper_bound(n_acc_bad, n_acc, alpha=alpha) if n_acc > 0 else float("nan")

    out: dict[str, Any] = {
        "threshold": float(threshold),
        "n_total": n_total,
        "n_accepted": n_acc,
        "n_accepted_bad": n_acc_bad,
        "coverage": coverage,
        "selective_risk": risk,
        "binomial_upper_bound": ub,
    }

    # Group-level statistics by parent_id so correlated frames are not treated as independent (§6.2.4)
    if parent_ids is not None:
        pids = [str(p) for p in parent_ids]
        acc_groups: dict[str, bool] = {}
        for i, acc in enumerate(accepted):
            if acc:
                g = pids[i]
                acc_groups[g] = acc_groups.get(g, False) or bool(bad[i])
        n_grp_acc = len(acc_groups)
        n_grp_bad = sum(1 for v in acc_groups.values() if v)
        out["n_accepted_groups"] = n_grp_acc
        out["n_accepted_bad_groups"] = n_grp_bad
        out["group_selective_risk"] = float(n_grp_bad / n_grp_acc) if n_grp_acc > 0 else float("nan")
        out["group_binomial_upper_bound"] = binomial_upper_bound(n_grp_bad, n_grp_acc, alpha=alpha)
    return out


def calibrate_selective_threshold(
    cal_scores: np.ndarray,
    cal_is_bad: np.ndarray,
    *,
    target_risk: float = 0.05,
    alpha: float = 0.05,
    use_upper_bound: bool = True,
) -> dict[str, Any]:
    """Select maximum-coverage threshold on an INDEPENDENT calibration split meeting `target_risk`."""
    scores = np.asarray(cal_scores, dtype=np.float64).ravel()
    bad = np.asarray(cal_is_bad, dtype=bool).ravel()
    cand_thresholds = np.unique(scores)

    best_thr = float("-inf")
    best_cov = 0.0
    best_eval: dict[str, Any] | None = None

    for thr in cand_thresholds:
        ev = evaluate_selective_policy(scores, bad, float(thr), alpha=alpha)
        metric = ev["binomial_upper_bound"] if use_upper_bound else ev["selective_risk"]
        if np.isfinite(metric) and metric <= float(target_risk) + 1e-12:
            if ev["coverage"] >= best_cov:
                best_cov = float(ev["coverage"])
                best_thr = float(thr)
                best_eval = ev

    if best_eval is None:
        best_eval = evaluate_selective_policy(scores, bad, best_thr, alpha=alpha)
    return {
        "calibrated_threshold": best_thr,
        "target_risk": float(target_risk),
        "alpha": float(alpha),
        "use_upper_bound": bool(use_upper_bound),
        "calibration_metrics": best_eval,
    }


# ---------------------------------------------------------------------------
# Parent-grouped paired bootstrap CIs (§6.2.5)
# ---------------------------------------------------------------------------


def parent_grouped_paired_bootstrap(
    values_baseline: np.ndarray,
    values_candidate: np.ndarray,
    parent_ids: Sequence[str],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
    min_groups_confirmatory: int = 10,
) -> dict[str, Any]:
    """Compute paired parent-grouped bootstrap CI for `mean(baseline - candidate)` (§6.2.5).

    Positive `mean_diff` indicates candidate reduced error/risk relative to baseline.
    """
    vb = np.asarray(values_baseline, dtype=np.float64).ravel()
    vc = np.asarray(values_candidate, dtype=np.float64).ravel()
    if vb.shape != vc.shape:
        raise ValueError(f"Shape mismatch: baseline {vb.shape} vs candidate {vc.shape}")
    pids = [str(p) for p in parent_ids]
    if len(pids) != vb.size:
        raise ValueError(f"parent_ids length {len(pids)} != values length {vb.size}")

    diffs = vb - vc
    group_to_idx: dict[str, np.ndarray] = {}
    for g in sorted(set(pids)):
        group_to_idx[g] = np.array([i for i, p in enumerate(pids) if p == g], dtype=np.int64)
    groups = list(group_to_idx.keys())
    n_groups = len(groups)
    group_sums = np.array([float(np.sum(diffs[group_to_idx[g]])) for g in groups], dtype=np.float64)
    group_counts = np.array([int(group_to_idx[g].size) for g in groups], dtype=np.int64)

    point_est = float(np.mean(diffs))
    if n_groups < 2:
        return {
            "point_estimate": point_est,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "std_error": float("nan"),
            "n_samples": int(vb.size),
            "n_groups": n_groups,
            "n_resamples": int(n_resamples),
            "exploratory_only": True,
        }

    rng = np.random.default_rng(int(seed))
    boot = np.empty(int(n_resamples), dtype=np.float64)
    for b in range(int(n_resamples)):
        drawn = rng.integers(0, n_groups, size=n_groups)
        total_sum = float(np.sum(group_sums[drawn]))
        total_cnt = int(np.sum(group_counts[drawn]))
        boot[b] = total_sum / total_cnt

    ci_low = float(np.quantile(boot, float(alpha) / 2.0))
    ci_high = float(np.quantile(boot, 1.0 - float(alpha) / 2.0))
    return {
        "point_estimate": point_est,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "std_error": float(np.std(boot, ddof=1)),
        "p_positive": float(np.mean(boot > 0.0)),
        "n_samples": int(vb.size),
        "n_groups": n_groups,
        "n_resamples": int(n_resamples),
        "exploratory_only": bool(n_groups < int(min_groups_confirmatory)),
    }
