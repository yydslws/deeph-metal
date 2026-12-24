#!/usr/bin/env python3
"""B+C run entry point (T27-T38): plan | audit | score | evaluate | report.

`score` never opens a reference Hamiltonian or a label file; `evaluate` is the only stage that joins labels.
Nothing here submits jobs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deeph_metal.experiments.t11_routing import (  # noqa: E402
    binomial_upper_bound, calibrate_selective_threshold, evaluate_selective_policy)

ID_COLS = ["domain", "structure_id", "parent_id", "role", "model_a", "model_b", "tau_eV", "kmesh"]


def cfg_load(path):
    import yaml
    c = yaml.safe_load(Path(path).read_text())
    if c.get("test_locked") is not True or "locked_test" in c["allowed_roles"]:
        raise SystemExit("refusing to run: locked_test must stay locked")
    return c


def rel(p):
    p = Path(p)
    return p if p.is_absolute() else (ROOT / p).resolve()


def kmesh_for(rule, n_ao):
    """History mesh rule (runs/eval_and_analyze_metals.py::_choose_kmesh)."""
    if rule != "by_size":
        return tuple(rule)
    for lim, m in ((40, 8), (120, 6), (350, 4), (750, 3)):
        if n_ao <= lim:
            return (m,) * 3
    return (2, 2, 2)


def select_rows(cfg, d):
    """Roles are filtered from metadata before any matrix is touched."""
    split = json.loads(rel(d["split"]).read_text())
    sp = split.get("splits", split)
    role = {s: r for r in cfg["allowed_roles"] for s in sp.get(r, [])}
    if set(role) & set(sp.get("locked_test", [])):
        raise SystemExit("split overlap with locked_test")
    with rel(d["manifest"]).open() as f:
        return [(r, role[r["structure_id"]]) for r in csv.DictReader(f) if r["structure_id"] in role]


def find_pred(d, model, sid):
    pat = str(d["pred_glob"]).format(model=model, safe=sid.replace("/", "__"))
    hits = sorted(ROOT.glob(pat))
    return hits[-1] if hits else None


def score_one(task):
    import scipy.linalg as la
    from deeph_metal.physics.io import load_deeph_structure
    from deeph_metal.physics.pair_response import score_orthogonal_pair
    from deeph_metal.physics.spectral import (assemble_bloch_matrix, compute_overlap_inv_sqrt,
                                              compute_realspace_h_mae, generate_kmesh, orthogonalize_hamiltonian)
    base = {k: task[k] for k in ("domain", "structure_id", "parent_id", "role")}
    base["kmesh"] = "x".join(map(str, task["kmesh"]))
    rows, t = [], {}
    t0 = time.perf_counter()
    H, S = {}, None
    for m, p in task["preds"].items():
        if p is None:
            continue
        # overlap comes from the given-S scenario; the reference Hamiltonian file is never named or opened
        st = load_deeph_structure(task["s_dir"], h_file=p, symmetrize=True, hermitian_tol=1e-3,
                                  n_electrons_override=task["n_electrons"])
        H[m], S, spinful = st.H_R, st.S_R, st.spinful
    t["io_ms"] = 1e3 * (time.perf_counter() - t0)
    if S is not None:
        kp, w = generate_kmesh(task["kmesh"])
        n = next(iter(S.values())).shape[0]
        t0 = time.perf_counter()
        cond, Si = 0.0, []
        for k in kp:
            _, s, ci = compute_overlap_inv_sqrt(assemble_bloch_matrix(S, k, n))
            Si.append(s)
            cond = max(cond, ci.cond)
        t["overlap_ms"] = 1e3 * (time.perf_counter() - t0)
        A, E = {}, {}
        for m in H:
            t0 = time.perf_counter()
            A[m] = [orthogonalize_hamiltonian(assemble_bloch_matrix(H[m], k, n), Si[i]) for i, k in enumerate(kp)]
            t[f"fourier_{m}_ms"] = 1e3 * (time.perf_counter() - t0)
            t0 = time.perf_counter()
            E[m] = [la.eigh(x) for x in A[m]]
            t[f"eig_{m}_ms"] = 1e3 * (time.perf_counter() - t0)
    for a, b in task["pairs"]:
        head = dict(base, model_a=a, model_b=b)
        if a not in H or b not in H:
            rows.append(dict(head, tau_eV=task["taus"][0], score_valid=False, reason="missing_prediction"))
            continue
        t0 = time.perf_counter()
        dh = compute_realspace_h_mae(H[a], H[b], S)
        t_h = 1e3 * (time.perf_counter() - t0)
        miss = len(set(H[a]) ^ set(H[b])) / len(set(H[a]) | set(H[b]))
        for tau in task["taus"]:
            try:
                r = score_orthogonal_pair(A[a], A[b], w, task["n_electrons"], tau_eV=tau,
                                          window_eV=task["window"], spinful=spinful, eig=(E[a], E[b]))
            except (ValueError, np.linalg.LinAlgError) as exc:
                rows.append(dict(head, tau_eV=tau, score_valid=False, reason=f"incompatible:{exc}"))
                continue
            tm = r.pop("timing")
            r.update(head, D_pair_H_meV=dh["H_MAE_aligned_meV"], cond_S_max=cond, missing_cell_fraction=miss)
            r.update({f"t_{k}": v for k, v in {**t, **tm, "pair_h_ms": t_h}.items() if not k.startswith("eig_a") and not k.startswith("eig_b_")})
            r["t_eig_a_ms"], r["t_eig_b_ms"] = t[f"eig_{a}_ms"], t[f"eig_{b}_ms"]
            rows.append(r)
    return rows


def load_task(task):
    """CPU-side I/O for the GPU backend (runs in loader processes while the GPU works)."""
    from deeph_metal.physics.io import load_deeph_structure
    from deeph_metal.physics.spectral import compute_realspace_h_mae
    t0, H, S, sf = time.perf_counter(), {}, None, False
    try:
        for m, p in task["preds"].items():
            if p is not None:
                st = load_deeph_structure(task["s_dir"], h_file=p, symmetrize=True, hermitian_tol=1e-3, n_electrons_override=task["n_electrons"])
                H[m], S, sf = st.H_R, st.S_R, st.spinful
    except Exception as exc:  # recorded per structure as an invalid score, never dropped
        return task, None, None, False, {}, repr(exc)
    io_ms, D = 1e3 * (time.perf_counter() - t0), {}
    for a, b in task["pairs"]:
        if a in H and b in H:
            t0 = time.perf_counter()
            d = compute_realspace_h_mae(H[a], H[b], S)["H_MAE_aligned_meV"]
            D[f"{a}|{b}"] = dict(D_pair_H_meV=d, missing_cell_fraction=len(set(H[a]) ^ set(H[b])) / len(set(H[a]) | set(H[b])), t_pair_h_ms=1e3 * (time.perf_counter() - t0), t_io_ms=io_ms)
    return task, H, S, sf, D, None


def score_gpu(tasks, workers, repeat, allow_cpu=False):
    """Yield (task, rows). The device is a GPU unless a test explicitly allows otherwise."""
    import multiprocessing as mp
    import jax
    from deeph_metal.physics.pair_response_gpu import score_models_gpu
    from deeph_metal.physics.spectral import generate_kmesh
    if jax.default_backend() != "gpu" and not allow_cpu:
        raise SystemExit("gpu backend requested but no GPU is visible; refusing to fall back to CPU")
    print("device", jax.devices(), flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        window, it = [], iter(tasks)
        while True:
            while len(window) < workers + 2 and (t := next(it, None)) is not None:
                window.append(ex.submit(load_task, t))
            if not window:
                return
            task, H, S, sf, D, err = window.pop(0).result()
            base = {k: task[k] for k in ("domain", "structure_id", "parent_id", "role")}
            base["kmesh"] = "x".join(map(str, task["kmesh"]))
            if err is None:
                try:
                    kp, w = generate_kmesh(task["kmesh"])
                    rows = score_models_gpu(H, S, kp, w, task["n_electrons"], task["pairs"], taus_eV=task["taus"], window_eV=task["window"], spinful=sf, repeat=repeat)
                except ValueError as exc:
                    err = repr(exc)
            if err is not None:
                rows = [dict(model_a=a, model_b=b, tau_eV=x, score_valid=False, reason=f"error:{err}") for a, b in task["pairs"] for x in task["taus"]]
            yield task, [{**r, **D.get(f"{r['model_a']}|{r['model_b']}", {}), **base} for r in rows]


def write_csv(path, rows, first=()):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(first) + sorted({k for r in rows for k in r} - set(first))
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        wr = csv.DictWriter(f, cols, restval="")
        wr.writeheader()
        wr.writerows(rows)
    os.replace(tmp, path)


def domains(cfg, a):
    return {k: v for k, v in cfg["domains"].items() if not a.domain or k in a.domain}


def cmd_plan(cfg, a):
    for k, d in domains(cfg, a).items():
        root = rel(d["dft_root"])
        ok = root.is_dir() and rel(d["manifest"]).is_file()
        n = len(select_rows(cfg, d)) if ok else None
        print(json.dumps({"domain": k, "host": d["host"], "kind": d["kind"], "runnable_here": ok, "structures": n,
                          "pairs": d["pairs"], "reads": [str(root), d["pred_glob"]],
                          "writes": f"{cfg['out_dir']}/{k}/pair_features.csv"}, ensure_ascii=False))


def cmd_score(cfg, a):
    for name, d in domains(cfg, a).items():
        root = rel(d["dft_root"])
        if not (root.is_dir() and rel(d["manifest"]).is_file()):
            print(f"[blocked] {name}: matrices only on {d['host']}")
            continue
        sel = select_rows(cfg, d)
        if a.pilot:   # label-free deterministic choice
            sel = sorted(sel, key=lambda x: hashlib.sha256(x[0]["structure_id"].encode()).hexdigest())[:a.pilot]
        out = rel(cfg["out_dir"]) / name
        parts = out / (("parts_pilot" if a.pilot else "parts") + a.suffix)
        parts.mkdir(parents=True, exist_ok=True)
        models = sorted({m for p in d["pairs"] for m in p})
        tasks = []
        for r, role in sel:
            sid = r["structure_id"]
            pf = parts / (sid.replace("/", "__") + ".json")
            if a.resume and pf.is_file():
                continue
            tasks.append((pf, dict(
                domain=name, structure_id=sid, parent_id=r.get("parent_id") or sid, role=role,
                kmesh=kmesh_for(d["kmesh"], int(r["orbits_quantity"])), n_electrons=float(r["n_electrons"]),
                s_dir=str(root / (r.get("source_relpath") or sid)), pairs=d["pairs"], taus=cfg["tau_eV"][:1] if a.main_tau_only else cfg["tau_eV"],
                window=cfg["window_eV"], preds={m: (str(p) if (p := find_pred(d, m, sid)) else None) for m in models})))
        t0 = time.perf_counter()

        def save(pf, rows):
            pf.with_suffix(".tmp").write_text(json.dumps(rows))
            os.replace(pf.with_suffix(".tmp"), pf)
        if a.backend == "gpu":
            pfs = {t["structure_id"]: pf for pf, t in tasks}
            for t, rows in score_gpu([t for _, t in tasks], a.workers, a.repeat):
                save(pfs[t["structure_id"]], rows)
        else:
            with ProcessPoolExecutor(max_workers=a.workers) as ex:
                for (pf, _), rows in zip(tasks, ex.map(score_one, [t for _, t in tasks])):
                    save(pf, rows)
        rows = [r for p in sorted(parts.glob("*.json")) for r in json.loads(p.read_text())]
        tag = ("_pilot" if a.pilot else "") + a.suffix
        write_csv(out / f"pair_features{tag}.csv", rows, ID_COLS)
        write_csv(out / f"invalid{tag}.csv", [{k: r.get(k, "") for k in ID_COLS + ["reason"]} for r in rows if not r["score_valid"]], ID_COLS + ["reason"])
        print(f"[ok] {name}: {len(sel)} structures, {len(rows)} rows, {time.perf_counter()-t0:.1f}s wall, workers={a.workers}")


# ---------------------------------------------------------------- statistics

def order(score, ids):
    return np.lexsort((ids, score))


def aurc(score, bad, ids=None):
    ids = np.arange(len(score)) if ids is None else ids
    b = bad[order(score, ids)]
    return float(np.mean(np.cumsum(b) / np.arange(1, b.size + 1)))


def paired_bootstrap(sa, sb, bad, parents, n, seed):
    """AURC(a) - AURC(b); parents resampled jointly and both rankings recomputed in every replicate."""
    rng = np.random.default_rng(seed)
    up, inv = np.unique(parents, return_inverse=True)
    grp = [np.flatnonzero(inv == i) for i in range(up.size)]
    diff, empty = [], 0
    for _ in range(n):
        ix = np.concatenate([grp[g] for g in rng.integers(0, up.size, up.size)])
        if not bad[ix].any():
            empty += 1
        diff.append(aurc(sa[ix], bad[ix]) - aurc(sb[ix], bad[ix]))
    lo, hi = np.quantile(diff, [0.025, 0.975])
    return dict(delta=aurc(sa, bad) - aurc(sb, bad), ci_low=float(lo), ci_high=float(hi), no_event_fraction=empty / n, n_boot=n, seed=seed)


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def load_history(d):
    """prefix rows of the frozen history tables. Labels are read here only."""
    h = rel(d["history"])
    det = json.loads((h / "results_details.json").read_text())
    out = []
    with (h / "results.csv").open() as f:
        for r in csv.DictReader(f):
            if r["action"] != "prefix":
                continue
            if r["split"] not in ("router_dev", "calibration"):
                raise SystemExit("unexpected role in history table")
            v = det[f"{r['structure_id']}__prefix__K1__s0"]
            dis, dt = v["disagreement"], v["details"]
            out.append(dict(
                sid=r["structure_id"], parent=r["parent_id"], role=r["split"], material=r["material"],
                n_atoms=v["n_atoms"], metal_class=v["metal_class"], E_W=fnum(r["E_W_meV"]), H=fnum(r["H_MAE_aligned_meV"]),
                cond=fnum(r["cond_S_max"]), n_orb=fnum(r["n_orb"]),
                D_lbase=fnum(r["D_M"]), D_d128=fnum(dis["disagree_d128_prefix_meV"]),
                D_lbase_raw=fnum(dis["disagree_prefix_lbase_raw_meV"]),
                dos_pred=fnum(dt["dos"]["dos_at_ef_pred"]), dos_ref=fnum(dt["dos"]["dos_at_ef_ref"]),
                gap_win=dt["near_fermi"]))
    return out


SCORES = {   # C0 / C1 available from frozen history; sign fixed a priori, "bad" = high score
    "C0_n_orb": lambda r: r["n_orb"], "C0_neg_n_orb": lambda r: -r["n_orb"],
    "C0_neg_logcond": lambda r: -math.log10(r["cond"]), "C0_logcond": lambda r: math.log10(r["cond"]),
    "C0_dos_pred": lambda r: r["dos_pred"], "C0_dos_pred_per_orb": lambda r: r["dos_pred"] / r["n_orb"],
    "C1_D_prefix_lbase": lambda r: r["D_lbase"], "C1_D_prefix_lbase_raw": lambda r: r["D_lbase_raw"],
    "C1_D_prefix_d128": lambda r: r["D_d128"],
    "C1x_max_two_pairs": lambda r: max(r["D_lbase"], r["D_d128"]),
}


# frozen names; an invalid score is ranked last (review first), never dropped and never read as low risk
PAIR_SCORES = {"C1_D_orth": "D_orth_meV", "C2_D_band": "D_band_meV", "C3_U_exact": "U_exact", "BC1_U_resp": "U_resp",
               "BC1_single_a": "U_resp_a", "BC1_single_b": "U_resp_b", "BC1_no_dmu": "U_nodmu", "BC1_k_dmu": "U_kmu"}


def join_pairs(cfg, domain, rows, path=None):
    """Attach pair features (main temperature) to history rows. Returns {score name: function} for this domain."""
    p = Path(path) if path else rel(cfg["out_dir"]) / domain / "pair_features.csv"
    if not p.is_file():
        return {}
    tab = {}
    with p.open() as f:
        for r in csv.DictReader(f):
            if abs(float(r["tau_eV"]) - cfg["tau_eV"][0]) < 1e-12:
                tab[(r["structure_id"], r["model_b"])] = r
    fns = {}
    for aux in cfg["domains"][domain]["pairs"]:
        b = aux[1]
        for r in rows:
            q = tab.get((r["sid"], b))
            r[f"valid|{b}"] = q is not None and q["score_valid"] == "True"
            for nm, col in PAIR_SCORES.items():
                v = fnum(q[col]) if q is not None else math.nan
                r[f"{nm}|{b}"] = v if r[f"valid|{b}"] and math.isfinite(v) else math.inf
        fns.update({f"{nm}__{b}": (lambda r, k=f"{nm}|{b}": r[k]) for nm in PAIR_SCORES})
    return fns


def oof_logistic(cols, bad, parents, seed):
    """BC2: same-spec ridge logistic, parent-grouped folds; scaling and imputation fitted on training folds only."""
    from deeph_metal.experiments.t11_routing import _FallbackLogistic, parent_grouped_kfold
    X = np.log(np.maximum(np.stack(cols, 1), 1e-12))
    p = np.full(bad.size, np.nan)
    for tr, va in parent_grouped_kfold(parents, n_splits=5, seed=seed):
        if np.unique(bad[tr]).size < 2:
            return None
        fin = np.where(np.isfinite(X[tr]), X[tr], np.nan)
        hi, mu, sd = np.nanmax(fin, 0), np.nanmean(fin, 0), np.nanstd(fin, 0) + 1e-12
        z = lambda q: (np.where(np.isfinite(q), q, hi) - mu) / sd  # noqa: E731
        p[va] = _FallbackLogistic(1.0).fit(z(X[tr]), bad[tr]).predict_proba(z(X[va]))
    return p


def cmd_evaluate(cfg, a):
    rep = rel(cfg["report_dir"])
    B = cfg["bootstrap"]
    metrics, cis, cal, hard, curves = [], [], [], [], {}
    data = {k: load_history(d) for k, d in cfg["domains"].items() if d["kind"] == "metal"}
    old = rep / "metrics.csv"
    if old.is_file() and "BC1_U_resp" in old.read_text() and not all((rel(cfg["out_dir"]) / k / "pair_features.csv").is_file() for k in data):
        raise SystemExit("metrics.csv already holds metal B+C results; refusing to overwrite them on a host without metal features")
    extra = {k: join_pairs(cfg, k, data[k]) for k in data}   # empty where the matrices may not be read
    for k in data:
        print(f"[pairs] {k}: {'joined' if extra[k] else 'blocked: no pair_features.csv on this host'}")
    flow = []
    for k, rows in data.items():
        for role in ("router_dev", "calibration"):
            rr = [r for r in rows if r["role"] == role]
            ok = [r for r in rr if math.isfinite(r["E_W"])]
            flow.append(dict(domain=k, role=role, arrived=len(rr), empty_reference_window=len(rr) - len(ok), evaluable=len(ok), exceed_10meV=sum(r["E_W"] > cfg["tolerance_meV"] for r in ok)))
        dev = sorted([r for r in rows if r["role"] == "router_dev" and math.isfinite(r["E_W"])], key=lambda r: r["sid"])
        bad = np.array([r["E_W"] > cfg["tolerance_meV"] for r in dev])
        par = np.array([r["parent"] for r in dev])
        assert len(set(par)) == len(par)
        S = {s: np.array([f(r) for r in dev]) for s, f in {**SCORES, **extra[k]}.items()}
        if extra[k]:
            for aux, d_ in (("lbase", "C1_D_prefix_lbase"), ("d128", "C1_D_prefix_d128")):
                sets = {"D": [S[d_]], "D_U": [S[d_], S[f"BC1_U_resp__{aux}"]], "D_U_C2": [S[d_], S[f"BC1_U_resp__{aux}"], S[f"C2_D_band__{aux}"]]}
                for nm, cols in sets.items():
                    q = oof_logistic(cols, bad, par, B["seed"])
                    if q is not None:
                        S[f"BC2_{nm}__{aux}"] = q
        n, nb = bad.size, int(bad.sum())
        ideal = aurc(-(~bad).astype(float), bad)
        metrics.append(dict(domain=k, score="random_expectation", n=n, n_bad=nb, AURC=nb / n))
        metrics.append(dict(domain=k, score="ideal_order", n=n, n_bad=nb, AURC=ideal))
        for s, x in S.items():
            m = dict(domain=k, score=s, n=n, n_bad=nb, AURC=aurc(x, bad))
            b = bad[order(x, np.arange(n))]
            curves[f"{k}|{s}"] = (np.cumsum(b) / np.arange(1, n + 1)).tolist()
            for c in cfg["coverages"]:
                q = round(n * c)
                m[f"bad_at_{c:.2f}"], m[f"n_at_{c:.2f}"] = int(b[:q].sum()), q
            metrics.append(m)
        for s in S:
            base = "C1_D_prefix_d128" if s.endswith("__d128") else "C1_D_prefix_lbase"   # same model pair
            if s != base:
                cis.append(dict(domain=k, a=s, b=base, **paired_bootstrap(S[s], S[base], bad, par, B["n"], B["seed"])))
        curves[f"{k}|bad_total"] = [nb, n]
        low = np.array([r["cond"] < 1000 for r in dev])
        for nm, g in (("cond_lt_1000_posthoc", low), ("cond_ge_1000_posthoc", ~low)):
            if g.sum() < 3:
                continue
            good = int((~bad[g]).sum())
            for s, x in S.items():
                b = bad[g][order(x[g], np.arange(int(g.sum())))]
                hard.append(dict(domain=k, group=nm, score=s, n=int(g.sum()), n_good=good, AURC=aurc(x[g], bad[g]), ideal_AURC=aurc(-(~bad[g]).astype(float), bad[g]),
                                 random_AURC=float(bad[g].mean()), good_in_top3=int((~b[:3]).sum()), good_in_top5=int((~b[:5]).sum()), top5_max=min(5, good)))
    # calibration: same target everywhere, own-domain and frozen transfer
    for src in data:
        for s in ("C1_D_prefix_lbase", "C1_D_prefix_d128"):
            c = [r for r in data[src] if r["role"] == "calibration" and math.isfinite(r["E_W"])]
            cs, cb = np.array([SCORES[s](r) for r in c]), np.array([r["E_W"] > cfg["tolerance_meV"] for r in c])
            for tr in cfg["risk_targets"]:
                q = calibrate_selective_threshold(cs, cb, target_risk=tr)
                for dst in data:
                    v = [r for r in data[dst] if r["role"] == "router_dev"]
                    fin = [r for r in v if math.isfinite(r["E_W"])]
                    e = evaluate_selective_policy(np.array([SCORES[s](r) for r in fin]), np.array([r["E_W"] > cfg["tolerance_meV"] for r in fin]), q["calibrated_threshold"])
                    cal.append(dict(calibrated_on=src, applied_to=dst, score=s, target=tr, threshold=q["calibrated_threshold"], n_cal=len(c), cal_accepted=q["calibration_metrics"]["n_accepted"],
                                    n_evaluable=e["n_total"], n_arrived=len(v), accepted=e["n_accepted"], accepted_bad=e["n_accepted_bad"], coverage=e["coverage"],
                                    risk=e["selective_risk"] if e["n_accepted"] else "NA", upper95=e["binomial_upper_bound"] if e["n_accepted"] else "NA"))
    ew = {}
    for m in metrics:
        ew.setdefault(m["score"], []).append(m["AURC"])
    metrics += [dict(domain="equal_weight_mean", score=s, AURC=float(np.mean(v))) for s, v in ew.items() if len(v) == len(data)]
    write_csv(rep / "cohort_flow.csv", flow, ["domain", "role"])
    write_csv(rep / "metrics.csv", metrics, ["domain", "score", "n", "n_bad", "AURC"])
    write_csv(rep / "paired_ci.csv", cis, ["domain", "a", "b", "delta", "ci_low", "ci_high"])
    write_csv(rep / "calibration.csv", cal, ["calibrated_on", "applied_to", "score", "target"])
    write_csv(rep / "hard_group.csv", hard, ["domain", "group", "score"])
    (rep / "curves.json").write_text(json.dumps(curves))
    for m in metrics if a.verbose else []:
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in m.items() if not k.startswith("n_at")})


def cmd_report(cfg, a):
    sys.path.insert(0, str(ROOT / "tools"))
    import bc_figures
    data = {k: load_history(d) for k, d in cfg["domains"].items() if d["kind"] == "metal"}
    st = bc_figures.make(rel(cfg["report_dir"]), data, rel(cfg["out_dir"]), cfg["tolerance_meV"])
    write_csv(rel(cfg["report_dir"]) / "figures/status.csv", st, ["figure", "status", "note"])
    for r in st:
        print(r)


def cmd_audit(cfg, a):
    """Freeze hashes, group overlap and pair registry."""
    rep, info, reg = rel(cfg["report_dir"]), {}, []
    for k, d in cfg["domains"].items():
        e = {"host": d["host"], "matrices_readable_here": rel(d["dft_root"]).is_dir()}
        for f in ("results.csv", "results_details.json"):
            p = rel(d["history"]) / f
            e[f + "_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
        with (rel(d["history"]) / "results.csv").open() as f:
            rows = list(csv.DictReader(f))
        by = {}
        for r in rows:
            by.setdefault(r["split"], set()).add(r["parent_id"])
        e["parents_by_role"] = {r: len(s) for r, s in by.items()}
        e["cross_role_parent_overlap"] = sorted(set.intersection(*by.values())) if len(by) > 1 else []
        e["locked_rows_present"] = "locked_test" in by
        info[k] = e
        reg += [dict(domain=k, output_model=p[0], auxiliary_model=p[1], main=i == 0, label_model=p[0]) for i, p in enumerate(d["pairs"])]
    m = {k: set() for k in cfg["domains"]}
    for k, d in cfg["domains"].items():
        with (rel(d["history"]) / "results.csv").open() as f:
            m[k] = {r["parent_id"] for r in csv.DictReader(f)}
    ks = list(m)
    info["cross_domain_parent_overlap"] = {f"{x}&{y}": len(m[x] & m[y]) for i, x in enumerate(ks) for y in ks[i + 1:]}
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "split_audit.json").write_text(json.dumps(info, indent=1))
    write_csv(rep / "pair_registry.csv", reg, ["domain", "output_model", "auxiliary_model", "main", "label_model"])
    print(json.dumps(info, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=["plan", "audit", "score", "evaluate", "report"])
    p.add_argument("--config", default=str(ROOT / "configs/bc_v1.yaml"))
    p.add_argument("--domain", nargs="*")
    p.add_argument("--pilot", type=int, default=0)
    p.add_argument("--main-tau-only", action="store_true", help="skip the two sensitivity temperatures")
    p.add_argument("--backend", choices=["cpu", "gpu"], default="cpu")
    p.add_argument("--repeat", type=int, default=2, help="gpu: passes per timed stage, last one reported")
    p.add_argument("--suffix", default="", help="separate output names, e.g. _gpu for backend comparison")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    globals()[f"cmd_{a.cmd}"](cfg_load(a.config), a)


if __name__ == "__main__":
    main()
