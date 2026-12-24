#!/usr/bin/env python
"""Block-intervention experiments (T56-T59) on true residuals. CPU only.

audit      print the plan; reads no target and submits nothing
predict    H of the chosen split from a checkpoint (needs torch)
intervene  --source umm | npz ; one JSON per structure, resumable
merge      collect the per-structure files
"""
import argparse, hashlib, json, os, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from deeph_metal.propagation import intervene as iv
from deeph_metal.propagation import metrics as pm

KEEP = ("E_W", "E_W_p95", "E_occ", "E_sub", "E_pop", "E_DOS", "mu_shift_meV", "ne_err", "valid_energy", "valid_occ", "valid_sub", "valid_pop", "valid_dos", "reason_energy", "reason_sub")
SENS = (("win0.1", dict(window=.1)), ("win0.5", dict(window=.5)), ("tau0.025", dict(tau=.025)), ("tau0.1", dict(tau=.1)), ("mesh1.5", dict(mesh=1.5)))


def npz_rows(path, split):
    """Only the requested split is materialised; other splits' matrices stay unread."""
    from run_equiv import split as cut
    z = np.load(path); meta = json.loads(str(z["meta"])); want = {r["sid"] for r in cut(meta)[split]}; out = []
    for i, m in enumerate(meta):
        if m["sid"] not in want: continue
        r = dict(m, name=m["sid"], no=sum(2 * l + 1 for l in m["ls"]), **{k: z[f"{i}/{k}"] for k in ("cell", "pos", "rev", "vec")}); r["pairs"], r["rev"] = z[f"{i}/pairs"].astype(int), r["rev"].astype(int); h = np.flatnonzero(z[f"{i}/half"])
        for k in "SH":
            x = z[f"{i}/{k}"].astype(float); M = np.empty((len(r["rev"]),) + x.shape[1:]); M[r["rev"][h]] = x.transpose(0, 2, 1); M[h] = x; r[k] = M
        out.append(r)
    return out


def predict(a):
    import torch
    from deeph_metal.equiv.data import collate, graph
    from deeph_metal.equiv.model import HNet
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); net = HNet(**ck["cfg"]); net.load_state_dict(ck["ema"]); net.eval(); out = {}
    for r in npz_rows(a.data, a.split):
        with torch.no_grad(): out[r["sid"]] = net(collate([graph(r)])).double().numpy()
    np.savez(a.out, **out); print(len(out), "structures", a.out)


class NpzCase:
    """Reference and predicted states of a DeepH-E3 structure at any (tau, mesh)."""
    def __init__(self, r, P): self.r, self.P, self.n = r, P, r["no"] * len(r["pos"])
    def states(self, tau, scale):
        from run_equiv import Evaluator
        from run_prop import half_kmesh, mesh
        r, m = self.r, mesh(self.n, scale); k, w = half_kmesh(m); R, inv = np.unique(r["pairs"][:, :3], axis=0, return_inverse=True); c = dict(N=self.n, inv=inv.reshape(-1), nR=len(R), ph=np.exp(2j * np.pi * k @ R.T))
        b = pm.make_basis(Evaluator.bloch(r, c, r["S"]), w, r["nelect"], np.repeat(np.arange(len(r["pos"])), r["no"]), np.tile(np.concatenate([[l] * (2 * l + 1) for l in r["ls"]]), len(r["pos"])))
        return pm.state(Evaluator.bloch(r, c, r["H"]), b, tau), pm.state(Evaluator.bloch(r, c, self.P), b, tau), b, m[0]


class UmmCase:
    def __init__(self, r, tmp):
        from run_prop import load, predictions
        self.r = r
        with tempfile.TemporaryDirectory(dir=tmp) as t: t = Path(t); src = predictions(r, t); self.ref, self.pred = load(src, (src / "hamiltonian.h5").resolve(), r["nelect"]), load(t, (t / "A.h5").resolve(), r["nelect"])
        self.n = self.ref.n_ao
    def states(self, tau, scale):
        from run_prop import setup
        k, m, b = setup(self.ref, self.r, dict(mesh_scale=scale)); return pm.state(pm.bloch(self.ref.H_R, k, self.n), b, tau), pm.state(pm.bloch(self.pred.H_R, k, self.n), b, tau), b, m[0]


def run_case(case, head, seeds=32, parts=("main", "sens")):
    rows, num = [], {}; n = case.n; mev = lambda x2: 1e3 * float(np.sqrt(x2 / n)); sid_seed = int(hashlib.sha256(head["structure"].encode()).hexdigest()[:8], 16)
    def add(f, exp, mask, X, v, *, seed=-1, light=False, window=.25):
        r = iv.fast(f, X, window=window) if light else iv.full(f, X, window=window)
        rows.append(dict(head, exp=exp, mask=mask, variant=v[0], tau=f.ref.tau, window=window, kmesh=v[1], seed=seed, kept_meV=mev(f.norm2(X)), removed_meV=mev(f.norm2(f.A - X)), **{k: r[k] for k in KEEP if k in r})); return r
    if "main" in parts:
        R, P, b, m = case.states(.05, 1.); f = iv.frame(R, P, b, .25); v = ("main", m); N = {x: f.norm2(f.keep([x])) for x in iv.BLOCKS}; o = pm.five(R, P, b); E = {}
        for k in iv.COMBOS: E[k] = add(f, "combo", "+".join(k) or "none", f.keep(k), v)
        a, z = E[iv.BLOCKS], E[()]; tot = f.norm2(f.A)
        num.update(n_orb=n, kmesh=m, n_near=int(f.p.sum()), near_per_k=float((b.w[:, None] * f.p).sum()), cond=b.cond, c_meV=1e3 * f.c, herm_err=f.herm_err, split_err=float(np.sqrt(f.norm2(sum(f.keep([x]) for x in iv.BLOCKS) - f.A) / tot)), norm_err=abs(sum(N.values()) / tot - 1), ne_err=max(x["ne_err"] for x in E.values()),
                   **{f"R_{x}": mev(N[x]) for x in iv.BLOCKS}, **{f"keepall_diff_{q}": abs(a[q] - o[q]) for q in ("E_W", "E_occ", "E_sub", "E_pop", "E_DOS")}, **{f"floor_{q}": z[q] for q in ("E_W", "E_occ", "E_sub", "E_pop", "E_DOS")}, orig_E_occ=o["E_occ"])
        for q in ("E_W", "E_occ", "E_sub", "E_pop", "E_DOS"):
            s = iv.shapley({k: x[q] for k, x in E.items()}); num[f"shapley_err_{q}"] = abs(sum(s.values()) - (a[q] - z[q])); num.update({f"shapley_{q}_{x}": s[x] for x in s})
        rm = lambda x, fr: f.A * (1 - fr * f.mask(x))
        for x in iv.BLOCKS:
            if N[x] > 0:
                for d in (.25, .5, .75): add(f, "dose", f"{x}:{d}", rm(x, d), v)
        nz = [N[x] for x in iv.BLOCKS if N[x] > 0]
        for x in iv.BLOCKS:
            if N[x] > 0: add(f, "equal_norm", x, rm(x, np.sqrt(min(nz) / N[x])), v)
        if N["PQ"] > 0:
            for s in range(seeds): add(f, "random", "all", iv.random_repair(f, N["PQ"], np.random.default_rng([sid_seed, s])), v, seed=s, light=True)
            for nm, mk in iv.pq_parts(f):
                if (mk & (f.A != 0)).any(): add(f, "pq_part", nm, f.A * ~mk, v)
        for x in iv.BLOCKS:
            for s in range(4):
                X = iv.random_injection(f, x, .01 * np.sqrt(n), np.random.default_rng([sid_seed, 1000 + s, iv.BLOCKS.index(x)]))
                if X is not None: add(f, "inject", x, X, v, seed=s, light=True)
        del f, R, P, b
    if "gauge" in parts:   # added 2026-12-24 19:50 after the first 3 Al parents showed PP/QQ cancellation; secondary, not in any gate
        R, P, b, m = case.states(.05, 1.); f = iv.frame(R, P, b, .25, gauge="mu"); v = ("gauge_mu", m); E = {k: add(f, "combo", "+".join(k) or "none", f.keep(k), v) for k in iv.COMBOS}; num["c_mu_meV"] = 1e3 * f.c
        nz = [q for q in (f.norm2(f.keep([x])) for x in iv.BLOCKS) if q > 0]
        for x in iv.BLOCKS:
            q = f.norm2(f.keep([x]))
            if q > 0: add(f, "equal_norm", x, f.A * (1 - np.sqrt(min(nz) / q) * f.mask(x)), v)
        for q in ("E_W", "E_occ", "E_pop", "E_DOS"): num.update({f"shapley_mu_{q}_{x}": s for x, s in iv.shapley({k: x[q] for k, x in E.items()}).items()})
    if "sens" in parts:
        for name, kw in SENS:
            w = kw.get("window", .25); R, P, b, m = case.states(kw.get("tau", .05), kw.get("mesh", 1.)); f = iv.frame(R, P, b, w); v = (name, m); q = f.norm2(f.keep(["PQ"]))
            for k in (iv.BLOCKS, ("PQ", "QQ"), ("PP", "QQ"), ("PP", "PQ"), ("PP",), ("PQ",), ("QQ",)): add(f, "combo", "+".join(k), f.keep(k), v, window=w)
            if q > 0:
                for s in range(8): add(f, "random", "all", iv.random_repair(f, q, np.random.default_rng([sid_seed, s])), v, seed=s, light=True, window=w)
    return rows, num


def job(t):
    kind, r, o = t; out = Path(o["out"]) / f"{r['sid']}.json"
    if out.exists(): return r["sid"], "cached", 0
    t0 = time.time()
    try:
        case = UmmCase(r, o["tmp"]) if kind == "umm" else NpzCase(r, np.load(o["pred"])[r["sid"]])
        head = dict(model=o["model"], domain=r.get("domain", r.get("element")), parent=r.get("parent", r["sid"]), structure=r["sid"]); rows, num = run_case(case, head, parts=o["parts"]); d = dict(head=head, num=num, rows=rows, status="ok")
    except Exception as x: d = dict(head=dict(structure=r["sid"], domain=r.get("domain", r.get("element"))), rows=[], num={}, status=f"{type(x).__name__}: {x}"[:300])
    d["sec"] = time.time() - t0; p = out.with_suffix(".tmp"); p.write_text(json.dumps(d)); p.rename(out if d["status"] == "ok" else out.with_suffix(".fail")); return r["sid"], d["status"], d["sec"]


def tasks(a):
    if a.source == "umm":
        from run_prop import structures
        rows = [r for r in structures(Path(a.base)) if not r["domain"].startswith("pilot")]; rows.sort(key=lambda r: (-r["natoms"], r["sid"]))
    else:
        assert a.split in ("dev", "train"), "test split is locked here"; rows = npz_rows(a.data, a.split)
    if a.limit_parents:   # fixed by hash, not by any result
        key = lambda r: r.get("parent", r["sid"]); g = {}
        for r in rows: g.setdefault(r.get("domain", r.get("element")), set()).add(key(r))
        ok = {p for s in g.values() for p in sorted(s, key=lambda p: hashlib.sha256(p.encode()).hexdigest())[: a.limit_parents]}; rows = [r for r in rows if key(r) in ok]
    i, m = map(int, a.shard.split("/")); return rows[i::m]


def intervene(a):
    rows = tasks(a); Path(a.out).mkdir(parents=True, exist_ok=True); tmp = Path(a.out).parent / "tmp"; tmp.mkdir(exist_ok=True)
    if a.dry_run: return print(len(rows), "structures; dry run, nothing computed")
    o = dict(out=a.out, tmp=str(tmp), pred=a.pred, model=a.model, parts=tuple(a.parts.split(","))); t0 = time.time(); bad = 0
    with ProcessPoolExecutor(a.nw) as ex:
        for q in as_completed([ex.submit(job, (a.source, r, o)) for r in rows]):
            s, st, sec = q.result(); bad += st not in ("ok", "cached"); print(s, st, round(sec, 1), flush=True)
    print("done", len(rows), "failed", bad, round(time.time() - t0), "s")


def cases(a):
    """Bands on a k path and diagonal occupation changes on the mesh, before and after removing PQ, for a few structures."""
    want = set(a.sids.split(",")); out = {}
    for r in tasks(a):
        if r["sid"] not in want: continue
        if a.source == "umm": (Path(a.out).parent / "tmp").mkdir(exist_ok=True); c = UmmCase(r, str(Path(a.out).parent / "tmp"))
        else: c = NpzCase(r, np.load(a.pred)[r["sid"]])
        R, P, b, m = c.states(.05, 1.); f = iv.frame(R, P, b, .25); K = f.keep(["PP", "QQ"]); d = dict(domain=r.get("domain", r.get("element")), formula=r.get("formula", ""), n_orb=c.n)
        mus = {}
        for nm, X in (("pred", f.A), ("repaired", K)):
            e, U, mu = iv._spectrum(f, X); mus[nm] = mu; o = np.einsum("kij,kj->ki", np.abs(U) ** 2, pm.fermi_dirac(e, .05)) - pm.fermi_dirac(R.e, .05); s = np.abs(R.e) < 1.5; d["docc_" + nm] = [R.e[s].round(4).tolist(), o[s].round(6).tolist()]
        q = [np.array(x) for x in ((0, 0, 0), (.5, 0, 0), (.5, .5, 0), (0, 0, 0), (.5, .5, .5))]; k = np.concatenate([q[i] + np.linspace(0, 1, 25, endpoint=i == 3)[:, None] * (q[i + 1] - q[i]) for i in range(4)])
        if a.source == "umm": Sk, Hk, Pk = (pm.bloch(x, k, c.n) for x in (c.ref.S_R, c.ref.H_R, c.pred.H_R))
        else:
            from run_equiv import Evaluator
            G, inv = np.unique(r["pairs"][:, :3], axis=0, return_inverse=True); z = dict(N=c.n, inv=inv.reshape(-1), nR=len(G), ph=np.exp(2j * np.pi * k @ G.T)); Sk, Hk, Pk = (Evaluator.bloch(r, z, x) for x in (r["S"], r["H"], c.P))
        bk = pm.make_basis(Sk, np.ones(len(k)), r["nelect"], b.atom, b.shell); e0, U0 = np.linalg.eigh(pm.herm(bk.X @ Hk @ bk.X)); e0 = e0 - R.mu; A = pm.herm(U0.conj().transpose(0, 2, 1) @ (bk.X @ (Pk - Hk) @ bk.X) @ U0) - f.c * np.eye(c.n); p = iv.near_mask(e0, .25); D = np.einsum("ij,ki->kij", np.eye(c.n), e0)
        E = dict(ref=e0, pred=np.linalg.eigvalsh(D + A) - mus["pred"], repaired=np.linalg.eigvalsh(D + A * ~(p[:, :, None] ^ p[:, None])) - mus["repaired"]); j = np.flatnonzero((np.abs(e0) < 1.2).any(0)); d["bands"] = {n: v[:, j].round(4).tolist() for n, v in E.items()}; out[r["sid"]] = d; print(r["sid"], d["domain"], len(j), "bands")
    Path(a.out).write_text(json.dumps(out))


def merge(a):
    D = [json.loads(p.read_text()) for d in a.dirs for p in sorted(Path(d).glob("*.json"))]; Path(a.out + "_rows.json").write_text(json.dumps([r for d in D for r in d["rows"]])); Path(a.out + "_num.json").write_text(json.dumps([dict(d["head"], sec=d["sec"], **d["num"]) for d in D])); print(len(D), "structures", sum(len(d["rows"]) for d in D), "rows", len([p for d in a.dirs for p in Path(d).glob("*.fail")]), "failed")


def audit(a):
    import yaml
    c = yaml.safe_load(Path(a.config).read_text()); print(json.dumps({k: c[k] for k in ("version", "allowed_tasks", "hosts", "forbidden", "budget_gpu_h")}, ensure_ascii=False, indent=1)); print("dry run: no target read, nothing submitted")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest="mode", required=True)
    q = s.add_parser("audit"); q.add_argument("--config", default="configs/pq_v1.yaml"); q.add_argument("--dry-run", action="store_true")
    q = s.add_parser("predict"); [q.add_argument(x, required=True) for x in ("--data", "--ckpt", "--out")]; q.add_argument("--split", default="dev", choices=["train", "dev"])
    q = s.add_parser("intervene"); q.add_argument("--source", choices=["umm", "npz"], default="npz"); [q.add_argument(x) for x in ("--data", "--pred", "--out")]; q.add_argument("--model", default="DeepH-E3"); q.add_argument("--base", default=str(Path.home() / "lws")); q.add_argument("--split", default="dev"); q.add_argument("--limit-parents", type=int, default=0); q.add_argument("--shard", default="0/1"); q.add_argument("--nw", type=int, default=12); q.add_argument("--parts", default="main,sens"); q.add_argument("--resume", action="store_true", help="always on: finished structures are skipped"); q.add_argument("--dry-run", action="store_true")
    g = s.add_parser("cases"); g.set_defaults(limit_parents=0, shard="0/1"); g.add_argument("--source", choices=["umm", "npz"], default="npz"); [g.add_argument(x) for x in ("--data", "--pred", "--out", "--sids")]; g.add_argument("--base", default=str(Path.home() / "lws")); g.add_argument("--split", default="dev")
    q = s.add_parser("merge"); q.add_argument("--out", required=True); q.add_argument("dirs", nargs="+")
    a = p.parse_args(); globals()[a.mode](a)
