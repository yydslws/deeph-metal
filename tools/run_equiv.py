#!/usr/bin/env python
"""Line B (T47-T52): cache, train, overfit and arm runs with the open DeepH-E3 backbone. One GPU per process.

cache    npz of all structures of one metal (CPU)
train    pure-H training from scratch, or an arm (--arm --init) with a constant learning rate and weight averaging
Metrics on a split: five property errors on the full mesh, block-aligned H-MAE, first-order response test.
"""
import argparse, copy, json, math, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))


def cache(a):
    from deeph_metal.equiv.io import read_dir
    S = [r for r in json.loads((Path(a.root) / "structures.json").read_text()) if r["metal"] == a.metal and r["sid"].startswith("d") and (Path(a.root) / "dft" / r["sid"] / "hamiltonian.h5").exists()]
    with ThreadPoolExecutor(8) as ex: d = list(ex.map(lambda r: read_dir(Path(a.root) / "dft" / r["sid"]), S))
    out = {}
    for i, s in enumerate(d):   # float32 and one block per Hermitian pair: 4x smaller; costs < 1e-4 meV in E_W (reports/prop_v1/adapter_roundtrip.md)
        half = np.arange(len(s["rev"])) <= s["rev"]
        for k in ("cell", "pos", "vec"): out[f"{i}/{k}"] = s[k]
        out[f"{i}/pairs"], out[f"{i}/rev"], out[f"{i}/half"] = s["pairs"].astype(np.int16), s["rev"].astype(np.int32), half
        for k in "SH": out[f"{i}/{k}"] = ((s[k] + s[k][s["rev"]].transpose(0, 2, 1)) / 2)[half].astype(np.float32)
    meta = [dict(sid=r["sid"], parent=r["parent"], nelect=r["nelect"], ls=s["ls"], element=s["element"]) for r, s in zip(S, d)]
    np.savez_compressed(a.out, meta=json.dumps(meta), **out); print(len(S), "structures", len({m["parent"] for m in meta}), "parents")


def load(p):
    z = np.load(p); meta = json.loads(str(z["meta"])); out = []
    for i, m in enumerate(meta):
        r = dict(m, name=m["sid"], no=sum(2 * l + 1 for l in m["ls"]), **{k: z[f"{i}/{k}"] for k in ("cell", "pos", "rev", "vec")}); r["pairs"], r["rev"] = z[f"{i}/pairs"].astype(int), r["rev"].astype(int); h = np.flatnonzero(z[f"{i}/half"])
        for k in "SH":
            x = z[f"{i}/{k}"].astype(float); M = np.empty((len(r["rev"]),) + x.shape[1:]); M[r["rev"][h]] = x.transpose(0, 2, 1); M[h] = x; r[k] = M
        out.append(r)
    return out


def split(rows, seed=20261224):
    """By parent (one strain state = one parent): 32 train / 8 dev / 8 test. Test is written to disk only on request."""
    q = np.random.default_rng(seed).permutation(48); part = {int(i): "train" if j < 32 else "dev" if j < 40 else "test" for j, i in enumerate(q)}   # fixed before any DFT result
    return {s: [r for r in rows if part[int(r["parent"][-3:])] == s] for s in ("train", "dev", "test")}


class Evaluator:
    def __init__(self, rows, tau=.05):
        from run_prop import half_kmesh, mesh
        from deeph_metal.propagation import metrics as pm
        self.pm, self.rows, self.tau, self.c = pm, rows, tau, []
        for r in rows:
            N = r["no"] * len(r["pos"]); k, w = half_kmesh(mesh(N)); R, inv = np.unique(r["pairs"][:, :3], axis=0, return_inverse=True); inv = inv.reshape(-1)
            c = dict(N=N, inv=inv, nR=len(R), ph=np.exp(2j * np.pi * k @ R.T)); c["b"] = pm.make_basis(self.bloch(r, c, r["S"]), w, r["nelect"], np.repeat(np.arange(len(r["pos"])), r["no"]), np.tile(np.concatenate([[l] * (2 * l + 1) for l in r["ls"]]), len(r["pos"]))); c["ref"] = pm.state(self.bloch(r, c, r["H"]), c["b"], tau); self.c.append(c)

    @staticmethod
    def bloch(r, c, H):
        N, no, n = c["N"], r["no"], len(r["pos"]); M = np.zeros((c["nR"], n, n, no, no)); np.add.at(M, (c["inv"], r["pairs"][:, 3], r["pairs"][:, 4]), H); M = M.transpose(0, 1, 3, 2, 4).reshape(c["nR"], -1); X = (c["ph"] @ M).reshape(-1, N, N); return (X + X.conj().transpose(0, 2, 1)) / 2

    def one(self, i, H):
        r, c, pm = self.rows[i], self.c[i], self.pm; p = pm.state(self.bloch(r, c, H), c["b"], self.tau); out = pm.five(c["ref"], p, c["b"]); D, _ = pm.residual(c["ref"], p, c["b"]); q = pm.response(c["ref"], D, c["b"]); out["resp"] = q["value"]; out["resp_rel_err"] = abs(q["value"] / out["E_occ"] - 1); out.update({k: v for k, v in pm.components(c["ref"], D, c["b"]).items() if k in ("R_all", "R_PP", "R_PQ", "R_QQ")})
        d = H - r["H"]; s = float((d * r["S"]).sum() / (r["S"] ** 2).sum()); e = d - s * r["S"]; on = np.linalg.norm(r["vec"], axis=1) < 1e-6; out.update(sid=r["sid"], parent=r["parent"], H_MAE=1e3 * np.abs(e).mean(), H_MAE_raw=1e3 * np.abs(d).mean(), H_MAE_on=1e3 * np.abs(e[on]).mean(), H_MAE_off=1e3 * np.abs(e[~on]).mean(), H_MAE_near=1e3 * np.abs(e[~on & (np.linalg.norm(r["vec"], axis=1) < 4)]).mean(), kappa=c["b"].cond)
        return out

    def all(self, Hs, ids=None):
        with ThreadPoolExecutor(int(os.environ.get("EVAL_THREADS", 4))) as ex: return list(ex.map(self.one, ids if ids is not None else range(len(self.rows)), Hs))


def summary(rows):
    K = ("H_MAE", "H_MAE_on", "H_MAE_off", "E_W", "E_occ", "E_sub", "E_pop", "E_DOS", "resp_rel_err", "R_PP", "R_PQ", "R_QQ"); f = lambda k: np.array([r[k] for r in rows], float)
    o = {k: float(np.nanmedian(f(k))) for k in K}; o.update({k + "_mean": float(np.nanmean(f(k))) for k in K}); o["E_W_p95"] = float(np.nanpercentile(f("E_W"), 95)); o["invalid"] = float(np.mean(~np.isfinite(f("E_W")))); return o


def train(a):
    import torch
    from run_prop import half_kmesh, mesh
    from deeph_metal.equiv.data import collate, graph, to
    from deeph_metal.equiv.losses import AUX, Ref, aux_loss, loss_h
    from deeph_metal.equiv.model import HNet
    torch.manual_seed(a.seed); np.random.seed(a.seed); dev = "cuda" if torch.cuda.is_available() else "cpu"; W, rk = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    if W > 1: import torch.distributed as dist; dist.init_process_group("gloo")
    if rk: sys.stdout = open(os.devnull, "w")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); t_start = time.time(); torch.backends.cuda.matmul.allow_tf32 = False
    rows = load(a.data); sp = split(rows); tr = sp["train"][: a.n_train] if a.n_train else sp["train"]; ev = tr if a.eval_train else sp[a.eval_split]
    gs = [graph(r) for r in tr]; ge = [graph(r) for r in ev]; rmax = max(float(np.linalg.norm(r["vec"], axis=1).max()) for r in rows) + .3   # geometry only
    ck = torch.load(a.init, map_location="cpu", weights_only=False) if a.init else None; net = HNet(**ck["cfg"]) if ck else HNet(tr[0]["ls"], rmax, mid=a.mid, blocks=a.blocks); net = net.to(dev)
    if ck: net.load_state_dict(ck["ema"])
    else: print("baseline residual off/on meV", net.fit_baseline(gs))
    ema = copy.deepcopy(net).eval(); [p.requires_grad_(False) for p in ema.parameters()]; opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(.9, .99), weight_decay=0.0, amsgrad=True)
    if (out / "done").exists(): return print("already done")
    E = Evaluator(ev); log = open(out / "log.jsonl", "a"); step, used, rng = 0, 0.0, np.random.default_rng(a.seed); refs, t_cache = None, 0.0; sc = 1.0
    if (out / "last.pt").exists():
        s = torch.load(out / "last.pt", map_location=dev, weights_only=False); net.load_state_dict(s["net"]); ema.load_state_dict(s["ema"]); opt.load_state_dict(s["opt"]); step, used, sc = s["step"], s["used"], s["scale"]; rng.bit_generator.state = s["rng"]
    if a.arm != "M0":
        t0 = time.time(); refs = [Ref(g, *half_kmesh(mesh(len(r["pos"]) * r["no"])), r["nelect"], dev=dev).to("cpu") for g, r in zip(gs, tr)]
        if dev == "cuda" and sum(r.bytes() for r in refs) < 9e9: [r.to(dev) for r in refs]
        t_cache = time.time() - t0
    order = lambda: rng.permutation(len(gs))
    def losses(ix):
        b = to(collate([gs[i] for i in ix]), dev); P = net(b); H = b["H"].to(P.dtype); return P, loss_h(P, H, b["ptr"]), b["ptr"]
    if a.arm != "M0" and step == 0:   # fixed training batches set the scale once
        g1 = g2 = 0
        for q in range(4):
            ix = list(range(q * a.bs, (q + 1) * a.bs)); P, lh, ptr = losses(ix); la = aux_loss(a.arm, [refs[i].to(dev) for i in ix], P, ptr); u = torch.autograd.grad(lh, P, retain_graph=True)[0].norm(); v = torch.autograd.grad(la, P)[0].norm(); g1, g2 = g1 + float(u), g2 + float(v)
        sc = float(np.clip(g1 / max(g2, 1e-30), 1e-6, 1e6)); print("aux scale", sc)
    def evaluate(tag):
        if W > 1: dist.barrier()
        t0 = time.time(); Hs = []
        with torch.no_grad():
            for j, g in enumerate(ge):
                if j % W != rk: continue
                P = ema(to(collate([g]), dev)); Hs.append(P.double().cpu().numpy())
        r = E.all(Hs, list(range(rk, len(ge), W)))
        if W > 1: z = [None] * W; dist.all_gather_object(z, r); r = sorted(sum(z, []), key=lambda q: q['sid'])
        if rk: return
        s = summary(r); s.update(tag=tag, step=step, sec=used, eval_sec=time.time() - t0, peak_gb=torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else 0, cache_sec=t_cache, scale=sc, arm=a.arm, lam=a.lam, seed=a.seed); log.write(json.dumps(s) + "\n"); log.flush(); (out / f"eval_{tag}.json").write_text(json.dumps(r)); print(tag, step, round(used), {k: round(v, 5) for k, v in s.items() if k in ("H_MAE", "E_W", "E_occ", "E_pop", "E_DOS", "resp_rel_err", "E_W_p95")}, flush=True); return s
    def save(name): rk or torch.save(dict(cfg=net.cfg, net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step, used=used, scale=sc, rng=rng.bit_generator.state, args=vars(a)), out / f"{name}.pt")
    if step == 0: evaluate("init")
    todo = []; stepmarks = [int(x) for x in a.eval_steps.split(",") if x]; secmarks = [float(x) for x in a.eval_secs.split(",") if x]; next_ev = used + a.eval_every; bad, wall = 0, 0.0; hist = []
    while used < a.seconds and step < a.max_steps and wall < a.wall:
        if dev == "cuda": torch.cuda.synchronize()
        t0 = time.time()
        if len(todo) < a.bs * W: todo = list(order())
        ix, todo = todo[rk * a.bs: (rk + 1) * a.bs], todo[a.bs * W:]
        if a.schedule == "cosine":
            f = min(used / a.seconds, step / a.max_steps if a.max_steps < 10 ** 8 else 0) if a.max_steps < 10 ** 8 else used / a.seconds; lr = a.lr * min(1, (step + 1) / 200) * (0.01 + .99 * .5 * (1 + math.cos(math.pi * min(f, 1))))
        else: lr = a.lr * min(1, (step + 1) / 50)
        for q in opt.param_groups: q["lr"] = lr
        P, lh, ptr = losses(ix); L = lh
        if a.arm != "M0": la = aux_loss(a.arm, [refs[i].to(dev) for i in ix], P, ptr); L = L + a.lam * sc * la
        opt.zero_grad(set_to_none=True); L.backward()
        if W > 1:
            q = [p for p in net.parameters() if p.requires_grad]; v = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in q]); dist.all_reduce(v); v /= W; k = 0
            for p in q: p.grad = v[k: k + p.numel()].view_as(p).clone(); k += p.numel()
        n = torch.nn.utils.clip_grad_norm_(net.parameters(), a.clip)
        if torch.isfinite(n): opt.step()
        else: bad += 1; assert bad < 20, "non-finite gradients"
        step += 1; d = min(a.ema, (1 + step) / (10 + step))
        with torch.no_grad(): torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - d)
        hist.append(float(lh.detach()))
        if dev == "cuda": torch.cuda.synchronize()
        used += time.time() - t0
        if W > 1: u = torch.tensor([used, time.time() - t_start]); dist.broadcast(u, 0); used, wall = u.tolist()
        else: wall = time.time() - t_start
        if step in stepmarks: evaluate(f"step{step}"); save(f"step{step}")
        while secmarks and used >= secmarks[0]: s = secmarks.pop(0); (evaluate(f"sec{int(s)}"), save(f"sec{int(s)}")) if used - s < 60 else None
        if used >= next_ev: next_ev = used + a.eval_every; print("loss_h", 1e3 * np.mean(hist), "steps/s", len(hist) / a.eval_every, "skipped", bad); hist = []; evaluate("mid"); save("last")
    if used < a.seconds and step < a.max_steps: save("last"); print("paused at", step, round(used), "s; rerun the same command to continue"); return
    evaluate("final"); save("last")
    if rk: return
    (out / "done").write_text(f"{step} {used} {time.time()-t_start}\n")
    b = HNet(**net.cfg).to(dev); b.load_state_dict(torch.load(out / "last.pt", map_location=dev, weights_only=False)["ema"]); q = to(collate([ge[0]]), dev)
    with torch.no_grad(): print("reload max diff", float((b(q) - ema(q)).abs().max()), "wall", time.time() - t_start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest="mode", required=True); c = s.add_parser("cache"); c.add_argument("--root"); c.add_argument("--metal"); c.add_argument("--out"); t = s.add_parser("train")
    for n, d in dict(data=None, out=None, init="", mid="64x0e+32x1o+16x2e+8x3o+8x4e", arm="M0", schedule="cosine", eval_steps="", eval_secs="", eval_split="dev").items(): t.add_argument("--" + n.replace("_", "-"), default=d)
    for n, d in dict(blocks=3, seed=0, n_train=0, bs=2, max_steps=10 ** 9).items(): t.add_argument("--" + n.replace("_", "-"), type=int, default=d)
    for n, d in dict(lam=0.0, lr=2e-3, clip=10.0, ema=.999, seconds=3000, wall=1e9, eval_every=600).items(): t.add_argument("--" + n.replace("_", "-"), type=float, default=d)
    t.add_argument("--eval-train", action="store_true"); a = p.parse_args(); dict(cache=cache, train=train)[a.mode](a)
