"""Train or evaluate one arm of MetalDeepHE3 under a fixed wall-clock budget of training steps.

train.py --pack packs/A --out runs/x --arm L3 --lr-mode lindhard --prior h0 --seconds 3600 [--init base.pt] [--cache kcache/A]
Only optimiser steps count towards --seconds; evaluation and checkpointing do not. Resumes from <out>/last.pt.
--step-time T charges T seconds per step instead of the measured time: nodes differ by up to a factor of two, so T comes from bench.sbatch, which times all arms on one node.
"""
from __future__ import annotations

import argparse, copy, json, math, os, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from deeph_metal.equiv import losses as L  # noqa: E402
from deeph_metal.equiv.blocks import collate, graph, to  # noqa: E402
from deeph_metal.equiv.model import MetalDeepHE3  # noqa: E402
from deeph_metal.io.openmx import NUMBER, load_pack  # noqa: E402
from deeph_metal.physics.observables import SPIN  # noqa: E402


def parse():
    p = argparse.ArgumentParser(); a = p.add_argument
    a("--pack", required=True); a("--out", required=True); a("--cache", default=""); a("--init", default=""); a("--arm", default="L0", choices=L.ARMS); a("--lam", type=float, default=1.0); a("--m", type=int, default=4)
    a("--lr-mode", default="lindhard"); a("--prior", default="h0"); a("--mid", default="128x0e+64x1o+32x2e+16x3o+16x4e"); a("--blocks", type=int, default=3); a("--seed", type=int, default=0); a("--seconds", type=float, default=3600); a("--wall", type=float, default=1e9); a("--step-time", type=float, default=0.0)
    a("--lr", type=float, default=3e-3); a("--schedule", default="cosine", choices=("cosine", "constant")); a("--clip", type=float, default=1.0); a("--ema", type=float, default=0.999); a("--max-edges", type=int, default=16000); a("--n-train", type=int, default=0); a("--eval-split", default="val"); a("--eval-train", action="store_true"); a("--evals", type=int, default=4); a("--mark-stride", type=int, default=3); a("--eval-only", action="store_true"); a("--tau", type=float, default=0.05)
    return p.parse_args()


def batches(rows, rng, max_edges):
    """Random order, filled greedily up to an edge budget (memory follows edges: 0.7 GB per 1000 with three blocks); a larger structure forms its own batch.
    Operator dispatch on the CPU sets a floor of 0.6 s per step, so small batches waste the GPU: 3.4 structures/s at 5000 edges, 8.3 at 15000, 9.4 at 26000 (RTX 4090)."""
    out, cur, n = [], [], 0
    for i in rng.permutation(len(rows)):
        k = len(rows[i]["pairs"])
        if cur and n + k > max_edges: out.append(cur); cur, n = [], 0
        cur.append(int(i)); n += k
    return out + [cur]


class Evaluator:
    """Validation metrics on a half mesh of `length` Angstrom, FP64 on the device. The reference state is computed once per structure."""
    def __init__(self, rows, net, dev, tau, length=18.0, window=0.25): self.rows, self.net, self.dev, self.tau, self.length, self.window, self.ref = rows, net, dev, tau, length, window, {}

    def solve(self, bl, X, H, k): A = X.mH @ bl(H, k) @ X; return torch.linalg.eigh((A + A.mH) / 2)

    def matrix(self, i, net):
        s = self.rows[i]; g = graph(s, self.net.map, NUMBER, self.dev); b = collate([g]); P = net(b).double(); H, S = b["H"], b["S"]; d = P - H; c = (d * S).sum() / (S * S).sum(); r = b["vec"].norm(dim=1)[b["eflat"]]; o = r < 1e-6; x = (d - c * S).abs()
        return s, g, P, dict(sid=s["name"], natoms=g["natoms"], H_MAE=1e3 * float(x.mean()), H_MAE_raw=1e3 * float(d.abs().mean()), H_MAE_on=1e3 * float(x[o].mean()), H_MAE_off=1e3 * float(x[~o].mean()))

    def one(self, i, net):
        s, g, P, out = self.matrix(i, net); H, S = g["H"], g["S"]; N = g["norb"]; tau = self.tau; kp, w = L.half_mesh(s["cell"], self.length); w = torch.as_tensor(w, device=self.dev); bl = L.Bloch(g["R"], g["eflat"], g["row"], g["col"], N)
        X, e0, U0, e1, U1 = [], [], [], [], []; hit = self.ref.get(i)
        for q in range(len(kp)):
            k = kp[q:q + 1]
            if hit is None: Lc = torch.linalg.cholesky(bl(S, k)[0]); Xi = torch.linalg.solve_triangular(Lc.mH, torch.eye(N, dtype=Lc.dtype, device=self.dev), upper=True); e, U = self.solve(bl, Xi, H, k[0:1]); X.append(Xi); e0.append(e[0]); U0.append(U[0])
            else: Xi = hit[0][q].to(self.dev)
            e, U = self.solve(bl, Xi, P, k); e1.append(e[0]); U1.append(U[0])
        if hit is None: E0 = torch.stack(e0); mu0 = L.solve_mu(E0, w, s["nelect"], tau); hit = ([v.cpu() for v in X], E0 - mu0, [v.cpu() for v in U0], mu0); (N < 700) and self.ref.__setitem__(i, hit)
        E1 = torch.stack(e1); E1 = E1 - L.solve_mu(E1, w, s["nelect"], tau); E0 = hit[1]; m = E0.abs() <= self.window; ww = w[:, None].expand_as(E0); D = (E1 - E0).abs(); occ = pop = 0.0; atom = torch.repeat_interleave(torch.arange(g["natoms"], device=self.dev), torch.as_tensor(s["no"], device=self.dev))
        for q in range(len(kp)):
            V = hit[2][q].to(self.dev); f0, f1 = L.fermi(E0[q], tau), L.fermi(E1[q], tau); M = (V.mH @ U1[q]).abs() ** 2; occ += float(w[q] * (M * (f0[:, None] - f1[None]) ** 2).sum()); Xi = hit[0][q].to(self.dev); Sk = bl(S, kp[q:q + 1])[0]; dens = lambda Z, f: (((Xi @ Z) * f) @ (Xi @ Z).mH); pop = pop + w[q] * ((dens(U1[q], f1) - dens(V, f0)) * Sk.T).sum(1).real
        grid = torch.arange(-.5, .501, .01, device=self.dev, dtype=torch.float64); sg = 0.05; dos = lambda E: SPIN * torch.stack([(ww * torch.exp(-.5 * ((x_ - E) / sg) ** 2)).sum() for x_ in grid]) / (sg * math.sqrt(2 * math.pi)) / g["natoms"]
        out.update(E_W=1e3 * float((ww * D)[m].sum() / ww[m].sum()) if m.any() else float("nan"), E_occ=math.sqrt(occ / N), E_pop=float(torch.zeros(g["natoms"], dtype=torch.float64, device=self.dev).index_add(0, atom, SPIN * pop).abs().mean()), E_DOS=float((dos(E1) - dos(E0)).abs().sum() * .01)); return out

    @torch.no_grad()
    def all(self, net, stride=1): return [self.one(i, net) for i in range(0, len(self.rows), stride)]


def summary(r): return {k: float(np.nanmean([x[k] for x in r])) for k in r[0] if k not in ("sid",)} | {k + "_med": float(np.nanmedian([x[k] for x in r])) for k in ("H_MAE", "E_W", "E_occ")}


def main():
    a = parse(); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); krng = torch.Generator().manual_seed(a.seed + 1); dev = "cuda" if torch.cuda.is_available() else "cpu"; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if (out / "done").exists() and not a.eval_only: return print(out, "already finished")
    tr = load_pack(Path(a.pack) / "train.pt"); tr = tr[: a.n_train] if a.n_train else tr; ev = tr if a.eval_train else load_pack(Path(a.pack) / f"{a.eval_split}.pt"); om = {NUMBER[e]: l for s in tr + ev for e, l in s["ls"].items()}; rmax = max(float(np.linalg.norm(s["vec"], axis=1).max()) for s in tr + ev) + .3
    ck = torch.load(a.init, map_location="cpu", weights_only=False) if a.init else None; cfg = dict(orbital_map=om, r_max=rmax, mid=a.mid, blocks=a.blocks, prior=a.prior, lr_mode=a.lr_mode) if ck is None else ck["cfg"]; net = MetalDeepHE3(**cfg).to(dev)
    graphs = [] if a.eval_only else [graph(s, net.map, NUMBER) for s in tr]; bloch = [L.Bloch(g["R"], g["eflat"], g["row"], g["col"], g["norb"]) for g in graphs] if a.arm != "L0" else []  # built once, in host memory
    if ck: net.load_state_dict(ck["ema"])
    else: net.fit_normaliser([collate([g]) for g in graphs[:: max(1, len(tr) // 120)]])
    ema = copy.deepcopy(net).eval().requires_grad_(False); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(.9, .99), weight_decay=0.0, amsgrad=True); E = Evaluator(ev, net, dev, a.tau); step, used, scale, marks = 0, 0.0, [0.0, 0.0], 0  # scale: running output-gradient norms of loss_h and aux
    if (out / "last.pt").exists(): s = torch.load(out / "last.pt", map_location=dev, weights_only=False); net.load_state_dict(s["net"]); ema.load_state_dict(s["ema"]); opt.load_state_dict(s["opt"]); step, used, scale, marks = s["step"], s["used"], s["scale"], s["marks"]; rng.bit_generator.state = s["rng"]; krng.set_state(s["krng"].cpu())
    caches = [L.KCache(Path(a.cache) / s["name"], ram=not a.arm.startswith("L4")) for s in tr] if a.arm != "L0" else None  # C: 26 GB in host memory
    dense = [tuple(x.pin_memory() if dev == "cuda" else x for x in c.load(np.arange(c.nk), "cpu")) for c in caches] if a.arm.startswith("L4") else None  # full meshes are read from disk once and stay in host memory
    log = open(out / "log.jsonl", "a")
    if step == 0: print("params", sum(p.numel() for p in net.parameters()), "train", len(tr), "eval", len(ev), "r_max %.2f" % rmax, "irreps", net.map.irreps, flush=True)

    def forward(ix):
        b = to(collate([graphs[i] for i in ix]), dev); P = net(b); aux = P.new_zeros(()); g2 = 0.0; lh = L.loss_h(P, b["H"], b["fptr"])
        if a.arm != "L0":
            for n, i in enumerate(ix):
                lo, hi = b["fptr"][n], b["fptr"][n + 1]; full = tuple(x.to(dev, non_blocking=True) for x in dense[i]) if dense else None
                d = P[lo:hi] - b["H"][lo:hi].to(P); q = d.detach().requires_grad_(); v = L.aux_loss(a.arm, caches[i], bloch[i].to(dev), q, a.m, krng, full); g = torch.autograd.grad(v, q)[0]; g2 = g2 + (g ** 2).sum(); aux = aux + (v.detach() + (g * (d - q.detach())).sum()) / len(ix)  # value v, gradient dv/dd; the k-space graph of one structure is freed before the next
        return lh, aux, (float(torch.autograd.grad(lh, P, retain_graph=True)[0].norm()), float(g2) ** .5 / len(ix)) if a.arm != "L0" else (0.0, 0.0)

    def evaluate(tag):  # intermediate marks use every third structure, the final evaluation uses all
        t = time.time(); r = E.all(ema, 1 if tag.startswith("final") else a.mark_stride); s = summary(r) | dict(tag=tag, step=step, sec=used, eval_sec=time.time() - t, peak_gb=torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else 0.0, scale=scale, arm=a.arm, lam=a.lam, lr_mode=net.cfg["lr_mode"], prior=net.cfg["prior"], seed=a.seed)
        (out / f"eval_{tag}.json").write_text(json.dumps(r)); log.write(json.dumps(s) + "\n"); log.flush(); print(tag, step, round(used), {k: round(s[k], 5) for k in ("H_MAE", "H_MAE_med", "H_MAE_on", "H_MAE_off", "E_W", "E_occ", "E_pop", "E_DOS", "eval_sec", "peak_gb")}, flush=True)

    def save(): torch.save(dict(cfg=net.cfg, net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step, used=used, scale=scale, marks=marks, rng=rng.bit_generator.state, krng=krng.get_state(), args=vars(a)), out / "tmp.pt"); os.replace(out / "tmp.pt", out / "last.pt")
    if a.eval_only: return evaluate(f"final_{a.eval_split}")
    if a.arm != "L0" and step == 0:  # start of the running norms: eight training batches
        for ix in batches(tr, np.random.default_rng(0), a.max_edges)[:8]: lh, la, n = forward(ix); scale = [x + y / 8 for x, y in zip(scale, n)]; del lh, la  # or two graphs would be alive during the next forward pass
    todo, t_start, bad, hist, dt, t_save = [], time.time(), 0, [], [], time.time()
    while used < a.seconds and time.time() - t_start < a.wall:
        if not todo: todo = batches(tr, rng, a.max_edges)
        dev == "cuda" and torch.cuda.synchronize(); t0 = time.time(); f = min(used / a.seconds, 1.0); lr = a.lr * min(1, (step + 1) / 200) * ((0.01 + .99 * .5 * (1 + math.cos(math.pi * f))) if a.schedule == "cosine" else 1.0)
        for q in opt.param_groups: q["lr"] = lr
        # aux is quadratic in the error, loss_h linear: a fixed weight fades out as training proceeds. The running norms come from past batches only, so the sampled gradient keeps its expectation.
        lh, la, n = forward(todo.pop()); opt.zero_grad(set_to_none=True); (lh + a.lam * scale[0] / max(scale[1], 1e-30) * la).backward(); gn = torch.nn.utils.clip_grad_norm_(net.parameters(), a.clip)
        if torch.isfinite(gn):
            opt.step(); scale = [.98 * x + .02 * y for x, y in zip(scale, n)]
            with torch.no_grad(): [x.lerp_(y, 1 - min(a.ema, (1 + step) / (10 + step))) for x, y in zip(ema.parameters(), net.parameters())]
        else: bad += 1
        dev == "cuda" and torch.cuda.synchronize(); dt.append(time.time() - t0); used += a.step_time or dt[-1]; step += 1; hist.append((float(lh.detach()), float(la.detach())))
        if step % 200 == 0: print("step", step, round(used), "loss_h %.3f meV aux %.3e" % (1e3 * np.mean([h[0] for h in hist[-200:]]), np.mean([h[1] for h in hist[-200:]])), "lr %.1e" % lr, "bad", bad, flush=True)
        if used >= (marks + 1) * a.seconds / a.evals and used < a.seconds: marks += 1; evaluate(f"m{marks}"); save()
        if time.time() - t_save > 600: save(); t_save = time.time()
    print("median step %.3f s, mean %.3f s" % (np.median(dt[5:] or [0]), np.mean(dt[5:] or [0])), flush=True)
    save(); (used >= a.seconds) and (evaluate("final"), (out / "done").write_text(str(step)))
    if net.head is not None: print("alpha", (1 + torch.tanh(ema.head.alpha)).cpu().numpy().round(3).tolist(), "sigma", (torch.nn.functional.softplus(ema.head.sig) + ema.head.sigma_min).cpu().numpy().round(3).tolist())


if __name__ == "__main__":
    main()
