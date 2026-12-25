"""Read-only diagnosis of finished C runs: is the gap to DFT in-sample or out-of-sample, and which part of the error carries it?
diagC.py METAL_V2 OUT.jsonl RUN [n_val n_train]"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
R = Path(sys.argv[1]); sys.path[:0] = [str(R / "code/src"), str(R / "code/scripts/train_sczd")]
from deeph_metal.equiv import losses as L
from deeph_metal.equiv.model import MetalDeepHE3
from deeph_metal.io.openmx import load_pack
from train import Evaluator
out, run = Path(sys.argv[2]), sys.argv[3]; nv, nt = (int(x) for x in (sys.argv[4:6] or (60, 60))); dev = "cuda" if torch.cuda.is_available() else "cpu"; tau = 0.05
d = torch.load(R / "runs" / run / "last.pt", map_location="cpu", weights_only=False); net = MetalDeepHE3(**d["cfg"]); net.load_state_dict(d["ema"]); net = net.to(dev).eval()
pick = lambda r, n: [r[i] for i in np.unique(np.linspace(0, len(r) - 1, n).round().astype(int))]
f = open(out, "a")
with torch.no_grad():
    for split, n in (("val", nv), ("train", nt)):
        rows = pick(load_pack(R / f"packs/C/{split}.pt"), n); ev = Evaluator(rows, net, dev, tau); real = ev.matrix
        for i, s in enumerate(rows):
            t = time.time(); _, g, P, m = real(i, net); H, S = g["H"], g["S"]; dH = P - H; on = g["vec"].norm(dim=1)[g["eflat"]] < 1e-6; a, b = (g["edge_index"][x][g["eflat"]] for x in (0, 1))
            z = lambda x: x.new_zeros(g["natoms"]).index_add(0, a[on], x[on]); V = z(dH * S) / z(S * S); site = (V[a] + V[b]) / 2 * S; c = (dH * S).sum() / (S * S).sum()
            var = dict(full=P, no_site=P - site, only_site=H + site, on_dft=torch.where(on, H + c * S, P), off_dft=torch.where(on, P, H + c * S)); r = dict(run=run, split=split, sid=s["name"], el=sorted(set(map(str, s["el"]))), natoms=g["natoms"], norb=g["norb"], V_rms=1e3 * float((V - V.mean()).pow(2).mean().sqrt()), H_RMSE=1e3 * float((dH - c * S).pow(2).mean().sqrt()), **{k: m[k] for k in ("H_MAE", "H_MAE_on", "H_MAE_off")})
            for k, Q in var.items(): ev.matrix = lambda *_: (s, g, Q, {}); q = ev.one(i, None); r[k] = {x: q[x] for x in ("E_W", "E_occ", "E_pop", "E_DOS")}
            X, E0, U0, _ = ev.ref[i]; kp, w = L.half_mesh(s["cell"], ev.length); w = torch.as_tensor(w, device=dev); bl = L.Bloch(g["R"], g["eflat"], g["row"], g["col"], g["norb"]); Bs = []; num = den = 0.0
            for q in range(len(kp)): C = X[q].to(dev) @ U0[q].to(dev); B = C.mH @ bl(dH, kp[q:q + 1])[0] @ C; Bs.append(B); f1 = L.dfermi(E0[q], tau); num = num + w[q] * (f1 * torch.diagonal(B).real).sum(); den = den + w[q] * f1.sum()
            dmu = num / den; p = dict(diag=0.0, near=0.0, nearfar=0.0, far=0.0)
            for q, B in enumerate(Bs):
                Y = (L.divided(E0[q], tau) * (B - dmu * torch.eye(len(B), device=dev))).abs() ** 2; dg = torch.diagonal(Y).sum(); nr = (E0[q].abs() <= .25).double(); nn = nr @ Y @ nr - (nr * torch.diagonal(Y)).sum(); fr = 1 - nr; ff = fr @ Y @ fr - (fr * torch.diagonal(Y)).sum()
                for k, v in dict(diag=dg, near=nn, far=ff, nearfar=Y.sum() - dg - nn - ff).items(): p[k] += float(w[q] * v) / g["norb"]
            r["resp"] = p; r["dmu"] = 1e3 * float(dmu); f.write(json.dumps(r) + "\n"); f.flush(); i % 15 == 0 and print(run, split, i, s["name"], round(time.time() - t, 2), "s", {k: round(r[k]["E_W"], 2) for k in var}, flush=True)
print("done", run)
