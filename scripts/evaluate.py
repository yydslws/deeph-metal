"""evaluate.py PACK.pt OUT.npz-dir --ckpt runs/x/last.pt [runs/y/last.pt ...] [--no-bands] [--transport] [--qm] [--length 28] [--shard i/n]

Per structure and model: matrix, band, occupation, population and DOS errors, the site potential V_i = Tr[H_ii S_ii] / Tr[S_ii^2]
(profiles along z), and on request sigma(mu)/tau_0, the plasma tensor and chi_0(Q_M). --no-bands skips
every diagonalisation (matrix errors and site potentials only). The row "H0" is the uncorrected start H = H0.
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "train_sczd")]
from deeph_metal.equiv import losses as L  # noqa: E402
from deeph_metal.equiv.blocks import Blocks, collate, graph  # noqa: E402
from deeph_metal.equiv.model import MetalDeepHE3  # noqa: E402
from deeph_metal.io.openmx import NUMBER, load_pack  # noqa: E402
from deeph_metal.physics.observables import E2, SPIN, chi0  # noqa: E402
from train import Evaluator  # noqa: E402


def site_potential(g, H):
    """Tr[H_ii S_ii] / Tr[S_ii^2] per atom; a rigid shift H + c S moves every entry by c."""
    on = g["vec"].norm(dim=1)[g["eflat"]] < 1e-6; i = g["edge_index"][0][g["eflat"][on]]; S = g["S"][on]; z = lambda x: x.new_zeros(g["natoms"]).index_add(0, i, x); return (z(H[on].double() * S) / z(S * S)).cpu().numpy()


def gradient(bl, flat, k, cell):
    """dM/dk_a in eV Angstrom (a = x, y, z), phases as in Bloch."""
    A = bl.R @ cell; ph = 2 * math.pi * (bl.R @ torch.as_tensor(k, dtype=torch.float64, device=flat.device)); c, s = torch.cos(ph)[bl.r], torch.sin(ph)[bl.r]; out = []
    for a in range(3): f = flat * A[bl.r, a]; z = flat.new_zeros(bl.n ** 2); M = torch.complex(z.index_add(0, bl.idx, -s * f), z.index_add(0, bl.idx, c * f)).reshape(bl.n, bl.n); out.append((M + M.mH) / 2)
    return torch.stack(out)


def solve(bl, S, H, k, cell=None):
    Sk, Hk = bl(S, k[None])[0], bl(H, k[None])[0]; C = torch.linalg.cholesky(Sk); A = torch.linalg.solve_triangular(C, torch.linalg.solve_triangular(C, Hk, upper=False).mH, upper=False)
    if cell is None: return torch.linalg.eigvalsh((A + A.mH) / 2), None
    e, U = torch.linalg.eigh((A + A.mH) / 2); P = torch.linalg.solve_triangular(C.mH, U, upper=True); d = lambda M: torch.stack([(P.conj() * (m @ P)).sum(0).real for m in M]); return e, (d(gradient(bl, H, k, cell)) - e * d(gradient(bl, S, k, cell))).T


def transport(g, s, H, length, tau, grid):
    """(hbar omega_p)^2 tensor on mu + grid, eV^2. Bands and velocities on a half mesh of `length` Angstrom."""
    dev = H.device; kp, w = L.half_mesh(s["cell"], length); w = torch.as_tensor(w, device=dev); bl = L.Bloch(g["R"], g["eflat"], g["row"], g["col"], g["norb"]); E, V = zip(*[solve(bl, g["S"], H, k, g["cell"]) for k in kp]); E, V = torch.stack(E), torch.stack(V); mu = L.solve_mu(E, w, s["nelect"], tau)
    f = -L.dfermi(E[None] - mu - torch.as_tensor(grid, device=dev)[:, None, None], tau); return (4 * math.pi * E2 / float(torch.linalg.det(g["cell"]).abs()) * SPIN * torch.einsum("mkn,k,kna,knb->mab", f, w, V, V)).cpu().numpy(), dict(E=(E - mu).float().cpu().numpy(), w=w.cpu().numpy())


def nesting(g, s, H, tau, mesh=(12, 12, 6)):
    """chi_0 at Gamma and Q_M = b_1 / 2 in states / eV / Angstrom^3; meaningful for the primitive cell only."""
    k = np.stack(np.meshgrid(*[np.arange(n) / n for n in mesh], indexing="ij"), -1).reshape(-1, 3); key = [tuple(int(round(-x * n)) % n for x, n in zip(q, mesh)) for q in k]; ix = {tuple(int(round(x * n)) for x, n in zip(q, mesh)): i for i, q in enumerate(k)}; bl = L.Bloch(g["R"], g["eflat"], g["row"], g["col"], g["norb"]); E = [None] * len(k)
    for i, q in enumerate(k):
        j = ix[key[i]]; E[i] = E[j] if j < i else solve(bl, g["S"], H, q)[0]
    E = torch.stack(E); mu = float(L.solve_mu(E, torch.full((len(E),), 1 / len(E), dtype=torch.float64, device=E.device), s["nelect"], tau)); vol = float(torch.linalg.det(g["cell"]).abs()); return [chi0(E.cpu().numpy(), mesh, q, vol, tau, mu) for q in ((0, 0, 0), (mesh[0] // 2, 0, 0))]


def main():
    p = argparse.ArgumentParser(); a = p.add_argument; a("pack"); a("out"); a("--ckpt", nargs="+", default=[]); a("--names", nargs="+"); a("--transport", action="store_true"); a("--qm", action="store_true"); a("--no-bands", action="store_true"); a("--length", type=float, default=28.0); a("--tau", type=float, default=0.05); a("--shard", default="0/1"); a("--match", default=""); a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; i, n = map(int, a.shard.split("/")); rows = [s for s in load_pack(a.pack) if a.match in s["name"]][i::n]; nets = {}; out = Path(a.out); out.mkdir(parents=True, exist_ok=True); grid = np.linspace(-.3, .3, 61)
    for q, c in enumerate(a.ckpt): d = torch.load(c, map_location="cpu", weights_only=False); m = MetalDeepHE3(**d["cfg"]); m.load_state_dict(d["ema"]); nets[a.names[q] if a.names else Path(c).parent.name] = m.to(dev).eval()
    zero = type("Zero", (), dict(__call__=lambda self, b: b["H0"], map=Blocks({NUMBER[e]: l for s in rows for e, l in s["ls"].items()})))(); models = {"H0": zero, **nets}
    ev = {k: Evaluator(rows, m, dev, a.tau, a.length) for k, m in models.items()}; shared = ev["H0"].ref
    for j, s in enumerate(rows):
        f = out / f"{s['name']}.json"; old = json.loads(f.read_text()) if f.exists() else {}; todo = [k for k in models if k not in old]
        if not todo: continue
        t = time.time(); shared.clear(); r = dict(old)
        with torch.no_grad():
            g0 = graph(s, zero.map, NUMBER, dev); r.setdefault("ref", dict(el=list(s["el"]), pos=np.asarray(s["pos"]).tolist(), cell=np.asarray(s["cell"]).tolist(), group=s["group"], V=site_potential(g0, g0["H"]).tolist()))
            if a.transport and "drude" not in r["ref"]: D, b = transport(g0, s, g0["H"], a.length, a.tau, grid); r["ref"].update(drude=D.tolist())
            if a.qm and "chi0" not in r["ref"]: r["ref"]["chi0"] = nesting(g0, s, g0["H"], a.tau)
            for k in todo:
                ev[k].ref = shared; _, g, P, m = ev[k].matrix(j, models[k]); r[k] = m if a.no_bands else ev[k].one(j, models[k]); r[k]["V"] = site_potential(g, P).tolist()
                if a.transport: r[k]["drude"] = transport(g, s, P, a.length, a.tau, grid)[0].tolist()
                if a.qm: r[k]["chi0"] = nesting(g, s, P, a.tau)
        f.write_text(json.dumps(r)); print(s["name"], {k: [round(r[k][m], 5) for m in ("H_MAE", "E_W", "E_occ") if m in r[k]] for k in models}, round(time.time() - t), "s", flush=True)


if __name__ == "__main__": main()
