"""pack.py ROOT OUT split [split ...] [--unlock-test]: dft/<sid>/ -> OUT/<split>.pt, plus the audit of every packed structure in OUT/audit_<split>.csv."""
import csv, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch  # noqa: E402

from deeph_metal.equiv import losses as L  # noqa: E402
from deeph_metal.equiv.blocks import Blocks, graph  # noqa: E402
from deeph_metal.io.openmx import NUMBER, pack  # noqa: E402

root, out = Path(sys.argv[1]), Path(sys.argv[2]); unlock = "--unlock-test" in sys.argv
for split in [x for x in sys.argv[3:] if not x.startswith("--")]:
    info = pack(root, split, out / f"{split}.pt", unlock); print(json.dumps(info), flush=True); rows = []
    for s in torch.load(out / f"{split}.pt", weights_only=False):
        no = s["no"][s["pairs"][:, 3:]]; s["ptr"] = np.concatenate([[0], np.cumsum(no.prod(1))]); g = graph(s, Blocks({NUMBER[e]: l for e, l in s["ls"].items()}), NUMBER); bl = L.Bloch(g["R"], g["eflat"], g["row"], g["col"], g["norb"]); k = np.array([[0, 0, 0], [.5, 0, 0], [.21, .37, .43]]); e = torch.linalg.eigvalsh(bl(g["S"], k))
        herm = max(float((g[m] - g[m][g["tperm"]]).abs().max()) for m in ("S", "H0", "H")); on = g["vec"].norm(dim=1)[g["eflat"]] < 1e-6; d = (g["H"] - g["H0"]).abs(); rows.append(dict(sid=s["name"], natoms=g["natoms"], norb=g["norb"], edges=len(g["vec"]), smin=float(e.min()), cond=float((e[:, -1] / e[:, 0]).max()), hermiticity=herm, dH_on_meV=1e3 * float(d[on].mean()), dH_off_meV=1e3 * float(d[~on].mean()), finite=bool(torch.isfinite(g["H"]).all())))
    with open(out / f"audit_{split}.csv", "w") as f: w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
    print(split, "S min eigenvalue %.2e" % min(r["smin"] for r in rows), "max cond %.1e" % max(r["cond"] for r in rows), "max hermiticity %.1e" % max(r["hermiticity"] for r in rows), flush=True)
