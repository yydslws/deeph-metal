"""structures.json -> scf/<sid>/{h0,scf}.dat and list.txt. Usage: prepare.py ROOT [density_1/k_Angstrom]"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from deeph_metal.io.openmx import write_input  # noqa: E402

DATA = "/home/dftcourse/from_suzhou/software/openmx3.9/DFT_DATA19"
root = Path(sys.argv[1]); rows = json.loads((root / "structures.json").read_text())
for r in rows:
    d = root / "scf" / r["sid"]; d.mkdir(parents=True, exist_ok=True); den = r.get("kdensity", 60.0); o = np.argsort(r["el"], kind="stable"); el = [r["el"][i] for i in o]; fr = np.asarray(r["frac"])[o]
    # H0 is assembled from superposed atomic densities before the first diagonalisation, so it needs no k mesh
    write_input(d / "h0.dat", el, r["cell"], fr, DATA, maxiter=1, k=[1, 1, 1])
    # charge sloshing: with RMM-DIISK a 72-atom CsV3Sb5 cell and a 54-atom Nb cell need about twice as many steps
    big = dict(mixer="RMM-DIISH", mix=0.2, maxmix=0.5, pulay=8) if len(el) >= 30 else {}
    write_input(d / "scf.dat", el, r["cell"], fr, DATA, **{"density": den, **big, **r.get("scf", {})})
rows.sort(key=lambda r: -len(r["el"]) * r.get("weight", 1))
(root / "list.txt").write_text("\n".join(r["sid"] for r in rows) + "\n"); print(len(rows), "structures")
