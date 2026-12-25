"""resplit.py METAL_V2 OUT [--dry]: packs/C -> one more held-out level. Reads packs/C only, writes OUT/{train,val}.pt.
train: all configurations but the last of every training composition. val: those held-out configurations (seen composition, new
configuration) plus the old val set (new composition). The test split is not touched."""
import json, sys
from collections import Counter
from pathlib import Path
R, out, dry = Path(sys.argv[1]), Path(sys.argv[2]), "--dry" in sys.argv; par = lambda s: s.rsplit("_", 1)[0]
if dry: have = {p.stem for p in (R / "each/C").glob("*.pt")}; rows = [r for r in json.load(open(R / "C/structures.json")) if r["sid"] in have]; T, V = ([r["sid"] for r in rows if r["split"] == x] for x in ("train", "val"))
else: import torch; A, B = (torch.load(R / f"packs/C/{x}.pt", weights_only=False) for x in ("train", "val")); T, V = ([s["name"] for s in x] for x in (A, B))
last = {}; [last.__setitem__(par(s), max(s, last.get(par(s), s))) for s in T]; held = set(last.values()); assert not {par(s) for s in T} & {par(s) for s in V} and min(Counter(map(par, T)).values()) > 1
print("train", len(T) - len(held), "compositions", len(last), "| val seen", len(held), "| val new", len(V), "compositions", len({par(s) for s in V}))
if not dry: out.mkdir(parents=True); torch.save([s for s in A if s["name"] not in held], out / "train.pt"); torch.save([s for s in A if s["name"] in held] + B, out / "val.pt")
