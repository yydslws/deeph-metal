"""build_kcache.py PACK.pt OUTDIR [--length 28] [--tau 0.05] [--shard i/n]: reference eigenvectors on disk, one folder per structure."""
import argparse, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from deeph_metal.equiv import losses as L  # noqa: E402
from deeph_metal.equiv.blocks import Blocks, graph  # noqa: E402
from deeph_metal.io.openmx import NUMBER  # noqa: E402

p = argparse.ArgumentParser(); p.add_argument("pack"); p.add_argument("out"); p.add_argument("--length", type=float, default=28.0); p.add_argument("--tau", type=float, default=0.05); p.add_argument("--shard", default="0/1"); a = p.parse_args()
assert "locked_test" not in a.pack; i, n = map(int, a.shard.split("/")); rows = torch.load(a.pack, weights_only=False)[i::n]; dev = "cuda" if torch.cuda.is_available() else "cpu"; t0, size = time.time(), 0
for s in rows:
    d = Path(a.out) / s["name"]
    if (d / "meta.npz").exists(): continue
    r = L.build_cache(graph(s, Blocks({NUMBER[e]: l for e, l in s["ls"].items()}), NUMBER, dev), d, a.tau, a.length, dev, chunk=1); size += (d / "V.npy").stat().st_size; print(s["name"], r, round(time.time() - t0), "s", round(size / 1e9, 2), "GB", flush=True)
