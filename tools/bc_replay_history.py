import csv, math, sys
from pathlib import Path
root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
for name in ("mp12k", "24elem_ood"):
    p = root / "reports" / ("t05_t07_" + name) / "results.csv"
    with p.open(newline="") as f:
        dev = [r for r in csv.DictReader(f)
               if r["action"] == "prefix" and r["split"] == "router_dev"]
    rows = [r for r in dev if math.isfinite(float(r["E_W_meV"]))]
    assert len({r["parent_id"] for r in rows}) == len(rows)
    assert all(math.isfinite(float(r["D_M"])) and float(r["cond_S_max"]) > 0 for r in rows)
    def bad(r):
        return int(float(r["E_W_meV"]) > 10)
    print(name, "dev, finite, bad", len(dev), len(rows), sum(map(bad, rows)))
    for t in (0.2692137158019074, 0.41637674020486937):
        a = [r for r in rows if float(r["D_M"]) <= t]
        print("D_M <=", t, "accepted, bad", len(a), sum(map(bad, a)))
    for low in (True, False):
        a = [r for r in rows if (float(r["cond_S_max"]) < 1000) == low]
        print("cond < 1000", low, "n, bad", len(a), sum(map(bad, a)))
    for label, fn in (("D_M", lambda r: float(r["D_M"])),
                      ("-cond", lambda r: -float(r["cond_S_max"]))):
        a = sorted(rows, key=lambda r: (fn(r), r["structure_id"]))
        n = round(2*len(a)/3)
        errors = 0
        curve = []
        for j, r in enumerate(a, 1):
            errors += bad(r)
            curve.append(errors/j)
        print(label, "AURC, accepted, bad", sum(curve)/len(a), n, sum(map(bad, a[:n])))
