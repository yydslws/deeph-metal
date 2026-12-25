"""by_element.py: error amplification E_W / H_MAE of structures with and without an element.

metals.csv: public UMM predictions against our own OpenMX DFT; "real" = 150 JARVIS metals, "generated" = 139 generated metals.
Elements were picked on "real" and checked on "generated". The matched ratio compares each structure with the nine closest in condition number.
"""
import csv, math, random, re, sys
from pathlib import Path
from statistics import median

random.seed(0); R = [dict(set=d["set"], H=float(d["H_MAE_meV"]), A=float(d["E_W_meV"]) / float(d["H_MAE_meV"]), k=float(d["cond_S"]), el=set(re.findall("[A-Z][a-z]?", d["formula"]))) for d in csv.DictReader(open(Path(__file__).parent / "metals.csv"))]
for e in sys.argv[1:] or ("Sn", "Rb", "Ba", "Cs"):
    for s in ("real", "generated"):
        r = [x for x in R if x["set"] == s]; a, b = [x for x in r if e in x["el"]], [x for x in r if e not in x["el"]]
        if len(a) < 4: print(e, s, "n", len(a)); continue
        ratio = lambda v, n: median(v[:n]) / median(v[n:]); obs = ratio([x["A"] for x in a + b], len(a)); v = [x["A"] for x in r]; c = 0
        for _ in range(5000): random.shuffle(v); c += ratio(v, len(a)) >= obs
        m = median(x["A"] / median(y["A"] for y in sorted(b, key=lambda y: abs(math.log(y["k"] / x["k"])))[:9]) for x in a)
        print(f"{e} {s}: n {len(a)}, amplification {median(x['A'] for x in a):.0f} vs {median(x['A'] for x in b):.0f}, ratio {obs:.1f} (permutation p {c / 5000:.4f}), condition-matched {m:.1f}, H_MAE {median(x['H'] for x in a):.2f} vs {median(x['H'] for x in b):.2f} meV")
