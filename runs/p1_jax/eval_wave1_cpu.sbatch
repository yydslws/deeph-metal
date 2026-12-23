#!/usr/bin/env bash
#SBATCH --job-name=dhm_p1_eval_w1
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --chdir=/share/lws/projects/deeph-metal
#SBATCH --exclude=qdd10nb24a01g1
#SBATCH --output=/share/lws/projects/deeph-metal/runs/p1_jax/eval_wave1_cpu.out
#SBATCH --error=/share/lws/projects/deeph-metal/runs/p1_jax/eval_wave1_cpu.err

set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=/share/lws/projects/deeph-metal/src:${PYTHONPATH:-}
/share/lws/environments/deeph/bin/python - <<'PY'
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from deeph_metal.physics.evaluator import EvaluationConfig, EvaluationMetadata, evaluate_pair, write_results_csv

data_dir = Path("/small_file/home/deeph/data/MP-60k/dft")
manifest_p = Path("/share/lws/projects/deeph-metal/manifests/mp12k_metals/manifest.csv")
with manifest_p.open(encoding="utf-8", newline="") as fh:
    rows_m = {r["structure_id"]: r for r in csv.DictReader(fh)}

def _choose_kmesh(n_ao: int):
    if n_ao <= 60:
        return (6, 6, 6)
    elif n_ao <= 140:
        return (4, 4, 4)
    return (3, 3, 3)

def _run_one(item):
    ref_dir, pdir, sid, pid, split, mat, ne, km, action = item
    cfg = EvaluationConfig(kmesh=km, n_electrons_override=ne, compute_subspace=True, compute_dos=True)
    meta = EvaluationMetadata(structure_id=sid, parent_id=pid, split=split, material=mat, domain="P1_mp12k", action=action, seed=0)
    return evaluate_pair(ref_dir, pdir, pred_h_file="hamiltonians_pred.h5", config=cfg, meta=meta).row

targets = [
    ("T08/T08_direct_base", "T08_direct_base"),
    ("T18/T18_E_4x1", "T18_E_4x1"),
    ("T18/T18_E_2x2", "T18_E_2x2"),
    ("T18/T18_E_1x4", "T18_E_1x4"),
    ("T24/T24_G_pure_H", "T24_G_pure_H"),
]
for rel, action in targets:
    out_dir = Path("/share/lws/projects/deeph-metal/runs/p1_jax") / rel
    pred_root = out_dir / "exported_preds"
    tasks = []
    if pred_root.exists():
        for pdir in sorted(pred_root.iterdir()):
            sid = pdir.name.replace("__", "/")
            m = rows_m.get(sid)
            if not m or m.get("split") == "locked_test":
                continue
            ref_dir = data_dir / m.get("source_relpath", sid)
            ne = float(m["n_electrons"]) if m.get("n_electrons") else None
            n_ao = int(float(m.get("orbits_quantity") or 80))
            tasks.append((str(ref_dir), str(pdir), sid, m.get("parent_id", sid), m.get("split", "router_dev"), m.get("material", ""), ne, _choose_kmesh(n_ao), action))
    with ProcessPoolExecutor(max_workers=16) as ex:
        eval_rows = list(ex.map(_run_one, tasks))
    write_results_csv(eval_rows, out_dir / "spectral_eval.csv")
    ew = [float(r["E_W_meV"]) for r in eval_rows if r.get("E_W_meV") not in (None, "", "nan", "NaN") and str(r.get("E_W_meV")) != "nan"]
    mean_ew = sum(ew) / len(ew) if ew else float("nan")
    print(f"{action}: evaluated {len(eval_rows)} structs, mean E_W = {mean_ew:.2f} meV")
PY
