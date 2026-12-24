"""build_bundle.py OUT.tar.zst PACKDIR [PACKDIR ...]: self-contained archive for a Colab A100 (code, DeepH-E3, train/val packs, run notes).

Only self-generated public data is included. locked_test packs are refused, whatever their location.
"""
import hashlib, io, json, os, subprocess, sys, tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NOTE = """pip -q install e3nn==0.5.1 h5py zstandard
export DEEPHE3_PATH=$PWD/DeepH-E3
python code/scripts/build_kcache.py packs/A/train.pt kcache/A --length 28
python code/scripts/train_sczd/train.py --pack packs/A --cache kcache/A --arm L4occ --init base.pt --out runs/L4occ --seconds 3600
"""


def main():
    out, packs = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]; files = [(ROOT / d, f"code/{d}") for d in ("src", "scripts", "configs")] + [(Path(os.environ["DEEPHE3_PATH"]), "DeepH-E3")]; man = {}
    for p in packs:
        if (p / "locked_test.pt").exists(): raise PermissionError(f"{p} contains locked_test.pt")
        files += [(p / f"{s}.pt", f"packs/{p.name}/{s}.pt") for s in ("train", "val")]
    skip = lambda t: None if any(x in t.name for x in ("__pycache__", ".git/", ".DS_Store", "locked_test")) else t; proc = subprocess.Popen(["zstd", "-T0", "-3", "-f", "-o", str(out)], stdin=subprocess.PIPE)
    with tarfile.open(fileobj=proc.stdin, mode="w|") as tar:
        for src, name in files:
            if not src.exists(): continue
            if src.is_file(): man[name] = hashlib.sha256(src.read_bytes()).hexdigest()
            tar.add(src, name, filter=skip)
        for name, text in (("RUN.sh", NOTE), ("manifest.json", json.dumps(man, indent=1))): i = tarfile.TarInfo(name); i.size = len(text); tar.addfile(i, io.BytesIO(text.encode()))
    proc.stdin.close(); assert proc.wait() == 0; print(out, round(out.stat().st_size / 1e6, 1), "MB", man)


if __name__ == "__main__": main()
