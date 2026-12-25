"""build_bundle.py OUT.tar.zst PACKDIR [PACKDIR ...] [--with-test]: self-contained archive for a Colab A100 (code, DeepH-E3, packs). Unpack on the instance disk, then
bash code/scripts/colab_a100/run.sh code/projects/<project>/jobs/<list>.txt.

Self-generated public data only. The default holds train and val; --with-test adds test for inference on the long cells.
"""
import os, subprocess, sys, tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    args = [x for x in sys.argv[1:] if x != "--with-test"]; splits = ("train", "val", "test") if "--with-test" in sys.argv else ("train", "val")
    out, packs = Path(args[0]), [Path(p) for p in args[1:]]; files = [(ROOT / d, f"code/{d}") for d in ("src", "scripts", *(p.relative_to(ROOT).as_posix() for p in sorted(ROOT.glob("projects/*/jobs"))))] + [(Path(os.environ["DEEPHE3_PATH"]), "DeepH-E3")]
    files += [(p / f"{s}.pt", f"packs/{p.name}/{s}.pt") for p in packs for s in splits]
    skip = lambda t: None if any(x in t.name for x in ("__pycache__", ".git/", ".DS_Store")) else t; proc = subprocess.Popen(["zstd", "-T0", "-3", "-f", "-o", str(out)], stdin=subprocess.PIPE)
    with tarfile.open(fileobj=proc.stdin, mode="w|") as tar:
        for src, name in files:
            if not src.exists(): continue
            tar.add(src, name, filter=skip)
    proc.stdin.close(); assert proc.wait() == 0; print(out, round(out.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__": main()
