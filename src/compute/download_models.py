#!/usr/bin/env python3
"""
Cross-platform replacement for PINTO_model_zoo/284_CREStereo/download_iterNN.sh (no bash/curl/tar needed).

    python download_models.py 5            # downloads resources_iter5 and extracts .onnx files into ./models
    python download_models.py 5 --list     # only list what the archive contains (still downloads it)
    python download_models.py 2 5 10       # several iteration counts

Valid iteration counts: 2, 5, 10, 20.  Each archive holds many input sizes and both
'init' and 'combined' variants, so it can be large; delete the sizes you don't need afterwards.
"""
import argparse
import sys
import tarfile
import urllib.request
from pathlib import Path

BASE = "https://s3.ap-northeast-2.wasabisys.com/pinto-model-zoo/284_CREStereo/non_tensorrt/resources_iter{n}.tar.gz"


def download(url, dest):
    def hook(blocks, bs, total):
        done = blocks * bs
        if total > 0:
            sys.stdout.write(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB ({min(100, 100 * done / total):3.0f}%)")
        else:
            sys.stdout.write(f"\r  {done / 1e6:7.1f} MB")
        sys.stdout.flush()
    urllib.request.urlretrieve(url, dest, hook)
    print()


def extract_onnx(archive, out_dir):
    """Extract only *.onnx files, flattened into out_dir, refusing anything outside it."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    found = []
    with tarfile.open(archive, "r:*") as tf:
        for m in tf:
            if not m.isfile() or not m.name.lower().endswith(".onnx"):
                continue
            name = Path(m.name).name  # flatten, drops any ../ tricks
            target = out_dir / name
            with tf.extractfile(m) as src, open(target, "wb") as dst:
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk:
                        break
                    dst.write(chunk)
            found.append(target)
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("iters", nargs="+", type=int, choices=[2, 5, 10, 20])
    ap.add_argument("--out", default="models")
    ap.add_argument("--keep-archive", action="store_true")
    args = ap.parse_args()

    for n in args.iters:
        url = BASE.format(n=n)
        arc = Path(args.out) / f"resources_iter{n}.tar.gz"
        Path(args.out).mkdir(parents=True, exist_ok=True)
        print(f"Downloading iter{n}: {url}")
        try:
            download(url, arc)
        except Exception as e:
            sys.exit(f"Download failed: {e}\nYou can also paste the URL above into a browser, save the file, "
                     f"and extract it with 7-Zip, then copy the .onnx files into '{args.out}'.")
        files = extract_onnx(arc, args.out)
        if not args.keep_archive:
            arc.unlink()
        print(f"  extracted {len(files)} model(s) into {Path(args.out).resolve()}")
        for f in sorted(files):
            print(f"    {f.name}  ({f.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()