"""Download the AIST++ 3D keypoints (834 MB) into data/keypoints3d/.

The data is not stored in this repo. Before downloading, read and agree to the
AIST Dance Video Database Terms of Use: https://aistdancedb.ongaaccel.jp/terms_of_use/

Usage:
    python scripts/download_data.py
"""
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/google/aistplusplus_dataset/releases/download/v1.0/keypoints3d.zip"
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ZIP_PATH = DATA_DIR / "keypoints3d.zip"
OUT_DIR = DATA_DIR / "keypoints3d"


def progress(block_num, block_size, total_size):
    done = block_num * block_size
    if total_size > 0:
        pct = min(100, done * 100 / total_size)
        sys.stdout.write(f"\r  {done / 1e6:7.1f} / {total_size / 1e6:.1f} MB ({pct:5.1f}%)")
        sys.stdout.flush()


def main():
    DATA_DIR.mkdir(exist_ok=True)
    if OUT_DIR.exists() and any(OUT_DIR.glob("*.pkl")):
        n = len(list(OUT_DIR.glob("*.pkl")))
        print(f"Already have {n} sequences in {OUT_DIR}. Nothing to do.")
        return

    if not ZIP_PATH.exists():
        print(f"Downloading {URL}")
        urllib.request.urlretrieve(URL, ZIP_PATH, progress)
        print()

    print("Extracting...")
    with zipfile.ZipFile(ZIP_PATH) as zf:
        members = [m for m in zf.namelist()
                   if m.startswith("keypoints3d/") and m.endswith(".pkl")]
        zf.extractall(DATA_DIR, members)
    n = len(list(OUT_DIR.glob("*.pkl")))
    print(f"Done: {n} sequences in {OUT_DIR}")
    print("You can delete data/keypoints3d.zip to save space.")


if __name__ == "__main__":
    main()
