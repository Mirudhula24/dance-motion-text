"""Print a summary of the dataset and save a chart of sequences per genre.

Usage:
    python scripts/explore.py
"""
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dance.data import FPS, list_sequences, load_sequence, parse_name  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def main():
    files = list_sequences()
    info = [parse_name(f.name) for f in files]
    seconds = np.array([len(load_sequence(f)) / FPS for f in files])

    print(f"Sequences: {len(files)}")
    print(f"Total duration: {seconds.sum() / 3600:.2f} hours")
    print(f"Length per sequence: min {seconds.min():.1f}s, "
          f"median {np.median(seconds):.1f}s, max {seconds.max():.1f}s")
    print(f"Dancers: {len({i['dancer'] for i in info})}")

    print("\nBy situation:")
    for situation, n in Counter(i["situation"] for i in info).most_common():
        print(f"  {situation:<10} {n}")

    genres = Counter(i["genre"] for i in info)
    print("\nBy genre:")
    for genre, n in sorted(genres.items()):
        mins = seconds[[i["genre"] == genre for i in info]].sum() / 60
        print(f"  {genre:<18} {n:4d} sequences, {mins:5.1f} min")

    OUT_DIR.mkdir(exist_ok=True)
    names = sorted(genres)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(names, [genres[g] for g in names], color="#4C72B0")
    ax.set_xlabel("Sequences")
    ax.set_title("AIST++ sequences per genre")
    ax.invert_yaxis()
    fig.tight_layout()
    path = OUT_DIR / "genres.png"
    fig.savefig(path, dpi=120)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
