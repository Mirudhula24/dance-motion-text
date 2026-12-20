"""Animate an AIST++ sequence as a stick figure and save it as a GIF.

Usage:
    python scripts/animate.py                       # random sequence
    python scripts/animate.py --genre Krump         # random Krump sequence
    python scripts/animate.py --name gBR_sBM_cAll_d04_mBR0_ch01 --seconds 6
"""
import argparse
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dance.data import (BONES, FPS, LEFT_JOINTS, RIGHT_JOINTS,  # noqa: E402
                        downsample, list_sequences, load_sequence, normalize,
                        parse_name)

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
LEFT_COLOR, RIGHT_COLOR, CENTER_COLOR = "#1f77b4", "#d62728", "#444444"


def bone_color(a, b):
    if a in LEFT_JOINTS and b in LEFT_JOINTS:
        return LEFT_COLOR
    if a in RIGHT_JOINTS and b in RIGHT_JOINTS:
        return RIGHT_COLOR
    return CENTER_COLOR


def pick_file(name, genre):
    files = list_sequences()
    if name:
        matches = [f for f in files if f.stem == Path(name).stem]
        if not matches:
            raise SystemExit(f"No sequence called {name}")
        return matches[0]
    if genre:
        files = [f for f in files
                 if parse_name(f.name)["genre"].lower() == genre.lower()]
        if not files:
            raise SystemExit(f"No sequences for genre {genre}")
    return random.choice(files)


def animate(path, seconds, fps, out_path, start=0.0, compact=False, title=None):
    """Save a stick-figure GIF of one sequence.

    compact=True draws the front view only, small and low-resolution, which is
    what the demo page needs so the repository stays light.
    """
    info = parse_name(path.name)
    seq = normalize(load_sequence(path), keep_trajectory=True)
    seq = downsample(seq, fps)[int(start * fps):][: int(seconds * fps)]

    # Front view: x (left-right) vs y (up). Side view: z (front-back) vs y.
    views = [("Front", 0)] if compact else [("Front", 0), ("Side", 2)]
    size = (2.6, 3.0) if compact else (8, 4.5)
    fig, axes = plt.subplots(1, len(views), figsize=size, squeeze=False)
    axes = axes[0]
    pad = 0.3
    lines = []
    for ax, (view_name, h) in zip(axes, views):
        ax.set_xlim(seq[..., h].min() - pad, seq[..., h].max() + pad)
        ax.set_ylim(-0.1, seq[..., 1].max() + pad)
        ax.set_aspect("equal")
        if not compact:
            ax.set_title(view_name)
        ax.axhline(0, color="#bbbbbb", lw=1)
        ax.set_xticks([])
        ax.set_yticks([])
        if compact:
            for spine in ax.spines.values():
                spine.set_visible(False)
        view_lines = [ax.plot([], [], lw=3, color=bone_color(a, b),
                              solid_capstyle="round")[0] for a, b in BONES]
        lines.append((h, view_lines))
    fig.suptitle(title if title is not None
                 else f"{info['genre']} ({info['situation']}) - {info['name']}",
                 fontsize=8 if compact else 10)
    fig.tight_layout()

    def update(t):
        artists = []
        for h, view_lines in lines:
            for line, (a, b) in zip(view_lines, BONES):
                line.set_data([seq[t, a, h], seq[t, b, h]],
                              [seq[t, a, 1], seq[t, b, 1]])
                artists.append(line)
        return artists

    anim = FuncAnimation(fig, update, frames=len(seq), interval=1000 / fps,
                         blit=True)
    anim.save(out_path, writer=PillowWriter(fps=fps), dpi=55 if compact else 80)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--name", help="sequence name, e.g. gBR_sBM_cAll_d04_mBR0_ch01")
    parser.add_argument("--genre", help="pick a random sequence of this genre, e.g. Krump")
    parser.add_argument("--seconds", type=float, default=5.0, help="length of the GIF")
    parser.add_argument("--fps", type=int, default=20, help="frames per second in the GIF")
    args = parser.parse_args()

    path = pick_file(args.name, args.genre)
    OUT_DIR.mkdir(exist_ok=True)
    out_path = OUT_DIR / f"{path.stem}.gif"
    print(f"Animating {path.stem} ({args.seconds}s at {args.fps} fps, source is {FPS} fps)...")
    animate(path, args.seconds, args.fps, out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
