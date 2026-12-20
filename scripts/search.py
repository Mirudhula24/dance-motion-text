"""Search the dance clips by typing a description.

Needs a model trained by scripts/train_align.py.

Usage:
    python scripts/search.py "explosive, sharp, bouncing hard movement"
    python scripts/search.py "slow and flowing, close to the floor" --gifs 2
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dance.align import MotionTextModel  # noqa: E402
from dance.clips import build_clips, dancer_split, to_model_input  # noqa: E402
from dance.data import parse_name  # noqa: E402
from dance.describe import (VOCABULARY, describe,  # noqa: E402
                            fit_bands, measure, to_bands)
from dance.text import tokenize  # noqa: E402

OUT_DIR = ROOT / "outputs"


def load_model(backend):
    path = OUT_DIR / f"align_{backend}.pt"
    if not path.exists():
        raise SystemExit(f"No trained model at {path}. Run scripts/train_align.py first.")
    vocabulary = sorted({w for q in VOCABULARY.values() for band in q
                         for phrase in band for w in tokenize(phrase)} | {"movement"})
    model = MotionTextModel(text_backend=backend, vocabulary=vocabulary)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query", help="how the movement should look")
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--gifs", type=int, default=0, help="animate this many results")
    parser.add_argument("--text-backend", choices=["bag", "sbert"], default="bag")
    args = parser.parse_args()

    model = load_model(args.text_backend)
    data = build_clips()
    train, test, _ = dancer_split(data["dancer"], data["genre"])
    X, root, sequences = data["X"][test], data["root"][test], data["sequence"][test]
    bands = to_bands(measure(data["X"], data["root"]),
                     fit_bands(measure(data["X"], data["root"])[train]))[test]

    with torch.no_grad():
        batches = [to_model_input(X[i:i + 256], root[i:i + 256])
                   for i in range(0, len(X), 256)]
        clip_emb = torch.cat([model.embed_motion(torch.from_numpy(b)) for b in batches])
        text_emb = model.embed_text([args.query])
    scores = (text_emb @ clip_emb.t())[0]
    top = scores.topk(args.top).indices.numpy()

    unknown = [w for w in tokenize(args.query)
               if args.text_backend == "bag" and w not in model.text.backend.index]
    if unknown:
        print(f"(the bag-of-words encoder does not know: {', '.join(unknown)})\n")
    print(f'Closest clips to "{args.query}":\n')
    for rank, i in enumerate(top, 1):
        info = parse_name(sequences[i])
        print(f"{rank}. {sequences[i]}  [{info['genre']}, dancer {info['dancer'][1:]}]")
        print(f"   measured as: {describe(bands[i:i + 1])[0]}")
    print(f"\nScores: {np.round(scores[top].numpy(), 3)}")
    print(f"Searched {len(X)} clips from dancers the model never trained on.")

    if args.gifs:
        from animate import animate, pick_file  # noqa: E402
        OUT_DIR.mkdir(exist_ok=True)
        for i in top[:args.gifs]:
            path = pick_file(sequences[i], None)
            out = OUT_DIR / f"search_{sequences[i]}.gif"
            animate(path, 4.0, 20, out)
            print(f"Saved {out}")


if __name__ == "__main__":
    main()
