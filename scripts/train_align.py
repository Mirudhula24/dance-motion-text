"""Align dance clips with written descriptions, then search clips by text.

Descriptions are generated from measured movement qualities (speed, smoothness,
level, travel, arm/leg emphasis, bounce) and never mention the genre, so the
model has to learn how a clip moves rather than which style it was labelled.

Training and test clips come from different dancers, as in train_genre.py.

Usage:
    python scripts/train_align.py                      # bag-of-words text encoder
    python scripts/train_align.py --text-backend sbert # pretrained sentence encoder
    python scripts/train_align.py --epochs 4           # quick check
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dance.align import MotionTextModel, contrastive_loss  # noqa: E402
from dance.clips import build_clips, dancer_split, to_model_input  # noqa: E402
from dance.describe import (QUALITIES, VOCABULARY, describe,  # noqa: E402
                            fit_bands, measure, to_bands)
from dance.text import tokenize  # noqa: E402

OUT_DIR = ROOT / "outputs"

# Written by hand, in wordings the model never sees during training, to check
# it understands the qualities rather than memorising phrases.
PROMPTS = [
    ("explosive, sharp, bouncing hard movement", {"speed": 3, "bounce": 2}),
    ("slow, smooth, upright movement", {"speed": 0, "smoothness": 0, "level": 2}),
    ("low to the ground, footwork-driven movement", {"level": 0, "emphasis": 0}),
    ("led by the arms, staying in place movement", {"emphasis": 2, "travel": 0}),
    ("travelling across the floor, quick movement", {"travel": 2, "speed": 2}),
    ("level and even, gentle movement", {"bounce": 0, "speed": 0}),
]


def embed_clips(model, X, root, batch_size=256):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            batch = to_model_input(X[i:i + batch_size], root[i:i + batch_size])
            out.append(model.embed_motion(torch.from_numpy(batch)))
    return torch.cat(out)


def retrieval_scores(model, clip_emb, bands_test):
    """For each prompt, how many of the top 10 clips really have those qualities."""
    with torch.no_grad():
        text_emb = model.embed_text([p for p, _ in PROMPTS])
    sim = text_emb @ clip_emb.t()
    rows, hits, chance = [], [], []
    for (prompt, wanted), scores in zip(PROMPTS, sim):
        top = scores.topk(10).indices.numpy()
        match = np.ones(len(top), dtype=bool)
        baseline = 1.0
        for quality, band in wanted.items():
            col = QUALITIES.index(quality)
            match &= bands_test[top, col] == band
            baseline *= (bands_test[:, col] == band).mean()
        rows.append((prompt, float(match.mean()), float(baseline)))
        hits.append(match.mean())
        chance.append(baseline)
    return rows, float(np.mean(hits)), float(np.mean(chance))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--text-backend", choices=["bag", "sbert"], default="bag")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    print("Building clips (cached after the first run)...")
    data = build_clips()
    X, root = data["X"], data["root"]
    train, test, test_dancers = dancer_split(data["dancer"], data["genre"])

    values = measure(X, root)
    edges = fit_bands(values[train])          # bands from training clips only
    bands = to_bands(values, edges)
    print(f"{len(X)} clips: {train.sum()} train, {test.sum()} test "
          f"(test dancers: {', '.join(test_dancers)})")
    print("Qualities:", ", ".join(QUALITIES))
    print("Example description:", describe(bands[:1])[0], "\n")

    vocabulary = sorted({w for q in VOCABULARY.values() for band in q
                         for phrase in band for w in tokenize(phrase)}
                        | {"movement"})
    model = MotionTextModel(text_backend=args.text_backend, vocabulary=vocabulary)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{args.text_backend} text encoder, {n_train / 1e3:.0f}k trainable parameters")

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-3)
    steps = args.epochs * int(np.ceil(train.sum() / args.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)

    X_tr, root_tr, bands_tr = X[train], root[train], bands[train]
    bands_te = bands[test]
    history = []
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        model.train()
        order = rng.permutation(len(X_tr))
        loss_sum, total = 0.0, 0
        for i in range(0, len(order), args.batch_size):
            idx = order[i:i + args.batch_size]
            xb = torch.from_numpy(to_model_input(X_tr[idx], root_tr[idx]))
            texts = describe(bands_tr[idx], rng)      # fresh wording each time
            loss = contrastive_loss(*model(xb, texts), model.log_scale)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(idx)
            total += len(idx)
        clip_emb = embed_clips(model, X[test], root[test])
        _, hit, chance = retrieval_scores(model, clip_emb, bands_te)
        history.append({"epoch": epoch, "loss": loss_sum / total, "precision_at_10": hit})
        print(f"epoch {epoch:2d}  loss {loss_sum / total:.3f}  "
              f"precision@10 {hit:.1%} (chance {chance:.1%})  ({time.time() - start:.0f}s)")

    clip_emb = embed_clips(model, X[test], root[test])
    rows, hit, chance = retrieval_scores(model, clip_emb, bands_te)
    print("\nSearching unseen dancers' clips with descriptions the model never saw:")
    print(f"{'prompt':<52} {'top 10 correct':>14} {'chance':>8}")
    for prompt, score, base in rows:
        print(f"{prompt:<52} {score:>13.0%} {base:>8.1%}")
    print(f"{'average':<52} {hit:>13.0%} {chance:>8.1%}")

    OUT_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), OUT_DIR / f"align_{args.text_backend}.pt")
    np.savez(OUT_DIR / f"align_{args.text_backend}_edges.npz", **edges)
    with open(OUT_DIR / f"align_{args.text_backend}_results.json", "w") as f:
        json.dump({"precision_at_10": hit, "chance": chance,
                   "prompts": [{"prompt": p, "precision": s, "chance": b} for p, s, b in rows],
                   "args": vars(args), "history": history}, f, indent=2)
    print(f"\nSaved align_{args.text_backend}.pt and its results to {OUT_DIR}")


if __name__ == "__main__":
    main()
