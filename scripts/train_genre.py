"""Train the ST-GCN motion encoder to recognise the 10 dance genres.

Train and test use different dancers (one dancer per genre is held out), so the
test score measures recognising a dance style on people the model has never seen.

Usage:
    python scripts/train_genre.py                 # 15 epochs, ~15-30 min on CPU
    python scripts/train_genre.py --epochs 5      # quick check
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dance.clips import (GENRE_NAMES, build_clips, dancer_split,  # noqa: E402
                         to_model_input)
from dance.model import GenreClassifier  # noqa: E402

OUT_DIR = ROOT / "outputs"
# Joint index pairs swapped when mirroring the dancer left <-> right.
MIRROR = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def augment(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random turn around the vertical axis, random left-right mirror, small rescale."""
    X = X.copy()
    n = len(X)
    angles = rng.uniform(-np.pi, np.pi, size=n)
    c, s = np.cos(angles), np.sin(angles)
    x, z = X[..., 0].copy(), X[..., 2].copy()
    X[..., 0] = c[:, None, None] * x + s[:, None, None] * z
    X[..., 2] = -s[:, None, None] * x + c[:, None, None] * z
    flip = rng.random(n) < 0.5
    X[flip] = X[flip][:, :, MIRROR]
    X[flip, ..., 0] *= -1
    X *= rng.uniform(0.9, 1.1, size=(n, 1, 1, 1)).astype(np.float32)
    return X


def baseline(X_train, y_train, X_test, y_test):
    """Logistic regression on simple statistics (mean and spread of each joint)."""
    def feats(X):
        vel = np.diff(X, axis=1)
        stats = [X.mean(1), X.std(1), np.abs(vel).mean(1)]
        return np.concatenate(stats, axis=-1).reshape(len(X), -1)
    scaler = StandardScaler().fit(feats(X_train))
    clf = LogisticRegression(max_iter=2000).fit(scaler.transform(feats(X_train)), y_train)
    return (clf.predict(scaler.transform(feats(X_test))) == y_test).mean()


def evaluate(model, X, batch_size=256):
    model.eval()
    logits = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            logits.append(model(torch.from_numpy(to_model_input(X[i:i + batch_size]))))
    return torch.cat(logits).softmax(-1).numpy()


def sequence_accuracy(probs, y, sequences):
    """Average clip probabilities over each full sequence, then take the top genre."""
    correct = []
    for seq in np.unique(sequences):
        m = sequences == seq
        correct.append(probs[m].mean(0).argmax() == y[m][0])
    return float(np.mean(correct))


def plot_confusion(y_true, y_pred, path):
    k = len(GENRE_NAMES)
    cm = np.zeros((k, k))
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    cm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(k), GENRE_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(k), GENRE_NAMES)
    for i in range(k):
        for j in range(k):
            if cm[i, j] >= 0.05:
                ax.text(j, i, f"{cm[i, j]:.0%}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Genre confusion on unseen dancers (clips)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    print("Building clips (cached after the first run)...")
    data = build_clips()
    X, y = data["X"], data["genre"]
    train, test, test_dancers = dancer_split(data["dancer"], y)
    print(f"{len(X)} clips: {train.sum()} train, {test.sum()} test "
          f"(test dancers: {', '.join(test_dancers)})")

    acc_base = baseline(X[train], y[train], X[test], y[test])
    print(f"Baseline (logistic regression on joint statistics): {acc_base:.1%} clip accuracy")
    print("Chance: 10.0%\n")

    model = GenreClassifier(n_classes=len(GENRE_NAMES))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"ST-GCN with {n_params / 1e3:.0f}k parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    steps = args.epochs * int(np.ceil(train.sum() / args.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    X_tr, y_tr = X[train], y[train]
    history = []
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        model.train()
        order = rng.permutation(len(X_tr))
        total, correct, loss_sum = 0, 0, 0.0
        for i in range(0, len(order), args.batch_size):
            idx = order[i:i + args.batch_size]
            xb = torch.from_numpy(to_model_input(augment(X_tr[idx], rng)))
            yb = torch.from_numpy(y_tr[idx])
            logits = model(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(idx)
            correct += (logits.argmax(1) == yb).sum().item()
            total += len(idx)
        probs = evaluate(model, X[test])
        test_acc = (probs.argmax(1) == y[test]).mean()
        history.append({"epoch": epoch, "loss": loss_sum / total,
                        "train_acc": correct / total, "test_acc": float(test_acc)})
        print(f"epoch {epoch:2d}  loss {loss_sum / total:.3f}  train {correct / total:.1%}  "
              f"test {test_acc:.1%}  ({time.time() - start:.0f}s)")

    probs = evaluate(model, X[test])
    clip_acc = float((probs.argmax(1) == y[test]).mean())
    seq_acc = sequence_accuracy(probs, y[test], data["sequence"][test])
    print(f"\nTest on unseen dancers: {clip_acc:.1%} per clip, {seq_acc:.1%} per full sequence")
    print(f"Baseline: {acc_base:.1%} per clip. Chance: 10.0%")

    OUT_DIR.mkdir(exist_ok=True)
    plot_confusion(y[test], probs.argmax(1), OUT_DIR / "genre_confusion.png")
    torch.save(model.state_dict(), OUT_DIR / "genre_stgcn.pt")
    with open(OUT_DIR / "genre_results.json", "w") as f:
        json.dump({"clip_accuracy": clip_acc, "sequence_accuracy": seq_acc,
                   "baseline_clip_accuracy": float(acc_base), "test_dancers": test_dancers,
                   "args": vars(args), "history": history}, f, indent=2)
    print(f"Saved {OUT_DIR / 'genre_confusion.png'}, genre_stgcn.pt and genre_results.json")


if __name__ == "__main__":
    main()
