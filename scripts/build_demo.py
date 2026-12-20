"""Build a static demo page: typed descriptions and the clips they match.

Renders the top matches for a handful of descriptions as small stick-figure
GIFs and writes docs/demo.html around them. The page is plain HTML, so it can
be opened locally or served by GitHub Pages.

Needs a model trained by scripts/train_align.py.

Usage:
    python scripts/build_demo.py
    python scripts/build_demo.py --per-query 3 --text-backend sbert
"""
import argparse
import html
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from animate import animate, pick_file  # noqa: E402
from dance.align import MotionTextModel  # noqa: E402
from dance.clips import build_clips, dancer_split, to_model_input  # noqa: E402
from dance.data import parse_name  # noqa: E402
from dance.describe import (VOCABULARY, describe, fit_bands,  # noqa: E402
                            measure, to_bands)
from dance.text import tokenize  # noqa: E402

DOCS = ROOT / "docs"
QUERIES = [
    "explosive, sharp, bouncing hard movement",
    "slow, smooth, upright movement",
    "low to the ground, footwork-driven movement",
    "led by the arms, staying in place movement",
    "quick, loose, gently bouncing movement",
    "level and even, gentle movement",
]

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>dance-motion-text - search dance by description</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{ font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
         max-width: 54rem; margin: 0 auto; padding: 2rem 1rem; line-height: 1.5; }}
  h1 {{ margin-bottom: 0.2rem; }}
  .lede {{ color: #666; margin-top: 0; }}
  .query {{ margin: 2.5rem 0 0; }}
  .typed {{ font-size: 1.15rem; font-weight: 600; }}
  .typed::before {{ content: '\\201c'; }}
  .typed::after {{ content: '\\201d'; }}
  .row {{ display: flex; flex-wrap: wrap; gap: 1rem; margin-top: 0.75rem; }}
  figure {{ margin: 0; width: 9.5rem; }}
  figure img {{ width: 100%; border-radius: 6px; background: #fff; }}
  figcaption {{ font-size: 0.78rem; color: #666; margin-top: 0.3rem; }}
  footer {{ margin-top: 3rem; font-size: 0.85rem; color: #666;
            border-top: 1px solid #ddd; padding-top: 1rem; }}
</style>
</head>
<body>
<h1>Search dance by description</h1>
<p class="lede">Each description below was typed as plain text. The clips beside it are what the
model picked out of {n_clips:,} two-second clips, danced by {n_dancers} people it never saw during
training. It was never told the genre of anything.</p>
{sections}
<footer>
<p>From <a href="https://github.com/Mirudhula24/dance-motion-text">dance-motion-text</a>: an
ST-GCN motion encoder and a text encoder trained contrastively so a clip and a description of how
it moves land in the same place.</p>
<p>Movement from the <a href="https://aistdancedb.ongaaccel.jp">AIST Dance Video Database</a>
(Tsuchida et al., ISMIR 2019) via the AIST++ annotations (Li et al., ICCV 2021), drawn as stick
figures from the 3D keypoints.</p>
</footer>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-query", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=2.5)
    parser.add_argument("--text-backend", choices=["bag", "sbert"], default="bag")
    args = parser.parse_args()

    weights = ROOT / "outputs" / f"align_{args.text_backend}.pt"
    if not weights.exists():
        raise SystemExit(f"No trained model at {weights}. Run scripts/train_align.py first.")
    vocabulary = sorted({w for q in VOCABULARY.values() for band in q
                         for phrase in band for w in tokenize(phrase)} | {"movement"})
    model = MotionTextModel(text_backend=args.text_backend, vocabulary=vocabulary)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()

    data = build_clips()
    train, test, test_dancers = dancer_split(data["dancer"], data["genre"])
    values = measure(data["X"], data["root"])
    bands = to_bands(values, fit_bands(values[train]))[test]
    X, root, sequences = data["X"][test], data["root"][test], data["sequence"][test]

    with torch.no_grad():
        batches = [to_model_input(X[i:i + 256], root[i:i + 256])
                   for i in range(0, len(X), 256)]
        clip_emb = torch.cat([model.embed_motion(torch.from_numpy(b)) for b in batches])
        text_emb = model.embed_text(QUERIES)

    DOCS.mkdir(exist_ok=True)
    sections = []
    for query, scores in zip(QUERIES, text_emb @ clip_emb.t()):
        figures, seen = [], set()
        for i in scores.argsort(descending=True).numpy():
            if sequences[i] in seen:
                continue                       # one clip per dance, for variety
            seen.add(sequences[i])
            info = parse_name(sequences[i])
            name = f"demo_{len(sections)}_{len(figures)}.gif"
            animate(pick_file(sequences[i], None), args.seconds, 14, DOCS / name,
                    compact=True, title=info["genre"])
            figures.append(
                f'<figure><img src="{name}" alt="{html.escape(info["genre"])} clip">'
                f'<figcaption>{html.escape(info["genre"])}, dancer {info["dancer"][1:]}<br>'
                f'{html.escape(describe(bands[i:i + 1])[0])}</figcaption></figure>')
            if len(figures) == args.per_query:
                break
        sections.append(f'<div class="query"><p class="typed">{html.escape(query)}</p>'
                        f'<div class="row">{"".join(figures)}</div></div>')
        print(f"rendered {args.per_query} clips for: {query}")

    page = PAGE.format(n_clips=len(X), n_dancers=len(test_dancers),
                       sections="\n".join(sections))
    (DOCS / "demo.html").write_text(page, encoding="utf-8")
    total = sum(f.stat().st_size for f in DOCS.glob("demo_*.gif")) / 1e6
    print(f"\nWrote {DOCS / 'demo.html'} ({total:.1f} MB of GIFs)")
    print("Open it locally, or push and turn on GitHub Pages for the docs/ folder.")


if __name__ == "__main__":
    main()
