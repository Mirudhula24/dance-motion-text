"""Turn all AIST++ sequences into fixed-length clips, cached to one file.

Clips are 2 s long at 20 fps (40 frames), taken every 1 s, after normalising
each sequence for position and body size.
"""
from pathlib import Path

import numpy as np

from dance.data import (GENRES, downsample, list_sequences, load_sequence,
                        make_clips, normalize, parse_name)

CACHE = Path(__file__).resolve().parent.parent / "data" / "clips_20fps_2s.npz"
GENRE_CODES = sorted(GENRES)            # fixed order -> class index
GENRE_NAMES = [GENRES[c] for c in GENRE_CODES]
FPS = 20
CLIP_LEN = 2 * FPS
STRIDE = 1 * FPS


def build_clips(cache: Path = CACHE, rebuild: bool = False):
    """Return dict with X (n, 40, 17, 3), genre (n,), dancer (n,), sequence (n,)."""
    if cache.exists() and not rebuild:
        data = np.load(cache, allow_pickle=False)
        return {k: data[k] for k in data.files}

    X, genre, dancer, sequence = [], [], [], []
    for path in list_sequences():
        info = parse_name(path.name)
        seq = downsample(normalize(load_sequence(path)), FPS)
        clips = make_clips(seq, CLIP_LEN, STRIDE)
        X.append(clips)
        genre += [GENRE_CODES.index(info["genre_code"])] * len(clips)
        dancer += [info["dancer"]] * len(clips)
        sequence += [info["name"]] * len(clips)

    out = {
        "X": np.concatenate(X).astype(np.float32),
        "genre": np.array(genre, dtype=np.int64),
        "dancer": np.array(dancer),
        "sequence": np.array(sequence),
    }
    cache.parent.mkdir(exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


def dancer_split(dancers: np.ndarray, genres: np.ndarray):
    """Hold out one dancer per genre for testing (the highest-numbered one).

    In AIST++ every genre is danced by exactly three dancers, and no dancer
    appears in two genres, so test clips always come from unseen people.
    """
    test_dancers = set()
    for g in np.unique(genres):
        test_dancers.add(sorted(set(dancers[genres == g]))[-1])
    is_test = np.array([d in test_dancers for d in dancers])
    return ~is_test, is_test, sorted(test_dancers)


def to_model_input(X: np.ndarray) -> np.ndarray:
    """(n, frames, 17, 3) positions -> (n, 6, frames, 17) positions + velocities."""
    vel = np.zeros_like(X)
    vel[:, 1:] = X[:, 1:] - X[:, :-1]
    feats = np.concatenate([X, vel], axis=-1)       # (n, t, v, 6)
    return feats.transpose(0, 3, 1, 2).astype(np.float32)
