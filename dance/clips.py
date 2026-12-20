"""Turn all AIST++ sequences into fixed-length clips, cached to one file.

Clips are 2 s long at 20 fps (40 frames), taken every 1 s, after normalising
each sequence for position and body size.
"""
from pathlib import Path

import numpy as np

from dance.data import (GENRES, downsample, list_sequences, load_sequence,
                        make_clips, normalize, parse_name)

CACHE = Path(__file__).resolve().parent.parent / "data" / "clips_20fps_2s_v2.npz"
GENRE_CODES = sorted(GENRES)            # fixed order -> class index
GENRE_NAMES = [GENRES[c] for c in GENRE_CODES]
FPS = 20
CLIP_LEN = 2 * FPS
STRIDE = 1 * FPS


def build_clips(cache: Path = CACHE, rebuild: bool = False):
    """Return dict with X, root, genre, dancer, sequence.

    X     (n, 40, 17, 3)  clips with the hips centred on every frame, so the
                          encoder sees the body's shape and not where it stands
    root  (n, 40, 2)      where the hips were on the floor, kept separately so
                          travel across the floor can still be measured
    """
    if cache.exists() and not rebuild:
        data = np.load(cache, allow_pickle=False)
        return {k: data[k] for k in data.files}

    X, root, genre, dancer, sequence = [], [], [], [], []
    for path in list_sequences():
        info = parse_name(path.name)
        seq = downsample(normalize(load_sequence(path), keep_trajectory=True), FPS)
        clips = make_clips(seq, CLIP_LEN, STRIDE)
        hips = clips[:, :, [11, 12]].mean(2)                 # (n, t, 3)
        root.append(hips[..., [0, 2]])
        clips = clips.copy()
        clips[..., 0] -= hips[..., None, 0]
        clips[..., 2] -= hips[..., None, 2]
        X.append(clips)
        genre += [GENRE_CODES.index(info["genre_code"])] * len(clips)
        dancer += [info["dancer"]] * len(clips)
        sequence += [info["name"]] * len(clips)

    out = {
        "X": np.concatenate(X).astype(np.float32),
        "root": np.concatenate(root).astype(np.float32),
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


def to_model_input(X: np.ndarray, root: np.ndarray = None) -> np.ndarray:
    """Positions (n, frames, 17, 3) -> channels-first input for the encoder.

    Always gives 6 channels: joint positions and their frame-to-frame velocity.
    With `root`, adds 2 more: how fast the hips move across the floor, copied
    to every joint. Without it the model cannot tell a dancer travelling across
    the room from one dancing on the spot, because `X` has the hips centred.
    """
    vel = np.zeros_like(X)
    vel[:, 1:] = X[:, 1:] - X[:, :-1]
    parts = [X, vel]
    if root is not None:
        root_vel = np.zeros_like(root)
        root_vel[:, 1:] = root[:, 1:] - root[:, :-1]
        parts.append(np.repeat(root_vel[:, :, None], X.shape[2], axis=2))
    feats = np.concatenate(parts, axis=-1)          # (n, t, v, 6 or 8)
    return feats.transpose(0, 3, 1, 2).astype(np.float32)
