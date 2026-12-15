"""Loading and preprocessing AIST++ 3D keypoints.

Each AIST++ sequence is a pickle with `keypoints3d` and `keypoints3d_optim`
arrays of shape (frames, 17, 3): 17 COCO joints, in centimetres, y axis up,
recorded at 60 fps.
"""
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

FPS = 60

JOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

# Bones of the COCO skeleton as (joint_a, joint_b) index pairs.
BONES = [
    (0, 1), (0, 2), (1, 3), (2, 4),              # head
    (5, 6), (5, 11), (6, 12), (11, 12),          # torso
    (5, 7), (7, 9),                              # left arm
    (6, 8), (8, 10),                             # right arm
    (11, 13), (13, 15),                          # left leg
    (12, 14), (14, 16),                          # right leg
]

LEFT_JOINTS = {1, 3, 5, 7, 9, 11, 13, 15}
RIGHT_JOINTS = {2, 4, 6, 8, 10, 12, 14, 16}

GENRES = {
    "gBR": "Break",
    "gPO": "Pop",
    "gLO": "Lock",
    "gMH": "Middle Hip-hop",
    "gLH": "LA-style Hip-hop",
    "gHO": "House",
    "gWA": "Waack",
    "gKR": "Krump",
    "gJS": "Street Jazz",
    "gJB": "Ballet Jazz",
}

SITUATIONS = {"sBM": "basic", "sFM": "advanced"}

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "keypoints3d"


def parse_name(name: str) -> Dict[str, str]:
    """Split an AIST++ sequence name into its parts.

    Example: "gBR_sBM_cAll_d04_mBR0_ch01" ->
    {"genre": "Break", "genre_code": "gBR", "situation": "basic",
     "dancer": "d04", "music": "mBR0", "choreography": "ch01"}
    """
    stem = Path(name).stem
    genre, situation, _camera, dancer, music, choreo = stem.split("_")
    return {
        "name": stem,
        "genre_code": genre,
        "genre": GENRES.get(genre, genre),
        "situation": SITUATIONS.get(situation, situation),
        "dancer": dancer,
        "music": music,
        "choreography": choreo,
    }


def list_sequences(data_dir: Optional[Path] = None) -> List[Path]:
    """All sequence files in the data folder, sorted by name."""
    data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    files = sorted(data_dir.glob("*.pkl"))
    if not files:
        raise FileNotFoundError(
            f"No .pkl files in {data_dir}. Run scripts/download_data.py first.")
    return files


def load_sequence(path: Path, smoothed: bool = True) -> np.ndarray:
    """Load one sequence as a float32 array of shape (frames, 17, 3).

    smoothed=True uses `keypoints3d_optim`, which AIST++ cleaned up with
    temporal smoothing; it is the better choice for learning.
    """
    with open(path, "rb") as f:
        data = pickle.load(f)
    key = "keypoints3d_optim" if smoothed else "keypoints3d"
    return np.asarray(data[key], dtype=np.float32)


def normalize(seq: np.ndarray, keep_trajectory: bool = False) -> np.ndarray:
    """Make a sequence independent of where the dancer stands and how tall they are.

    - Moves the hip midpoint to the origin (every frame, or only the first
      frame if keep_trajectory=True, so travelling across the floor is kept).
    - Puts the feet on the floor (y = 0 at the lowest ankle of the sequence).
    - Divides by the dancer's average torso length so every dancer has the
      same scale.
    """
    seq = seq.copy()
    hips = (seq[:, 11] + seq[:, 12]) / 2  # (frames, 3)
    if keep_trajectory:
        seq[:, :, [0, 2]] -= hips[0, [0, 2]]
    else:
        seq[:, :, [0, 2]] -= hips[:, None, [0, 2]]
    seq[:, :, 1] -= seq[:, [15, 16], 1].min()

    shoulders = (seq[:, 5] + seq[:, 6]) / 2
    hips = (seq[:, 11] + seq[:, 12]) / 2
    torso = np.linalg.norm(shoulders - hips, axis=-1).mean()
    return seq / max(torso, 1e-6)


def downsample(seq: np.ndarray, target_fps: int = 30) -> np.ndarray:
    """Keep every n-th frame to go from 60 fps to target_fps."""
    step = max(1, round(FPS / target_fps))
    return seq[::step]


def make_clips(seq: np.ndarray, clip_len: int, stride: int) -> np.ndarray:
    """Cut a sequence into overlapping clips of shape (n_clips, clip_len, 17, 3)."""
    starts = range(0, len(seq) - clip_len + 1, stride)
    clips = [seq[s:s + clip_len] for s in starts]
    if not clips:
        return np.empty((0, clip_len) + seq.shape[1:], dtype=seq.dtype)
    return np.stack(clips)
