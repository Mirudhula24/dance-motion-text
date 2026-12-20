"""Turn a dance clip into measured movement qualities, and those into words.

The descriptions are generated from the motion itself, not from the genre
label, so aligning them with clips is a statement about how the dancer moves
rather than which style they were told to perform.

Qualities measured per clip:
  speed       how fast the joints move
  smoothness  how abruptly the motion changes direction (jerk)
  level       how low the hips sit, i.e. how grounded the dancer is
  travel      how far the dancer moves across the floor
  emphasis    whether the arms or the legs do more of the work
  bounce      how much the body rises and falls
"""
from typing import Dict, List

import numpy as np

FPS = 20
ARM_JOINTS = [7, 8, 9, 10]      # elbows and wrists
LEG_JOINTS = [13, 14, 15, 16]   # knees and ankles
HIPS = [11, 12]

# Each quality is cut into bands at quantiles of the training set, and each
# band has several wordings so the model does not latch onto one phrase.
VOCABULARY: Dict[str, List[List[str]]] = {
    "speed": [
        ["slow", "unhurried", "gentle"],
        ["steady", "moderate", "even-paced"],
        ["quick", "fast", "rapid"],
        ["explosive", "frantic", "furious"],
    ],
    "smoothness": [
        ["smooth", "flowing", "sustained"],
        ["loose", "relaxed", "easy"],
        ["sharp", "staccato", "percussive"],
    ],
    "level": [
        ["low to the ground", "crouched", "deep in the knees"],
        ["slightly bent", "mid-level", "settled"],
        ["upright", "tall", "standing high"],
    ],
    "travel": [
        ["rooted to one spot", "staying in place", "anchored"],
        ["shifting weight", "swaying side to side", "drifting a little"],
        ["travelling across the floor", "covering ground", "moving through space"],
    ],
    "emphasis": [
        ["led by the legs", "footwork-driven", "worked through the feet"],
        ["using the whole body", "balanced between arms and legs", "full-bodied"],
        ["led by the arms", "driven by the upper body", "worked through the hands"],
    ],
    "bounce": [
        ["level and even", "without rise and fall", "flat in height"],
        ["gently bouncing", "with a soft bob", "rising and falling a little"],
        ["bouncing hard", "popping up and down", "with a strong bounce"],
    ],
}
QUALITIES = list(VOCABULARY)


def measure(X: np.ndarray, root: np.ndarray) -> np.ndarray:
    """Measure the six qualities for clips of shape (n, frames, 17, 3).

    `root` is the (n, frames, 2) floor position of the hips, which `X` has had
    removed; it is what makes travel across the floor measurable.

    Returns an (n, 6) array of raw numbers, in the order of `QUALITIES`.
    Units are torso lengths (positions were scaled by torso length).
    """
    vel = np.diff(X, axis=1) * FPS                       # (n, t-1, 17, 3)
    acc = np.diff(vel, axis=1) * FPS
    speed = np.linalg.norm(vel, axis=-1).mean((1, 2))
    # Jerk relative to speed: high when the motion keeps changing direction.
    jerk = np.linalg.norm(acc, axis=-1).mean((1, 2)) / (speed + 1e-6)
    hips = X[:, :, HIPS].mean(2)                         # (n, t, 3)
    level = hips[..., 1].mean(1)
    travel = np.linalg.norm(root - root[:, :1], axis=-1).max(1)
    arm = np.linalg.norm(vel[:, :, ARM_JOINTS], axis=-1).mean((1, 2))
    leg = np.linalg.norm(vel[:, :, LEG_JOINTS], axis=-1).mean((1, 2))
    emphasis = arm / (arm + leg + 1e-6)
    bounce = hips[..., 1].std(1)
    return np.stack([speed, jerk, level, travel, emphasis, bounce], axis=1)


def fit_bands(values: np.ndarray) -> Dict[str, np.ndarray]:
    """Choose band edges from the training clips, so bands are equally full."""
    edges = {}
    for i, quality in enumerate(QUALITIES):
        n_bands = len(VOCABULARY[quality])
        qs = np.linspace(0, 100, n_bands + 1)[1:-1]
        edges[quality] = np.percentile(values[:, i], qs)
    return edges


def to_bands(values: np.ndarray, edges: Dict[str, np.ndarray]) -> np.ndarray:
    """Turn measured numbers into a band index per quality: (n, 6) of ints."""
    return np.stack([np.searchsorted(edges[q], values[:, i])
                     for i, q in enumerate(QUALITIES)], axis=1)


def describe(bands: np.ndarray, rng: np.random.Generator = None,
             n_qualities: int = 3) -> List[str]:
    """Write one short description per clip from its bands.

    With an rng, picks a random subset of qualities and a random wording, which
    gives the text encoder varied phrasings of the same clip during training.
    Without one, uses every quality and the first wording, which is what the
    evaluation and the demo need.
    """
    out = []
    for row in bands:
        if rng is None:
            picked = range(len(QUALITIES))
        else:
            picked = rng.choice(len(QUALITIES), size=n_qualities, replace=False)
            picked = sorted(picked)
        words = []
        for i in picked:
            options = VOCABULARY[QUALITIES[i]][row[i]]
            words.append(options[0] if rng is None else options[rng.integers(len(options))])
        out.append(", ".join(words) + " movement")
    return out
