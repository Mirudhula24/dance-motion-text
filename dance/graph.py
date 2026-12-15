"""The skeleton as a graph: 17 joints are nodes, bones are edges."""
import numpy as np

from dance.data import BONES

N_JOINTS = 17


def adjacency(self_loops: bool = True) -> np.ndarray:
    """Symmetric (17, 17) adjacency matrix of the COCO skeleton."""
    A = np.zeros((N_JOINTS, N_JOINTS), dtype=np.float32)
    for a, b in BONES:
        A[a, b] = A[b, a] = 1.0
    if self_loops:
        A += np.eye(N_JOINTS, dtype=np.float32)
    return A


def normalized_adjacency() -> np.ndarray:
    """D^-1/2 (A + I) D^-1/2, the usual graph-convolution normalisation.

    Each joint then averages over itself and its neighbours, weighted so that
    joints with many neighbours (shoulders, hips) don't dominate.
    """
    A = adjacency(self_loops=True)
    d = A.sum(axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(d)
    return (A * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]
