"""Train the motion and text encoders to agree, CLIP-style."""
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from dance.model import MotionEncoder
from dance.text import TextEncoder


class MotionTextModel(nn.Module):
    """A motion encoder and a text encoder sharing one embedding space."""

    def __init__(self, embed_dim: int = 128, text_backend: str = "bag",
                 vocabulary: List[str] = None, in_channels: int = 8):
        super().__init__()
        self.motion = MotionEncoder(embed_dim=embed_dim, in_channels=in_channels)
        self.text = TextEncoder(embed_dim=embed_dim, backend=text_backend,
                                vocabulary=vocabulary)
        # Learned softmax temperature, as in CLIP.
        self.log_scale = nn.Parameter(torch.tensor(2.3))

    def embed_motion(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.motion(x), dim=-1)

    def embed_text(self, texts: List[str]) -> torch.Tensor:
        return F.normalize(self.text(texts), dim=-1)

    def forward(self, x: torch.Tensor, texts: List[str]):
        return self.embed_motion(x), self.embed_text(texts)


def contrastive_loss(motion: torch.Tensor, text: torch.Tensor,
                     log_scale: torch.Tensor) -> torch.Tensor:
    """InfoNCE in both directions: clip -> text and text -> clip.

    Clips in a batch can share a description, so identical texts are treated
    as correct matches instead of as negatives.
    """
    scale = log_scale.exp().clamp(max=100.0)
    logits = scale * motion @ text.t()
    with torch.no_grad():
        same = (text @ text.t() > 0.999).float()
        targets = same / same.sum(1, keepdim=True)
    loss_m = -(targets * logits.log_softmax(1)).sum(1).mean()
    loss_t = -(targets * logits.t().log_softmax(1)).sum(1).mean()
    return (loss_m + loss_t) / 2
