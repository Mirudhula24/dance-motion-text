"""Encoders that turn a written description into a vector.

Two backends with the same interface:

  "sbert"  a frozen pretrained sentence encoder (sentence-transformers).
           Understands words it never saw in training, so the demo accepts
           free text. Needs the model downloaded once (~90 MB).
  "bag"    a bag-of-words table trained from scratch on this project's
           vocabulary. No download and no extra dependency, but it only
           understands words that appear in the generated descriptions.

Both end in a small trainable head, so the text side can be tuned to match the
motion embeddings while the pretrained weights stay frozen.
"""
import re
from typing import List, Optional

import torch
import torch.nn as nn

SBERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z]+", text.lower())


class BagOfWordsEncoder(nn.Module):
    """Averages a learned vector per word. Unknown words are ignored."""

    def __init__(self, vocabulary: List[str], width: int = 128):
        super().__init__()
        self.index = {w: i + 1 for i, w in enumerate(sorted(vocabulary))}  # 0 = unknown
        self.embedding = nn.EmbeddingBag(len(self.index) + 1, width, mode="mean")
        self.width = width

    def forward(self, texts: List[str]) -> torch.Tensor:
        ids, offsets, total = [], [], 0
        for text in texts:
            words = [self.index.get(w, 0) for w in tokenize(text)] or [0]
            offsets.append(total)
            ids += words
            total += len(words)
        device = self.embedding.weight.device
        return self.embedding(torch.tensor(ids, device=device),
                              torch.tensor(offsets, device=device))


class SentenceTransformerEncoder(nn.Module):
    """Frozen pretrained sentence encoder, with its outputs cached per string."""

    def __init__(self, model_name: str = SBERT_MODEL):
        super().__init__()
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.width = self.model.get_sentence_embedding_dimension()
        self._cache = {}

    @torch.no_grad()
    def forward(self, texts: List[str]) -> torch.Tensor:
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            vectors = self.model.encode(missing, convert_to_numpy=True,
                                        show_progress_bar=False)
            for text, vector in zip(missing, vectors):
                self._cache[text] = torch.from_numpy(vector)
        return torch.stack([self._cache[t] for t in texts])


class TextEncoder(nn.Module):
    """A backend plus a trainable projection into the shared space."""

    def __init__(self, embed_dim: int = 128, backend: str = "bag",
                 vocabulary: Optional[List[str]] = None, hidden: int = 256):
        super().__init__()
        if backend == "bag":
            if not vocabulary:
                raise ValueError("the 'bag' backend needs a vocabulary")
            self.backend = BagOfWordsEncoder(vocabulary)
            self.frozen = False
        elif backend == "sbert":
            self.backend = SentenceTransformerEncoder()
            self.frozen = True
        else:
            raise ValueError("backend must be 'bag' or 'sbert'")
        self.head = nn.Sequential(
            nn.Linear(self.backend.width, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, embed_dim),
        )

    def forward(self, texts: List[str]) -> torch.Tensor:
        features = self.backend(texts)
        if self.frozen:
            features = features.to(next(self.head.parameters()).device).float()
        return self.head(features)
