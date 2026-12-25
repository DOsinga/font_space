"""Learn a 40-number font from two disjoint sets of eight labeled glyphs."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prepare import CHARS


class FontEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.glyph = nn.Sequential(
            nn.Conv2d(1, 32, 4, stride=4), nn.GELU(),
            nn.Conv2d(32, 64, 4, stride=4), nn.GELU(),
            nn.Flatten(), nn.Linear(1024, 128), nn.LayerNorm(128))
        self.letter = nn.Embedding(len(CHARS), 128)
        self.blocks = nn.Sequential(*(
            nn.TransformerEncoderLayer(128, 4, 256, dropout=0, batch_first=True,
                                       norm_first=True, activation="gelu") for _ in range(2)))
        self.output = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 40))
        nn.init.normal_(self.output[1].weight, std=.016)
        nn.init.zeros_(self.output[1].bias)

    def forward(self, images, ids):
        tokens = self.glyph(images.reshape(-1, 1, 64, 64) * 2 - 1)
        x = tokens.view(*ids.shape, 128) + self.letter(ids)
        return self.output(self.blocks(x).mean(1))


def training_mask(n_faces):
    n = n_faces * len(CHARS)
    test = np.random.RandomState(0).permutation(n)[:math.ceil(n / 10)]
    mask = torch.ones(n, dtype=torch.bool)
    mask[torch.from_numpy(test)] = False
    return mask.view(n_faces, len(CHARS))


def sample_chars(mask, rows, count, rng):
    scores = torch.rand(len(rows), len(CHARS), generator=rng)
    return scores.masked_fill_(~mask[rows], -1).topk(count, dim=1).indices


def contrastive_loss(styles):
    a, b = F.normalize(styles, dim=-1).unbind(1)
    similarity = (a @ b.T) / .12
    labels = torch.arange(len(a), device=styles.device)
    return (F.cross_entropy(similarity, labels) + F.cross_entropy(similarity.T, labels)) / 2


def character_loss(classifier, styles, ids, strength):
    # The classifier learns normally. Only its gradient into the encoder is reversed.
    detached = styles.detach()
    logits = classifier(detached + strength * (detached - styles))
    return -logits.log_softmax(-1).gather(-1, ids).mean()
