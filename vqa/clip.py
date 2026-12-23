"""A small CLIP-style dual encoder trained with the symmetric InfoNCE loss.

Image encoder: compact CNN. Text encoder: word embeddings + a 2-layer Transformer, mean-pooled.
Both project into a shared, L2-normalized space; a learnable temperature scales the logits.
"""
from __future__ import annotations

import re

import torch
import torch.nn as nn
import torch.nn.functional as F


class WordTokenizer:
    def __init__(self, texts: list[str], max_len: int = 32):
        words = sorted({w for t in texts for w in self.split(t)})
        self.vocab = {w: i + 2 for i, w in enumerate(words)}  # 0 = pad, 1 = unknown
        self.max_len = max_len

    @staticmethod
    def split(text):
        return re.findall(r"[a-z]+|\d+", text.lower())

    def __call__(self, texts: list[str]) -> torch.Tensor:
        ids = torch.zeros(len(texts), self.max_len, dtype=torch.long)
        for i, t in enumerate(texts):
            toks = [self.vocab.get(w, 1) for w in self.split(t)][: self.max_len]
            ids[i, : len(toks)] = torch.tensor(toks)
        return ids


class ImageEncoder(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        chans = [3, 32, 64, 128, 256]
        layers = []
        for a, b in zip(chans, chans[1:]):
            layers += [nn.Conv2d(a, b, 3, 2, 1), nn.BatchNorm2d(b), nn.GELU()]
        self.net = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(256 * 16, dim))

    def forward(self, x):
        return self.net(x)


class TextEncoder(nn.Module):
    def __init__(self, vocab_size, dim=256, max_len=32):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.pos = nn.Parameter(torch.zeros(1, max_len, dim))
        layer = nn.TransformerEncoderLayer(dim, 4, 4 * dim, dropout=0.1, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, 2)

    def forward(self, ids):
        pad = ids == 0
        h = self.body(self.emb(ids) + self.pos[:, : ids.size(1)], src_key_padding_mask=pad)
        keep = (~pad).unsqueeze(-1).float()
        return (h * keep).sum(1) / keep.sum(1).clamp_min(1)


class CLIP(nn.Module):
    def __init__(self, vocab_size, dim=256, embed=128):
        super().__init__()
        self.image, self.text = ImageEncoder(dim), TextEncoder(vocab_size, dim)
        self.img_proj, self.txt_proj = nn.Linear(dim, embed), nn.Linear(dim, embed)
        self.logit_scale = nn.Parameter(torch.tensor(2.659))  # log(1/0.07), as in CLIP

    def embed_images(self, x):
        return F.normalize(self.img_proj(self.image(x)), dim=-1)

    def embed_texts(self, ids):
        return F.normalize(self.txt_proj(self.text(ids)), dim=-1)

    def forward(self, images, ids):
        logits = self.logit_scale.exp().clamp(max=100) * self.embed_images(images) @ self.embed_texts(ids).T
        target = torch.arange(len(images), device=images.device)
        return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2

    @torch.no_grad()
    def choose(self, image, candidate_ids):
        """Zero-shot multiple choice: index of the candidate text closest to the image."""
        return (self.embed_images(image[None]) @ self.embed_texts(candidate_ids).T).argmax().item()
