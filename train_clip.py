"""Train the small CLIP model on generated scenes, then test retrieval and multiple choice.

    python train_clip.py --train 20000 --epochs 10
"""
import argparse
import random

import numpy as np
import torch

from vqa.clip import CLIP, WordTokenizer
from vqa.scenes import caption, make_dataset

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def to_tensor(img):
    return torch.from_numpy(np.asarray(img.resize((96, 96)), dtype=np.float32) / 255.0).permute(2, 0, 1)


def build(n, seed):
    items = list(make_dataset(n, seed))
    return torch.stack([to_tensor(d["image"]) for d in items]), [d["caption"] for d in items], items


def distractor(objs, rng):
    """Same objects, but one color swapped: the model must look at attributes, not just counts."""
    from copy import deepcopy

    from vqa.scenes import COLORS

    alt = deepcopy(objs)
    o = rng.choice(alt)
    o.color = rng.choice([c for c in COLORS if c != o.color])
    return caption(alt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=256)
    a = ap.parse_args()
    torch.manual_seed(0)

    X, caps, _ = build(a.train, seed=0)
    tok = WordTokenizer(caps)
    ids = tok(caps)
    model = CLIP(len(tok.vocab) + 2).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(X))
        for s in range(0, len(X), a.bs):
            b = perm[s : s + a.bs]
            loss = model(X[b].to(DEV), ids[b].to(DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"epoch {ep} contrastive loss {loss.item():.3f} temperature {1 / model.logit_scale.exp().item():.3f}")

    model.eval()
    Xt, caps_t, items = build(1000, seed=1)
    with torch.no_grad():
        sims = model.embed_images(Xt.to(DEV)) @ model.embed_texts(tok(caps_t).to(DEV)).T
        r1 = (sims.argmax(1).cpu() == torch.arange(len(Xt))).float().mean().item()
        print(f"image->text recall@1 over 1000 candidates: {r1:.3f}")
    rng, correct = random.Random(2), 0
    for x, d in zip(Xt, items):
        opts = [d["caption"], distractor(d["objects"], rng)]
        rng.shuffle(opts)
        correct += opts[model.choose(x.to(DEV), tok(opts).to(DEV))] == d["caption"]
    print(f"2-way multiple choice (one color changed): {correct / len(items):.3f}")
    torch.save({"model": model.state_dict(), "vocab": tok.vocab}, "clip_shapes.pt")


if __name__ == "__main__":
    main()
