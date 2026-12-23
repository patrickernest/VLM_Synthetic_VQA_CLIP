"""Procedurally generated scenes with exact metadata -> images, captions and grounded QA.

Because every image is rendered from known metadata, every question has a correct answer by
construction: no human labels and no label noise. The same idea scales to any domain where
structured scene data exists (games, simulators, CAD, warehouse layouts).
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from PIL import Image, ImageDraw

COLORS = {"red": (220, 50, 47), "green": (60, 170, 70), "blue": (40, 110, 220),
          "yellow": (235, 200, 40), "purple": (140, 70, 180)}
SHAPES = ["circle", "square", "triangle"]
SIZE = 224


@dataclass
class Obj:
    shape: str
    color: str
    x: float  # center, 0..1 (left -> right)
    y: float  # center, 0..1 (top -> bottom)
    r: float  # radius, 0..1

    @property
    def name(self):
        return f"{self.color} {self.shape}"


def random_scene(rng: random.Random, n_min=2, n_max=6) -> list[Obj]:
    objs: list[Obj] = []
    for _ in range(rng.randint(n_min, n_max) * 20):  # rejection-sample non-overlapping objects
        if len(objs) >= n_max:
            break
        o = Obj(rng.choice(SHAPES), rng.choice(list(COLORS)), rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9),
                rng.uniform(0.05, 0.1))
        if all((o.x - p.x) ** 2 + (o.y - p.y) ** 2 > (o.r + p.r + 0.02) ** 2 for p in objs):
            objs.append(o)
    return objs


def render(objs: list[Obj], size: int = SIZE) -> Image.Image:
    img = Image.new("RGB", (size, size), (245, 245, 240))
    d = ImageDraw.Draw(img)
    for o in objs:
        cx, cy, r = o.x * size, o.y * size, o.r * size
        if o.shape == "circle":
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=COLORS[o.color])
        elif o.shape == "square":
            d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=COLORS[o.color])
        else:
            d.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=COLORS[o.color])
    return img


def caption(objs: list[Obj]) -> str:
    left = sorted(objs, key=lambda o: o.x)
    return "From left to right: " + ", ".join(f"a {o.name}" for o in left) + "."


def _num(n):
    return str(n)


def questions(objs: list[Obj], rng: random.Random) -> list[tuple[str, str, str]]:
    """Return (question_type, question, answer) triples. Ten question types."""
    qa = []
    qa.append(("count_all", "How many objects are in the image?", _num(len(objs))))
    c = rng.choice(list(COLORS))
    qa.append(("count_color", f"How many {c} objects are there?", _num(sum(o.color == c for o in objs))))
    s = rng.choice(SHAPES)
    qa.append(("count_shape", f"How many {s}s are there?", _num(sum(o.shape == s for o in objs))))
    qa.append(("exists", f"Is there a {c} {s}?", "yes" if any(o.name == f"{c} {s}" for o in objs) else "no"))
    leftmost, rightmost = min(objs, key=lambda o: o.x), max(objs, key=lambda o: o.x)
    qa.append(("leftmost", "What is the leftmost object?", leftmost.name))
    qa.append(("topmost_color", "What color is the object closest to the top?", min(objs, key=lambda o: o.y).color))
    qa.append(("largest_shape", "What shape is the largest object?", max(objs, key=lambda o: o.r).shape))
    if len(objs) >= 2:
        a, b = rng.sample(objs, 2)
        qa.append(("left_of", f"Is the {a.name} to the left of the {b.name}?", "yes" if a.x < b.x else "no"))
        qa.append(("above", f"Is the {a.name} above the {b.name}?", "yes" if a.y < b.y else "no"))
    ref = rng.choice(objs)
    qa.append(("count_right_of", f"How many objects are to the right of the {ref.name}?",
               _num(sum(o.x > ref.x for o in objs))))
    names = [o.name for o in objs]  # drop questions that refer to an ambiguous (duplicated) object
    return [q for q in qa if not any(names.count(n) > 1 and f"the {n}" in q[1] for n in set(names))]


def make_dataset(n: int, seed: int = 0):
    """Yields dicts with image, caption and QA list."""
    rng = random.Random(seed)
    for i in range(n):
        objs = random_scene(rng)
        yield {"id": i, "image": render(objs), "caption": caption(objs), "qa": questions(objs, rng), "objects": objs}
