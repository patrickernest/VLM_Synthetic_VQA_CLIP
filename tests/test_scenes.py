import random

import numpy as np

from vqa.scenes import COLORS, make_dataset, questions, random_scene, render


def test_answers_match_metadata():
    rng = random.Random(0)
    for _ in range(200):
        objs = random_scene(rng)
        for qtype, q, a in questions(objs, rng):
            if qtype == "count_all":
                assert int(a) == len(objs)
            if qtype == "leftmost":
                assert a == min(objs, key=lambda o: o.x).name


def test_render_draws_object_colors():
    d = next(make_dataset(1, seed=4))
    px = np.asarray(d["image"]).reshape(-1, 3)
    for o in d["objects"]:
        assert (px == np.array(COLORS[o.color])).all(1).any()


def test_ten_question_types_appear():
    types = {t for d in make_dataset(300, seed=1) for t, _, _ in d["qa"]}
    assert len(types) == 10
