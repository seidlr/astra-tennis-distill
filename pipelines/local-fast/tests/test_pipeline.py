"""Small synthetic regression tests. No footage, models or weak labels required."""

from copy import deepcopy
from unittest import TestCase

import numpy as np

from tennis_detect import Config, audio, court, fuse, schema, vision
from scripts.eval_dev import match


class PipelineTests(TestCase):
    def setUp(self):
        self.c = Config()
        self.t = np.arange(0, 1, 0.04)
        self.meta = dict(
            file="synthetic.mp4", width=640, height=360, fps=25, duration=1.0
        )
        self.H = court.register([], self.t, self.meta, self.c)

    def test_projection(self):
        xy = np.array([[-4, 1], [1, 17], [0, 25]])
        uv = court.project(self.H[0], xy)
        self.assertLess(uv[2, 1], uv[0, 1])
        np.testing.assert_allclose(
            court.project(np.linalg.inv(self.H[0]), uv), xy, atol=1e-6
        )

    def test_gap(self):
        rows = [
            [[50 + i * 4, 100, 50, 4]] if i not in (2, 3) and not 9 <= i <= 17 else []
            for i in range(len(self.t))
        ]
        result = vision.link(rows, self.t, self.c)
        np.testing.assert_allclose(result[2], [58, 100])
        self.assertTrue(np.isnan(result[12]).all())

    def test_leading_edge(self):
        x = np.zeros(self.c.rate, dtype=np.float32)
        i = self.c.rate // 2
        x[i : i + 100] = 1
        time = audio.refine(x, i + 50, self.c)
        self.assertLess(abs(time - 0.5), self.c.envelope)

    def test_one_to_one(self):
        p = [{"t": 0.1}, {"t": 0.21}]
        r = [{"t": 0.0}, {"t": 0.11}]
        self.assertEqual(len(match(p, r, 0.12)), 2)
        self.assertEqual(len(match(p, r[:1], 0.12)), 1)
        self.assertEqual(match([], r, 0.12), [])

    def test_no_signal_and_invalid_contracts(self):
        feet, counts = vision.players([], self.H, self.t, self.c)
        stats = dict(detector="test", court_fits=0, player_detections=counts)
        ball = np.full((len(self.t), 2), np.nan)
        sound = audio.analyse(np.zeros(0), 1.0, self.c)
        lanes = fuse.combine(
            self.meta, self.t, (self.H, feet, ball, stats), sound, [], self.c
        )
        doc = schema.build(self.meta, stats, lanes, self.c)
        self.assertFalse(doc["racket_hits"])
        self.assertEqual(doc["ball_path"][0]["kind"], "rest")
        for mutate in (
            lambda d: d.pop("crowd"),
            lambda d: d["players"].pop(),
            lambda d: d["chapters"][0].update(t=0.1),
            lambda d: d["ball_path"][0].update(to=0.9),
            lambda d: d["ball_path"][0]["points"][0].update(x=float("nan")),
            lambda d: d["video"].update(fps=True),
            lambda d: d["players"][0].update(red=[0]),
            lambda d: d["racket_hits"].append(dict(t=0.1, shot="Test", player="red")),
        ):
            bad = deepcopy(doc)
            mutate(bad)
            with self.assertRaises(ValueError):
                schema.validate(bad)
