"""Parity tests for the optimised pipeline against the baseline implementations."""

from pathlib import Path
from unittest import TestCase, skipUnless

import cv2
import numpy as np

from tennis_detect import Config, court, io, vision

CLIP = Path(__file__).resolve().parents[3] / "app/clip.mp4"


def baseline_proposals(im, prev, H, c):
    """Verbatim copy of the baseline vision.proposals (prev is the previous grey frame)."""
    frame = vision.resize(im, c.ball_width)
    ratio = im.shape[1] / frame.shape[1]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (c.hue[0], c.saturation, c.ball_luma), (c.hue[1], 255, 255))
    white = cv2.inRange(hsv, (0, 0, c.white_luma), (179, c.white_sat, 255))
    if prev is not None:
        motion = cv2.subtract(gray, prev)
        white[motion < c.motion] = 0
    else:
        white.fill(0)
    mask = cv2.bitwise_or(yellow, white)
    mask[: round(c.ball_top * len(mask))] = 0
    m, b = court.pixel_scale(H, c)
    inv = np.linalg.inv(H)
    _, labels, stats, centres = cv2.connectedComponentsWithStats(mask)
    x, y, w, h, a = stats[1:].T
    scale = np.maximum(1, centres[1:, 1] * m + b / ratio)
    size = np.sqrt(4 * a / np.pi) / scale
    valid = (
        (size >= c.ball_size[0])
        & (size <= c.ball_size[1])
        & (np.maximum(w, h) <= np.minimum(w, h) * c.stretch)
    )
    indices = np.flatnonzero(valid)
    positions = court.project(inv, centres[indices + 1] * ratio)
    result = []
    for j in indices[abs(positions[:, 0]) <= c.ball_margin]:
        sl = np.s_[y[j] : y[j] + h[j], x[j] : x[j] + w[j]]
        coloured = np.count_nonzero(yellow[sl]) / a[j]
        moving = prev is None or np.max(motion[sl]) >= c.motion
        if not moving:
            continue
        score = (
            float(moving)
            + c.yellow_bonus * min(1, coloured)
            - c.size_weight * abs(np.log(size[j] / c.ball_diameter))
        )
        if score >= c.min_blob_score:
            result.append([*(centres[j + 1] * ratio), scale[j] * ratio, score])
    return sorted(result, key=lambda p: -p[3])[: c.proposals], gray


class SplitProposalsTest(TestCase):
    def setUp(self):
        self.c = Config()
        corners, _ = court.template(self.c)
        quad = np.float32([[260, 1000], [1660, 1000], [1240, 330], [680, 330]])
        self.H = cv2.getPerspectiveTransform(corners, quad)

    def check(self, frames):
        prev_grey = prev = None
        for f in frames:
            want, prev_grey = baseline_proposals(f, prev_grey, self.H, self.c)
            got = vision.proposals(f, prev, self.H, self.c)
            self.assertEqual(len(want), len(got))
            for a, b in zip(want, got):
                np.testing.assert_array_equal(np.array(a), np.array(b))
            prev = f

    def test_synthetic_blobs(self):
        rng = np.random.default_rng(1)
        frames = []
        for k in range(6):
            im = rng.integers(0, 120, (1080, 1920, 3), dtype=np.uint8)
            for j in range(40):  # many blobs: exercises the integral-image branch
                cx, cy = rng.integers(50, 1870), rng.integers(80, 1030)
                colour = (40, 230, 220) if j % 2 else (235, 235, 235)
                cv2.circle(im, (int(cx + 9 * k), int(cy)), int(rng.integers(2, 9)), colour, -1)
            frames.append(im)
        self.check(frames)

    def test_few_blobs(self):
        im = np.zeros((1080, 1920, 3), np.uint8)
        a, b = im.copy(), im.copy()
        cv2.circle(a, (900, 600), 5, (40, 230, 220), -1)
        cv2.circle(b, (930, 590), 5, (40, 230, 220), -1)
        self.check([a, b])

    @skipUnless(CLIP.is_file(), "clip.mp4 not present")
    def test_real_frames(self):
        cap = cv2.VideoCapture(str(CLIP))
        frames = [cap.read()[1] for _ in range(12)]
        self.check(frames)


@skipUnless(CLIP.is_file(), "clip.mp4 not present")
class ProbeTest(TestCase):
    def test_probe_fast_matches_full_decode_probe(self):
        meta, times, offset = io.probe(CLIP)
        meta2, extra, offset2 = io.probe_fast(CLIP)
        self.assertEqual(meta, meta2)
        self.assertEqual(offset, offset2)
        self.assertEqual(extra["frames_expected"], len(times))
        cap = cv2.VideoCapture(str(CLIP))
        decoded = []
        while cap.read()[0]:
            t = round(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000, 6) - extra["start"]
            decoded.append(min(max(t, 0.0), meta["duration"]))
        np.testing.assert_array_equal(np.array(decoded), times)


class FastConfigTest(TestCase):
    def test_fast_profile(self):
        c = Config.fast()
        self.assertGreater(c.court_period, Config().court_period)
        self.assertLessEqual(c.ball_width, Config().ball_width)

