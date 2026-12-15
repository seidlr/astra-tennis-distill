"""scipy_lite must equal scipy.signal bit for bit."""
import subprocess
from pathlib import Path
from unittest import TestCase, skipUnless

import numpy as np
from scipy import signal

from tennis_detect import scipy_lite as L

CLIP = Path(__file__).resolve().parents[3] / "app/clip.mp4"


class ScipyLiteTest(TestCase):
    def test_random_signals(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            for dt in (np.float32, np.float64):
                x = (rng.standard_normal(rng.integers(800, 60000)) * rng.uniform(0.01, 3)).astype(dt)
                a = signal.stft(x, 24000, nperseg=720, noverlap=648)
                b = L.stft(x, 24000, 720, 648)
                for p, q in zip(a, b):
                    np.testing.assert_array_equal(p, q)
                    self.assertEqual(p.dtype, q.dtype)
                f = np.abs(b[2]).sum(0)
                for d in (1, 5, 28):
                    h = np.percentile(f, 66)
                    np.testing.assert_array_equal(
                        signal.find_peaks(f, distance=d, height=h)[0], L.find_peaks(f, d, h)
                    )
                r1, r2 = signal.resample_poly(x, 16000, 24000), L.resample_poly(x, 16000, 24000)
                np.testing.assert_array_equal(r1, r2)
                self.assertEqual(r1.dtype, r2.dtype)

    @skipUnless(CLIP.is_file(), "clip.mp4 not present")
    def test_clip_audio(self):
        raw = subprocess.check_output(
            ["ffmpeg", "-v", "error", "-i", str(CLIP), "-map", "0:a:0", "-ac", "1",
             "-ar", "24000", "-f", "f32le", "-"]
        )
        x = np.frombuffer(raw, "<f4")
        for p, q in zip(signal.stft(x, 24000, nperseg=720, noverlap=648), L.stft(x, 24000, 720, 648)):
            np.testing.assert_array_equal(p, q)
        np.testing.assert_array_equal(signal.resample_poly(x, 16000, 24000), L.resample_poly(x, 16000, 24000))

