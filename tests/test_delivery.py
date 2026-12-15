import json
from pathlib import Path
import unittest
import tempfile
import subprocess

import numpy as np
from tennis_detect import schema, court
from tennis_detect.config import Config
from server.runner import CLIP, REFERENCE, ROOT, score, run


class Delivery(unittest.TestCase):
    def test_reference(self):
        schema.validate(REFERENCE)
        self.assertEqual(CLIP.name, REFERENCE["video"]["file"])

    def test_scoring(self):
        def lane(*seconds):
            return [dict(t=t) for t in seconds]
        self.assertEqual(score(lane(0, .12, .9), lane(.11, .21)),
                         dict(matches=2, total=2, extra=1, ms=100))
        self.assertIsNone(score([], lane(.3))["ms"])
        self.assertEqual(score(lane(0), lane(.15))["matches"], 1)

    def test_camera(self):
        path = ROOT / "astra/camera/camera.json"
        calibration = json.loads(path.read_text())
        video = REFERENCE["video"]
        with self.assertRaises(ValueError):
            court.fixed_corners({**calibration, "camera_static": False}, video)
        with self.assertRaises(ValueError):
            court.fixed_corners(calibration, {**video, "width": 1})
        with tempfile.TemporaryDirectory(dir=ROOT / "out") as folder:
            dest = Path(folder) / "camera.json"
            subprocess.run(["scripts/detect.sh", CLIP, dest, "--fast", "--camera", path,
                            "--debug-dir", folder, "--no-yolo", "--no-whisper"], check=True)
            data = json.loads(dest.read_text())
            schema.validate(data)
            self.assertIn("Fixed homography", data["players_note"])
            self.assertEqual(json.loads((Path(folder)/"vision.json").read_text())["court_fits"], 0)
            H = np.load(Path(folder) / "geometry.npz")["H"]
            np.testing.assert_array_equal(H[0], H[-1])
            np.testing.assert_allclose(court.project(H[0], court.template(Config())[0]),
                                       court.fixed_corners(calibration, video), atol=.001)

    def test_precision(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "out") as name:
            folder = Path(name)
            for suffix in ("", "-plain"):
                for key in ("baseline", "precise"):
                    result = run(key+suffix, lambda _: None, folder)
                    schema.validate(result["data"])
                self.assertEqual((folder/f"baseline{suffix}.json").read_bytes(),
                                 (folder/f"precise{suffix}.json").read_bytes())
