"""Offline synthetic coverage. No source footage or pretrained weights downloaded."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from continuity_model import H, W, observation, verified_model
from framecheck import CheckError
from framecheck_ai import MAX_FRAMES, analyze, check, roi_arg
from train_continuity import COUNTS, SEEDS, dataset, metrics, render, scored, sequence, train

ROOT = Path(__file__).resolve().parent
MODEL = verified_model(json.loads((ROOT / "continuity_weights.json").read_text(encoding="utf-8")))


class ModelTests(unittest.TestCase):
    def test_mask_is_polarity_independent(self):
        light = observation(render(12, 14, 3.2))
        self.assertEqual(light, observation(render(12, 14, 3.2, dark=True)))
        self.assertEqual(light[:2], (12, 14))
        self.assertIsNone(observation(bytes(W*H)))

    def test_constant_and_missing_frames(self):
        f = render(16, 16, 4)
        self.assertEqual(analyze(f * 9, MODEL)["status"], "no_candidates")
        self.assertEqual(analyze(bytes(W*H*9), MODEL)["status"], "insufficient_foreground")
        for raw in (f*2, f*3+b"!", f*(MAX_FRAMES+1)):
            with self.assertRaises(CheckError):
                analyze(raw, MODEL)

    def test_corrupt_model_and_roi(self):
        model = copy.deepcopy(MODEL)
        model["hidden"][0][1] = float("nan")
        with self.assertRaises(ValueError):
            verified_model(model)
        self.assertEqual(roi_arg("1,2,90,90"), (1,2,90,90))
        for s in ("-1,0,50,50", "50,2,55,3", "0,0,0,1", "1:2:3:4", "nan,0,5,5"):
            with self.assertRaises(argparse.ArgumentTypeError):
                roi_arg(s)

    def test_splits_and_shipped_heldout_report(self):
        seeds = [set(range(SEEDS[k], SEEDS[k]+COUNTS[k])) for k in SEEDS]
        self.assertEqual(len(set.union(*seeds)), sum(map(len, seeds)))
        report = json.loads((ROOT / "synthetic_metrics.json").read_text(encoding="utf-8"))
        actual = metrics(scored(dataset("test"), MODEL), MODEL["threshold"])
        self.assertEqual(actual, report["test"])
        self.assertGreater(actual["precision"], .85)
        self.assertGreater(actual["recall"], .85)

    def test_retraining_is_deterministic(self):
        rows = dataset("train")[:192]
        first, second = train(rows), train(rows)
        self.assertEqual(first, second)
        self.assertNotEqual(first["hidden"], MODEL["hidden"])

    def test_refuse_nonlocal_before_decoder(self):
        with self.assertRaises(CheckError):
            check("https://example.invalid/video.mp4", None)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg stack unavailable")
class VideoTests(unittest.TestCase):
    def clip(self, folder, kind):
        frames, event = sequence(99008, kind)
        dest = Path(folder) / (kind+".mkv")
        cmd = [shutil.which("ffmpeg"), "-nostdin", "-loglevel", "error", "-f", "rawvideo",
               "-pixel_format", "gray", "-video_size", f"{W}x{H}", "-framerate", "8",
               "-i", "pipe:0", "-an", "-c:v", "ffv1", "-threads", "1", str(dest)]
        subprocess.run(cmd, input=b"".join(frames), capture_output=True, check=True, timeout=30)
        return dest, event

    def test_real_decode_review_for_planted_events(self):
        with tempfile.TemporaryDirectory() as d:
            for kind in ("shift", "resize", "disappear"):
                with self.subTest(kind=kind):
                    video, event = self.clip(d, kind)
                    digest = hashlib.sha256(video.read_bytes()).digest()
                    run = subprocess.run([sys.executable, "-B", str(ROOT / "framecheck_ai.py"), str(video),
                                          "--roi", "0,0,100,100"], capture_output=True, text=True, timeout=35)
                    self.assertEqual(run.returncode, 1, (run.stdout, run.stderr))
                    actual = json.loads(run.stdout)
                    self.assertEqual(actual["samples"], 14)
                    self.assertIn(event/8, [w["to_seconds"] for w in actual["candidates"]])
                    self.assertEqual(digest, hashlib.sha256(video.read_bytes()).digest())

    def test_real_decode_smooth(self):
        with tempfile.TemporaryDirectory() as d:
            video, _ = self.clip(d, "none")
            self.assertEqual(check(str(video), None)["status"], "no_candidates")


if __name__ == "__main__":
    unittest.main()
