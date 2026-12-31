import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

CLI = Path(__file__).with_name("framecheck.py")


def invoke(*args):
    return subprocess.run(
        [sys.executable, "-B", str(CLI), *map(str, args)],
        capture_output=True, text=True, encoding="utf-8", timeout=60,
    )


class CliTests(unittest.TestCase):
    def test_help(self):
        result = invoke("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--freeze-min", result.stdout)

    def test_invalid_thresholds_fail_before_touching_media(self):
        for args in (("--freeze-min", "nan"), ("--black-min", "0"), ("--silence-db", "1")):
            with self.subTest(args=args):
                result = invoke("does-not-exist.mp4", *args)
                self.assertEqual(result.returncode, 2)
                self.assertIn("threshold", result.stderr)

    def test_url_and_unc_rejected_without_using_ffmpeg(self):
        for path in ("https://example.invalid/x.mp4", "//example.invalid/share/x.mp4"):
            with self.subTest(path=path):
                result = invoke(path, "--json")
                self.assertEqual(result.returncode, 2)
                report = json.loads(result.stdout)
                self.assertIn("local", report["error"].lower())

    def test_preserves_file_and_detects_all_three_signals(self):
        if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
            self.skipTest("FFmpeg and ffprobe are required for synthetic integration")
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(Path(tmp).resolve(), "frame check & (sample).mp4")
            generate = subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                 "-i", "color=c=black:s=128x72:r=24:d=3", "-f", "lavfi",
                 "-i", "anullsrc=r=48000:cl=mono", "-t", "3", "-c:v",
                 "mpeg4", "-c:a", "aac", str(video)],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(generate.returncode, 0, generate.stderr)
            before = video.read_bytes()
            result = invoke(video, "--json")
            self.assertEqual(result.returncode, 1, (result.stderr, result.stdout))
            report = json.loads(result.stdout)
            self.assertEqual(report["status"], "findings")
            self.assertEqual(report["video"]["width"], 128)
            self.assertEqual({event["kind"] for event in report["findings"]},
                             {"black", "freeze", "silence"})
            self.assertEqual(video.read_bytes(), before)
            self.assertEqual(list(Path(tmp).resolve().iterdir()), [video])

    def test_clean_video_without_audio(self):
        if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
            self.skipTest("FFmpeg and ffprobe are required for synthetic integration")
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(Path(tmp).resolve(), "moving.avi")
            generate = subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                 "-i", "testsrc2=s=128x72:r=24:d=1", "-c:v", "mpeg4", str(video)],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(generate.returncode, 0, generate.stderr)
            result = invoke(video, "--json")
            self.assertEqual(result.returncode, 0, (result.stderr, result.stdout))
            report = json.loads(result.stdout)
            self.assertEqual(report["status"], "ok")
            self.assertIsNone(report["audio"])
            self.assertEqual(report["findings"], [])

    def test_invalid_container_is_error_not_clean_pass(self):
        if not shutil.which("ffprobe"):
            self.skipTest("ffprobe is required for synthetic integration")
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(Path(tmp).resolve(), "invalid.mp4")
            video.write_bytes(b"not a video")
            result = invoke(video, "--json")
            self.assertEqual(result.returncode, 2, (result.stdout, result.stderr))
            self.assertEqual(json.loads(result.stdout)["status"], "error")



    def test_parser_keeps_unknown_end_and_ignores_unrelated_text(self):
        from framecheck import intervals
        findings, truncated = intervals([
            "title : freeze_start: 9999\n",
            "[Parsed_freezedetect_1 @ 0xabc] freeze_start: 0.125\n",
            "[Parsed_blackdetect_0 @ 0xabc] black_start:0.25 black_end:0.75 black_duration:0.5\n",
            "[Parsed_silencedetect_2 @ 0xabc] silence_start: 1.0\n",
            "[Parsed_silencedetect_2 @ 0xabc] silence_end: 2.0 | silence_duration: 1.0\n",
        ])
        self.assertEqual(findings, [
            {"kind": "freeze", "start_seconds": .125, "end_seconds": None},
            {"kind": "black", "start_seconds": .25, "end_seconds": .75},
            {"kind": "silence", "start_seconds": 1.0, "end_seconds": 2.0},
        ])
        self.assertFalse(truncated)


if __name__ == "__main__":
    unittest.main()

