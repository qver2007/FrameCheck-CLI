#!/usr/bin/env python3
"""Review candidate continuity jumps in an isolated object; not a verdict."""
from pathlib import Path
import argparse
import json
import shutil
import subprocess
import sys
from framecheck import CheckError, INPUT_OPTIONS, local_file, run_probe, tool_env
from continuity_model import W, H, FPS, activate, features, observation, verified_model

MAX_FRAMES = 960  # only scan short clips, never silently truncate


def roi_arg(text):
    try:
        x, y, w, h = map(int, text.split(","))
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > 100 or y + h > 100:
            raise ValueError()
    except ValueError:
        raise argparse.ArgumentTypeError("ROI is x,y,w,h in integer percentages inside the frame")
    return x, y, w, h


def analyze(raw, model):
    n = len(raw) // (W * H)
    if len(raw) % (W * H) or n < 3 or n > MAX_FRAMES:
        raise CheckError("Need a 3-sample minimum and at most 120 seconds at 8 Hz.")
    events = []
    observed = [observation(raw[i*W*H:(i+1)*W*H]) for i in range(n)]
    for i in range(2, n):
        _, score = activate(features(*observed[i-2:i+1]), model)
        if score >= model["threshold"]:
            events.append({"sample": i, "from_seconds": (i - 1) / FPS,
                           "to_seconds": i / FPS, "score": round(score, 4)})
    visible = sum(o is not None for o in observed)
    status = "insufficient_foreground" if visible < 2 else ("review" if events else "no_candidates")
    return {"status": status, "candidates": events, "sample_fps": FPS,
            "samples": n, "foreground_samples": visible, "threshold": model["threshold"]}


def check(video, roi):
    path = local_file(video)
    ff, fp = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not ff or not fp:
        raise CheckError("FFmpeg and ffprobe are required on PATH")
    env = tool_env()
    meta = run_probe(fp, path, env)
    stream = next((s for s in meta["streams"] if s.get("codec_type") == "video"
                   and not s.get("disposition", {}).get("attached_pic")), None)
    if not stream:
        raise CheckError("No playable video")
    filters = ["setpts=PTS-STARTPTS"]
    if roi:
        x, y, w, h = roi
        cols, rows = stream["width"], stream["height"]
        x, y, w, h = x * cols // 100, y * rows // 100, w * cols // 100, h * rows // 100
        if w < 4 or h < 4:
            raise CheckError("ROI too small; minimum 4x4 source pixels")
        filters.append(f"crop={w}:{h}:{x}:{y}:exact=1")
    filters += [f"fps={FPS}:start_time=0", f"scale={W}:{H}:flags=area", "format=gray"]
    cmd = [ff, "-hide_banner", "-nostdin", "-loglevel", "error", "-xerror", "-noautorotate",
           *INPUT_OPTIONS, "-i", str(path), "-map", f"0:{stream['index']}", "-an", "-sn", "-dn",
           "-vf", ",".join(filters), "-frames:v", str(MAX_FRAMES + 1), "-threads", "1",
           "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1"]
    # Output is bounded by the fixed frame size and frame limit. Avoid collecting decoder logs.
    try:
        run = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             stdin=subprocess.DEVNULL, env=env, timeout=60)
    except subprocess.TimeoutExpired as e:
        raise CheckError("Decoder timeout (60 seconds)") from e
    if run.returncode:
        raise CheckError("FFmpeg could not decode local video")
    model = verified_model(json.loads(Path(__file__).with_name("continuity_weights.json").read_text(encoding="utf-8")))
    return analyze(run.stdout, model)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", help="local file, <=120 seconds, fixed background")
    p.add_argument("--roi", type=roi_arg, help="fixed x,y,width,height in %% of unrotated source frame")
    a = p.parse_args()
    try:
        result = check(a.video, a.roi)
    except (CheckError, OSError, ValueError, KeyError) as e:
        print(json.dumps({"status": "error", "error": str(e)}))
        return 2
    print(json.dumps(result, indent=2))
    if result["status"] == "insufficient_foreground":
        return 3
    return int(result["status"] == "review")


if __name__ == "__main__":
    sys.exit(main())
