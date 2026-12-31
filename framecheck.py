#!/usr/bin/env python3
"""Offline technical checks for the primary video and audio tracks."""
import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys

INPUT_OPTIONS = ["-protocol_whitelist", "file", "-format_whitelist", "mov,matroska,avi,mpegts"]
NUMBER = r"-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
FILTER_LINE = re.compile(r"^\[Parsed_(blackdetect|freezedetect|silencedetect)_\d+ @ ")
MAX_FINDINGS = 10_000


class CheckError(Exception):
    pass


def threshold(low, high):
    def parse(value):
        try:
            number = float(value)
        except ValueError:
            number = math.nan
        if not math.isfinite(number) or not low <= number <= high:
            raise argparse.ArgumentTypeError(f"threshold must be between {low} and {high}")
        return number
    return parse


def local_file(raw):
    normalized = raw.replace("\\", "/")
    tail = normalized[2:] if os.name == "nt" and re.match(r"^[A-Za-z]:/", normalized) else normalized
    if normalized.startswith("//") or ":" in tail:
        raise CheckError("Use a local file, not a URL, network path or device path.")
    path = Path(os.path.abspath(raw))
    if os.name == "nt":
        import ctypes
        # Reject UNC, mapped network drives, unsupported or unavailable drive types.
        if not re.fullmatch(r"[A-Za-z]:\\", path.anchor) or ctypes.windll.kernel32.GetDriveTypeW(
            ctypes.c_wchar_p(path.anchor)
        ) not in (2, 3, 5, 6):
            raise CheckError("Use a local file on a directly attached drive.")
    try:
        # Refuse symlinks/junctions so validation doesn't follow unexpected targets.
        for part in (*reversed(path.parents), path):
            info = part.lstat()
            reparse = getattr(info, "st_file_attributes", 0) & 0x400
            if reparse or stat.S_ISLNK(info.st_mode):
                raise CheckError("Use a local file without symbolic links or junctions.")
        if not stat.S_ISREG(info.st_mode):
            raise CheckError("Input must be a regular local video file.")
    except OSError as exc:
        raise CheckError(f"Cannot read local input: {exc.strerror or exc}") from exc
    return path


def tool_env():
    env = os.environ.copy()
    env.pop("FFREPORT", None)
    env["AV_LOG_FORCE_NOCOLOR"] = "1"
    return env


def run_probe(executable, path, env):
    command = [executable, "-hide_banner", "-v", "error", *INPUT_OPTIONS,
               "-show_entries",
               "stream=index,codec_type,codec_name,width,height,avg_frame_rate,"
               "sample_rate,channels:stream_disposition=attached_pic:format=duration",
               "-of", "json", str(path)]
    try:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                                text=True, encoding="utf-8", errors="replace", timeout=30, env=env)
    except subprocess.TimeoutExpired as exc:
        raise CheckError("ffprobe did not finish within 30 seconds.") from exc
    if result.returncode:
        raise CheckError(f"ffprobe could not open this video: {result.stderr.strip()[:500]}")
    return json.loads(result.stdout)


def intervals(lines):
    findings, open_events = [], {}
    truncated = False

    def add(kind, start, end):
        nonlocal truncated
        if len(findings) == MAX_FINDINGS:
            truncated = True
        else:
            findings.append({"kind": kind, "start_seconds": start, "end_seconds": end})

    def number(line, name):
        match = re.search(rf"\b{name}:\s*({NUMBER})", line)
        return float(match.group(1)) if match else None

    for line in lines:
        match = FILTER_LINE.match(line)
        if not match:
            continue
        kind = match.group(1).removesuffix("detect")
        start = number(line, f"{kind}_start")
        end = number(line, f"{kind}_end")
        if start is not None:
            open_events[kind] = start
        if end is not None and kind in open_events:
            add(kind, open_events.pop(kind), end)
    for kind, start in open_events.items():
        add(kind, start, None)
    findings.sort(key=lambda event: (event["start_seconds"], event["kind"]))
    return findings, truncated


def decode(executable, path, video, audio, args, env):
    filters = (f"blackdetect=d={args.black_min}:pix_th=0.10:pic_th=0.98,"
               f"freezedetect=n=-60dB:d={args.freeze_min}")
    command = [executable, "-hide_banner", "-nostdin", "-nostats", "-loglevel", "info",
               "-xerror", "-err_detect", "explode", *INPUT_OPTIONS, "-i", str(path),
               "-map", f"0:{video['index']}", "-vf", filters]
    if audio is not None:
        command += ["-map", f"0:{audio['index']}", "-af",
                    f"silencedetect=n={args.silence_db}dB:d={args.silence_min}"]
    command += ["-f", "null", "-"]
    tail = deque(maxlen=6)
    with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                          stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                          env=env) as process:
        def logged_lines():
            for line in process.stderr:
                tail.append(line.rstrip()[:300])
                yield line
        try:
            findings, truncated = intervals(logged_lines())
        except BaseException:
            process.kill()
            raise
        if process.wait():
            raise CheckError("FFmpeg could not decode the selected tracks:\n" + "\n".join(tail))
    return findings, truncated


def check(args):
    path = local_file(args.video)
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not (ffmpeg and ffprobe):
        raise CheckError("FFmpeg and ffprobe must both be installed and available on PATH.")
    env = tool_env()
    meta = run_probe(ffprobe, path, env)
    streams = meta.get("streams", [])
    video = next((stream for stream in streams if stream["codec_type"] == "video"
                  and not stream.get("disposition", {}).get("attached_pic", 0)), None)
    audio = next((stream for stream in streams if stream["codec_type"] == "audio"), None)
    if video is None:
        raise CheckError("No playable video track found.")
    findings, truncated = decode(ffmpeg, path, video, audio, args, env)
    return {
        "status": "findings" if findings else "ok",
        "file": path.name,
        "duration_seconds": meta.get("format", {}).get("duration"),
        "video": video, "audio": audio, "findings": findings,
        "findings_truncated": truncated,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", help="local MP4, MOV, MKV, WebM, AVI or MPEG-TS file")
    parser.add_argument("--json", action="store_true", help="emit a JSON report to stdout")
    parser.add_argument("--black-min", type=threshold(.01, 3600), default=.5,
                        help="minimum black interval in seconds (default: 0.5)")
    parser.add_argument("--freeze-min", type=threshold(.01, 3600), default=2.,
                        help="minimum frozen interval in seconds (default: 2)")
    parser.add_argument("--silence-min", type=threshold(.01, 3600), default=1.,
                        help="minimum silent interval in seconds (default: 1)")
    parser.add_argument("--silence-db", type=threshold(-120, 0), default=-50.,
                        help="silence threshold in dBFS (default: -50)")
    args = parser.parse_args()
    try:
        report = check(args)
    except KeyboardInterrupt:
        print("FrameCheck interrupted.", file=sys.stderr)
        return 130
    except (CheckError, OSError, ValueError, KeyError) as exc:
        if args.json:
            print(json.dumps({"status": "error", "error": str(exc)}))
        else:
            print(f"FrameCheck: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        video, audio = report["video"], report["audio"]
        print(f"{report['file']}: {video.get('width', '?')}x{video.get('height', '?')}, "
              f"{video.get('codec_name', '?')}, {report['duration_seconds'] or '?'} s")
        print(f"Primary audio: {audio.get('codec_name', '?')}" if audio else "No audio track.")
        print("Primary track(s) decoded through the end.")
        for event in report["findings"]:
            end = event["end_seconds"]
            end_label = f"{end:.3f}s" if end is not None else "end not reported"
            print(f"Possible {event['kind']}: {event['start_seconds']:.3f}s to {end_label}")
        if not report["findings"]:
            print("No matching technical signals.")
        if report["findings_truncated"]:
            print(f"Report capped at {MAX_FINDINGS} findings.")
    return 1 if report["findings"] else 0


if __name__ == "__main__":
    sys.exit(main())

