# FrameCheck CLI

FrameCheck scans a local video export for possible **black frames, frozen images,
silence, and decoding errors**. It runs offline and writes its report to stdout.
It does not edit the video, install anything, or upload media. Use it as a
technical check before sending an export.

## Run

Requires Python 3.10+ and a trusted FFmpeg build with both `ffmpeg` and
`ffprobe` on PATH. The tool has no Python dependencies. Tested on Windows 11
with Python 3.13 and FFmpeg 9.1.

```powershell
python framecheck.py "my export.mp4"
python framecheck.py "my export.mp4" --json
python framecheck.py "my export.mp4" --freeze-min 1.5 --black-min 0.3 --silence-min 2 --silence-db -55
```

| Check | Default |
| --- | --- |
| Black | At least 98% of pixels classified as black for 0.5 s |
| Freeze | Near-identical frames for at least 2 s (FFmpeg noise threshold −60 dB) |
| Silence | Primary audio below −50 dBFS for at least 1 s |

Exit codes: **0** = selected tracks decoded, no matching signals; **1** =
possible findings (review the listed timestamps); **2** = input, probe, decode,
or CLI error. JSON timestamps are seconds; a `null` endpoint means FFmpeg
did not report the end of that interval. A missing audio track is reported,
not flagged as silence. Reports are capped at 10,000 findings.

## Scope

Supports self-contained MP4/MOV, MKV/WebM, AVI and MPEG-TS files. Use local files
on directly attached drives; URLs, UNC paths and symlinks/junctions are rejected.
FFmpeg is restricted to the file protocol and supported container families.
Use an up-to-date trusted FFmpeg build: these limits are not a decoder sandbox.
The first playable video stream and, if present, first audio stream are decoded
through the end. Secondary tracks and subtitles are not checked.

An intentional fade, static title, or pause can be flagged. No finding is not
proof of a good edit: FrameCheck does not judge composition, semantic artifacts,
sync, exact audiovisual intent, or caption quality.

## Tests

```powershell
python -B -m unittest -v
```

Tests generate their own test patterns with FFmpeg in a temporary directory.
They do not require or include project footage.

## По-русски

FrameCheck помогает быстро проверить готовый ролик перед отправкой. Он покажет,
где картинка почернела или замерла, где есть тишина, и если файл не удалось
декодировать. Это подсказки для ручного просмотра, а не вердикт о качестве
монтажа. Видео не меняется и никуда не отправляется.

License: MIT.


## Experimental AI: single-object continuity

For short shots of a contrasting object against a plain, stationary background,
a small, locally trained neural network can suggest review intervals for abrupt
size/position changes or disappearances. It does **not** certify a video or
inspect anatomy, intent, or foot sliding. The original technical checker above
is unchanged and needs no neural model.

```powershell
python -B framecheck_ai.py "my shot.mp4" --roi 20,10,60,75
python -B framecheck_ai.py "single object.mkv"
python -B train_continuity.py --out retrained
```

The optional ROI is x, y, width, height in whole percentages of the stored,
unrotated frame. Keep the object and a border of plain background inside it.
The first command would analyze the middle 60% of the frame width, starting
20% from the left. Clips are sampled at 8 Hz and limited to 120 seconds. JSON
output contains suggested intervals (in seconds relative to the selected video
start) and model scores. Exit codes: **0** no candidates, **1** review
candidates, **2** input/decoder error, **3** insufficient observable foreground.
No files or requests are sent anywhere. For the training data, held-out results
and limitations see [the model card](MODEL_CARD.md).
