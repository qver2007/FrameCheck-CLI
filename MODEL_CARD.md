# Model card: FrameCheck Continuity MLP v0.1 (experimental)

**Use:** find timestamps worth replaying in a short, controlled shot of one
contrasting foreground object on a roughly uniform stationary background. A
single fixed crop can isolate the object. This is a local review aid, not a
general video-understanding model, animation quality score, or pass certificate.

## What is learned

A 48 x 32 grayscale thumbnail is sampled 8 times per second. A fixed mask uses
the median border brightness as background and a luma difference of at least
38 to track the foreground. Less than 6 foreground pixels or over 65% coverage
is treated as unobservable. The mask is engineered, not learned. Across three
samples the features are centroid speed, motion change, area change, change in
area growth, previous speed, missing/return transitions and shape-aspect change.
A fully connected 8 -> 10 (tanh) -> 1 (sigmoid) network learns from the labelled
transitions, with 101 trainable weights and biases. The score is a ranking
signal, **not a calibrated likelihood**. Weights are inert JSON, not pickle.

## Label provenance and evaluation

No downloaded data, pretrained models, user footage, or external services.
The training script procedurally renders 14-frame rectangle/ellipse trajectories
of different sizes, polarity, aspect, starting positions and smooth motion; it
can inject a persistent position jump, instant size change or disappearance.
Only the first affected transition is a positive label. One quarter of clips
have no planted event. Mask failures are not suppressed when calculating errors.
Transition decisions start at sample index 2; the first transition is not scored.

| Split | Whole clips | First unique trajectory seed | Decisions |
| --- | ---: | ---: | ---: |
| Training | 320 | 11000 | 3840 |
| Validation | 100 | 41000 | 1200 |
| Test | 140 | 71000 | 1680 |

Each split uses consecutive distinct seeds starting at its listed first seed. No
clip's frames are split across sets. All splits come from the **same synthetic
generator**; the results are not an estimate of real-world generalization.
Training uses seeded SGD and balanced subsampling (one positive to two
negatives); validation selects the threshold by transition F1, breaking ties
toward the higher threshold. The test set is for reporting only.

At threshold 0.50 on the test split: TP=105, FP=3, FN=0, TN=1572; precision
97.22%, recall 100.00%, F1 98.59%. All 35 planted transitions of each type
were found. Three ordinary transitions were also flagged. These are sample-level
metrics. Separately, CLI tests decode four actual generated lossless FFV1 videos
(three planted events and one smooth control). No production shots have been
validated. See `synthetic_metrics.json` for unrounded counts.

## Failure modes and follow-up

- Edits, camera cuts/pans, natural occlusions, shadows, camera shake, textured
  backgrounds and multiple objects can produce false signals or hide a defect.
  Darkness and low contrast can make foreground extraction fail altogether.
- Deliberate fast movement is not distinguishable from a continuity mistake.
  Stationary poses and low speed do not prove foot contact, hand identity or
  absence of defects. It is not a slipping, lip-sync or semantic artifact detector.
- A fixed rectangle is a crop, not a tracker. Output times are nominal 8 Hz
  sample boundaries relative to the start of the selected unrotated video
  track, **not** source frame-accurate PTS. Short events can fall between samples.
- An empty candidate list never certifies that footage is good. Inspect the
  actual shot before accepting it. Before any real use, measure precision and
  recall on separately human-labelled real clips, with whole shots grouped
  across splits; compare against a simple threshold baseline.

## Reproduce

Python 3.10+ standard library for training. FFmpeg and ffprobe for file
inference and integration tests. No GPU, packages, account or API. From this
directory run `python -B train_continuity.py --out retrained` (a **new** folder;
existing output is refused), then `python -B -m unittest -v`. The output contains
new weights and metrics without replacing the bundled weights. For reproducible
bytes, compare using the same Python/platform; binary floating point and RNG
implementations can vary across platforms and versions.
