#!/usr/bin/env python3
"""Train and evaluate the tiny temporal MLP on generated geometric sequences."""
import argparse
import json
import math
from pathlib import Path
import random
from continuity_model import FEATURES, HIDDEN, W, H, activate, features, observation

SEEDS = {"train": 11000, "validation": 41000, "test": 71000}
COUNTS = {"train": 320, "validation": 100, "test": 140}
LENGTH = 14
KINDS = ("none", "shift", "resize", "disappear")


def render(x, y, radius, ellipse=False, dark=False, aspect=1., bg=26):
    fg = 222 if not dark else 26
    base = bg if not dark else 240 - bg // 3
    frame = bytearray([base]) * (W * H)
    if radius is None:
        return bytes(frame)
    rx, ry = radius * aspect, radius
    for j in range(max(0, math.floor(y - ry)), min(H, math.ceil(y + ry) + 1)):
        for i in range(max(0, math.floor(x - rx)), min(W, math.ceil(x + rx) + 1)):
            u, v = (i - x) / rx, (j - y) / ry
            if (u*u + v*v <= 1 if ellipse else max(abs(u), abs(v)) <= 1):
                frame[j*W+i] = fg
    return bytes(frame)


def sequence(seed, kind):
    r = random.Random(seed)
    x0, y0 = r.uniform(12, 31), r.uniform(10, 21)
    vx, vy = r.uniform(-.58, .58), r.uniform(-.28, .28)
    amp, phase, speed = r.uniform(.4, 2.2), r.uniform(0, 6), r.uniform(.13, .52)
    sz, drift = r.uniform(2.9, 5.2), r.uniform(-.045, .045)
    aspect = r.uniform(.78, 1.28)
    j = r.randint(5, 10)
    dx = (1 if x0 < 24 else -1) * r.uniform(3.2, 10.1)
    dy = (1 if y0 < 16 else -1) * r.uniform(.4, 3.2)
    factor = r.choice((r.uniform(.46, .78), r.uniform(1.35, 1.80)))
    ellipse, dark, bg = r.choice((True, False)), r.choice((True, False)), r.randint(12, 38)
    out = []
    for t in range(LENGTH):
        x = x0 + t * vx + amp * math.sin(t * speed + phase)
        y = y0 + t * vy + amp * .5 * math.cos(t * speed + phase)
        rad = sz + drift * t
        if t >= j:
            if kind == "shift":
                x, y = x + dx, y + dy
            elif kind == "resize":
                rad *= factor
            elif kind == "disappear":
                rad = None
        out.append(render(x, y, rad, ellipse, dark, aspect, bg))
    return out, j if kind != "none" else None


def dataset(split):
    rows = []
    for i in range(COUNTS[split]):
        kind = KINDS[i % len(KINDS)]
        frames, event = sequence(SEEDS[split] + i, kind)
        obs = [observation(f) for f in frames]
        for j in range(2, len(obs)):
            rows.append((features(*obs[j-2:j+1]), int(j == event), kind))
    return rows


def train(rows):
    r = random.Random(971)
    hidden = [[r.uniform(-.6,.6) for _ in range(len(FEATURES)+1)] for _ in range(HIDDEN)]
    out = [r.uniform(-.6,.6) for _ in range(HIDDEN+1)]
    model = {"schema": 1, "features": FEATURES, "activation": "tanh-sigmoid", "hidden": hidden,
             "output": out, "threshold": .5}
    pos = [(x,y) for x,y,_ in rows if y]
    neg = [(x,y) for x,y,_ in rows if not y]
    # Balanced event/non-event batches. Validation on the *natural* sample distribution.
    for epoch in range(36):
        batch = pos + r.sample(neg, len(pos)*2)
        r.shuffle(batch)
        lr = .032 / (1 + epoch*.04)
        for x,y in batch:
            act, pred = activate(x, model)
            err = pred - y
            for k, val in enumerate(act):
                adj = lr * err * out[k] * (1 - val*val)
                row = hidden[k]
                for q,v in enumerate(x):
                    row[q] -= adj * v
                row[-1] -= adj
                out[k] -= lr * err * val
            out[-1] -= lr * err
    return model


def scored(rows, model):
    return [(activate(x, model)[1], y, k) for x,y,k in rows]


def metrics(scored_rows, threshold):
    tp = fp = tn = fn = 0
    by_kind = {k: [0, 0] for k in KINDS[1:]}
    for score, target, k in scored_rows:
        hit = score >= threshold
        if target:
            by_kind[k][0] += int(hit)
            by_kind[k][1] += 1
            if hit: tp += 1
            else: fn += 1
        elif hit: fp += 1
        else: tn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": round(tp / max(1,tp+fp), 6), "recall": round(tp / max(1,tp+fn), 6),
            "f1": round(2*tp / max(1,2*tp+fp+fn), 6),
            "positive_steps_found_total": by_kind}


def experiment():
    model = train(dataset("train"))
    val = scored(dataset("validation"), model)
    threshold = max((i/100 for i in range(10, 96, 5)), key=lambda t: (metrics(val,t)["f1"], t))
    model["threshold"] = threshold
    return model, {"split_first_seeds": SEEDS, "split_clips": COUNTS, "frames_per_clip": LENGTH,
                   "decision_unit": "one sampled transition following two observations",
                   "validation": metrics(val, threshold), "threshold": threshold,
                   "test": metrics(scored(dataset("test"), model), threshold)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new empty output directory (must not exist)")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    model, report = experiment()
    for name,obj in [("continuity_weights.json", model), ("synthetic_metrics.json", report)]:
        with (args.out / name).open("w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
