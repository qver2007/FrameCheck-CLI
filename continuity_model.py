"""Simple one-object continuity baseline. Pure-Python training and inference."""
import math
from statistics import median

W, H, FPS = 48, 32, 8
FEATURES = ["step", "motion_change", "area_ratio_change", "area_rate_change",
            "previous_speed", "went_missing", "appeared", "shape_ratio_change"]
HIDDEN = 10


def observation(frame):
    """Estimate centroid, area and aspect from a high-contrast foreground mask."""
    if len(frame) != W * H:
        raise ValueError("Unexpected thumbnail size")
    bg = median(frame[:W] + frame[-W:] + frame[::W] + frame[W - 1::W])
    ix = [i for i, g in enumerate(frame) if abs(g - bg) >= 38]
    if len(ix) < 6 or len(ix) > W * H * .65:
        return None
    xs = [i % W for i in ix]
    ys = [i // W for i in ix]
    return (sum(xs) / len(ix), sum(ys) / len(ix), len(ix),
            (max(xs) - min(xs) + 1) / (max(ys) - min(ys) + 1))


def features(a, b, c):
    def delta(p, q):
        if p is None or q is None:
            return 0., 0., 0., 0.
        return q[0] - p[0], q[1] - p[1], math.log(q[2] / p[2]), math.log(q[3] / p[3])
    ox, oy, oa, _ = delta(a, b)
    dx, dy, da, dr = delta(b, c)
    raw = (math.hypot(dx, dy) / 5, math.hypot(dx - ox, dy - oy) / 5,
           abs(da), abs(da - oa), math.hypot(ox, oy) / 5,
           float(b is not None and c is None), float(b is None and c is not None), abs(dr))
    return [min(3., n) for n in raw]


def activate(x, model):
    hidden = [math.tanh(row[-1] + sum(a * b for a, b in zip(row, x)))
              for row in model["hidden"]]
    row = model["output"]
    z = row[-1] + sum(a * b for a, b in zip(row, hidden))
    return hidden, 1 / (1 + math.exp(-max(-60., min(60., z))))


def verified_model(data):
    if (data.get("schema") != 1 or data.get("features") != FEATURES or
        data.get("activation") != "tanh-sigmoid" or
        not isinstance(data.get("hidden"), list) or len(data["hidden"]) != HIDDEN):
        raise ValueError("Unsupported model")
    for row, count in [(row, len(FEATURES) + 1) for row in data["hidden"]] + [(data.get("output"), HIDDEN + 1)]:
        if not isinstance(row, list) or len(row) != count or not all(type(v) in (float, int) and math.isfinite(v) and abs(v) <= 100 for v in row):
            raise ValueError("Invalid weight")
    t = data.get("threshold")
    if type(t) not in (float, int) or not 0 < t < 1:
        raise ValueError("Invalid threshold")
    return data
