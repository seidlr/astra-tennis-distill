"""One-to-one onset scoring. Against recorded Astra labels."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment


def match(pred, ref, tolerance):
    # A forbidden edge costs more than all permitted errors combined.
    errors = np.abs(np.subtract.outer([e["t"] for e in pred], [e["t"] for e in ref]))
    cost = np.where(
        errors <= tolerance, errors, (1 + max(errors.shape)) * (1 + tolerance)
    )
    rows, cols = linear_sum_assignment(cost)
    return [
        (pred[i], ref[j], errors[i, j])
        for i, j in zip(rows, cols)
        if errors[i, j] <= tolerance
    ]


def stroke(event):
    s = event["shot"].lower()
    return next(
        (
            word
            for word in ("serve", "overhead", "volley", "forehand", "backhand")
            if word in s
        ),
        None,
    )


def direction(event):
    s = event["shot"].lower()
    if "serve" in s:
        return next((side + " box" for side in ("left", "right") if side in s), None)
    if "crosscourt" in s or "cross-court" in s:
        return "crosscourt"
    if "down the" in s or "down-the-line" in s:
        return "line"
    if any(word in s for word in ("middle", "centre", "center")):
        return "middle"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "pred", nargs="?", type=Path, default=Path("out/detections.json")
    )
    parser.add_argument(
        "--reference", type=Path, default=Path("astra/detections.json")
    )
    parser.add_argument(
        "--tolerance", type=float, default=0.15, help="absolute onset window in seconds"
    )
    args = parser.parse_args()
    pred, ref = [json.loads(p.read_text()) for p in (args.pred, args.reference)]
    print(f"Onsets within ±{args.tolerance:g} s")
    print("| Lane | Pred | Ref | Matched | Missed | Extra | Mean abs ms | Max abs ms |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for key in (
        "racket_hits",
        "bounces",
        "shoe_squeaks",
        "player_grunts",
        "crowd",
        "commentary",
        "chapters",
    ):
        p, r = pred[key], ref[key]
        pairs = match(p, r, args.tolerance)
        if key == "racket_hits":
            hits = pairs
        n = len(pairs)
        err = np.array([a[2] for a in pairs]) * 1000
        timing = f"{err.mean():.1f} | {err.max():.1f}" if n else "— | —"
        print(
            f"| {key} | {len(p)} | {len(r)} | {n} | {len(r) - n} | {len(p) - n} | {timing} |"
        )
    print()
    for name, fn in [
        ("Player", lambda e: e["player"]),
        ("Shot type", stroke),
        ("Direction", direction),
    ]:
        results = [fn(a) == fn(b) for a, b, _ in hits if fn(b) is not None]
        count = len(results)
        rate = f"{sum(results) / count:.1%}" if count else "n/a"
        print(
            f"{name} agreement {sum(results)}/{count} ({rate}), {len(hits) - count} unclassified reference"
        )


if __name__ == "__main__":
    main()
