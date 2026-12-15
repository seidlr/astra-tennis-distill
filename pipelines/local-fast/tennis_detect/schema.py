"""Build and check the replay contract. Also executable as a standalone validator."""

import json
import math
from pathlib import Path

LANES = (
    "racket_hits",
    "bounces",
    "shoe_squeaks",
    "player_grunts",
    "crowd",
    "commentary",
    "chapters",
    "players",
    "ball_path",
)
KINDS = ("toss", "shot", "rebound", "deflection", "run-off", "rest")
PLAYERS = ("red", "white")


def build(meta, stats, lanes, c):
    fit = (
        "Interpolated painted-line homographies"
        if stats["court_fits"]
        else "Uncalibrated fallback trapezoid"
    )
    if stats.get("camera_fixed"):
        fit = "Fixed homography from supplied camera corners"
    note = (
        f"{stats['detector']} feet, smoothed in metres. {fit}. Red is near, white far."
    )
    if not all(stats["player_detections"]):
        note += " Missing player track held at baseline centre."
    doc = dict(
        video=meta,
        method="Local spectral flux, moving ball blobs, court geometry and "
        f"{stats['detector']} player tracks. Monocular modelled heights.",
        timing="Seconds from clip start. t is sound onset when heard, otherwise visual time. "
        "visual_t is estimated contact at a decoded frame.",
        court=dict(
            length=c.length,
            width=c.width,
            singlesWidth=c.singles,
            serviceDistance=c.service,
            note="Metres from near baseline centre. "
            "x right on screen, y towards far baseline, z up.",
        ),
        players_note=note,
        **lanes,
    )
    for key in LANES:
        if key != "ball_path":
            doc[key].sort(key=lambda e: e["t"])
    # Normalize numpy scalar values before enforcing JSON types.
    doc = json.loads(json.dumps(doc, allow_nan=False))
    validate(doc)
    return doc


def validate(d):
    def require(condition, message):
        if not condition:
            raise ValueError(message)

    def number(x):
        return type(x) in (float, int) and math.isfinite(x)

    def string(x):
        return isinstance(x, str) and bool(x.strip())

    def fields(obj, required, optional=()):
        require(
            isinstance(obj, dict)
            and set(required) <= obj.keys() <= set(required) | set(optional),
            f"Expected fields {required}, optional {optional}, got {obj!r}",
        )

    fields(d, (*LANES, "video", "court", "players_note", "method", "timing"))
    for key in ("players_note", "method", "timing"):
        require(string(d[key]), key)
    v = d["video"]
    fields(v, ("file", "duration", "fps", "width", "height"))
    require(string(v["file"]) and Path(v["file"]).name == v["file"], "video basename")
    for key in ("duration", "fps", "width", "height"):
        require(number(v[key]) and v[key] > 0, key)
    require(type(v["width"]) is type(v["height"]) is int, "integer dimensions")
    duration = v["duration"]
    court = d["court"]
    fields(court, ("length", "width", "singlesWidth", "serviceDistance", "note"))
    require(string(court["note"]), "court note")
    for key, value in zip(
        ("length", "width", "singlesWidth", "serviceDistance"),
        (23.77, 10.97, 8.23, 6.4),
    ):
        require(court[key] == value, key)
    rules = {
        "racket_hits": (("t", "visual_t", "player", "shot"), ("confidence", "note")),
        "bounces": (
            ("t", "visual_t", "x", "y", "position", "audible"),
            ("confidence", "note"),
        ),
        "crowd": (("t", "end"), ("note",)),
        "commentary": (("t", "end", "text"), ()),
        "chapters": (("t", "label"), ()),
        "players": (("t", *PLAYERS), ()),
        "shoe_squeaks": (("t", "end", "player"), ("confidence",)),
        "player_grunts": (("t", "end", "player"), ("confidence",)),
    }
    for lane in LANES:
        require(isinstance(d[lane], list), lane)
    for lane, rule in rules.items():
        prev = 0.0
        for event in d[lane]:
            fields(event, *rule)
            t = event["t"]
            require(number(t) and prev <= t <= duration, f"{lane} time/order")
            prev = t
            if "end" in event:
                require(
                    number(event["end"]) and t <= event["end"] <= duration,
                    lane + " end",
                )
                if lane in ("commentary", "crowd"):
                    require(t < event["end"], lane + " empty range")
            if "visual_t" in event:
                require(
                    number(event["visual_t"]) and 0 <= event["visual_t"] <= duration,
                    lane + " visual_t",
                )
            if "player" in event:
                require(
                    event["player"] in PLAYERS
                    or (lane != "racket_hits" and event["player"] is None),
                    lane + " player",
                )
            if "confidence" in event:
                require(event["confidence"] == "low", lane + " confidence")
            for key in ("shot", "position", "label", "text", "note"):
                if key in event:
                    require(string(event[key]), lane + " " + key)
            if lane == "bounces":
                require(
                    number(event["x"])
                    and number(event["y"])
                    and type(event["audible"]) is bool,
                    "bounce values",
                )
                require(event["audible"] or t == event["visual_t"], "silent bounce t")
            if lane == "players":
                for side in PLAYERS:
                    point = event[side]
                    require(
                        isinstance(point, list)
                        and len(point) == 2
                        and all(map(number, point)),
                        side,
                    )
    for key in ("chapters", "players"):
        require(d[key] and d[key][0]["t"] == 0, key + " must start at zero")
    require(d["players"][-1]["t"] == duration, "player coverage")
    cursor = 0.0
    for seg in d["ball_path"]:
        fields(seg, ("from", "to", "kind", "points"))
        start, end, points = seg["from"], seg["to"], seg["points"]
        require(
            number(start) and number(end) and cursor == start < end, "segment bounds"
        )
        require(
            seg["kind"] in KINDS and isinstance(points, list) and len(points) >= 2,
            "segment",
        )
        last = -1.0
        for p in points:
            fields(p, ("t", "x", "y", "z"))
            require(
                all(map(number, p.values())) and last < p["t"] and p["z"] >= 0,
                "keyframe",
            )
            last = p["t"]
        require(points[0]["t"] == start and last == end, "keyframe coverage")
        cursor = end
    require(cursor == duration, "path coverage")


if __name__ == "__main__":
    import sys

    validate(json.loads(Path(sys.argv[1]).read_text()))
    print("Valid detections")
