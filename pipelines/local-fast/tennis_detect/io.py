"""Decode presentation times independently of nominal frame rate."""

import json
import subprocess
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np


def probe(path):
    def read(*args):
        return json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file,pipe",
                    *args,
                    "-of",
                    "json",
                    str(path),
                ]
            )
        )

    info = read("-show_streams", "-show_format")
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    audio = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    start = float(info["format"].get("start_time", 0))
    fps = float(
        Fraction(
            video["r_frame_rate"]
            if video["r_frame_rate"] != "0/0"
            else video["avg_frame_rate"]
        )
    )
    pts = read(
        "-select_streams", "v:0", "-show_entries", "frame=best_effort_timestamp_time"
    )
    times = np.array(
        [
            float(f.get("best_effort_timestamp_time", start + i / fps)) - start
            for i, f in enumerate(pts["frames"])
        ]
    )
    if not len(times):
        raise ValueError("No video frame timestamps")
    duration = float(info["format"].get("duration", times[-1] + 1 / fps))
    times = np.clip(times, 0, duration)
    meta = dict(
        file=Path(path).name,
        duration=duration,
        width=video["width"],
        height=video["height"],
        fps=fps,
    )
    return (
        meta,
        times,
        None if audio is None else float(audio.get("start_time", start)) - start,
    )


def soundtrack(path, rate, offset, stereo=False):
    channels = 2 if stereo else 1
    if offset is None:
        return (
            np.empty((0, channels), np.float32) if stereo else np.empty(0, np.float32)
        )
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-ac",
            str(channels),
            "-ar",
            str(rate),
            "-f",
            "f32le",
            "-",
        ]
    )
    x = np.frombuffer(raw, "<f4").reshape(-1, channels)
    n = round(offset * rate)
    x = np.pad(x[max(0, -n) :], ((max(n, 0), 0), (0, 0)))
    return x if stereo else x[:, 0]


def frames(path):
    cap = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    )


def probe_fast(path):
    """One ffprobe call, no decoding: container/stream info plus packet timestamps.

    Frame times themselves are read from the decoder during the single vision pass;
    packet times only predict the decoded frame count (frames past the edit list /
    stream duration are discarded by the decoder).
    """
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe",
                "-show_streams", "-show_format",
                "-show_entries", "packet=stream_index,pts_time",
                "-of", "json", str(path),
            ]
        )
    )
    streams = info["streams"]
    video = next(s for s in streams if s["codec_type"] == "video")
    audio = next((s for s in streams if s["codec_type"] == "audio"), None)
    start = float(info["format"].get("start_time", 0))
    fps = float(
        Fraction(
            video["r_frame_rate"]
            if video["r_frame_rate"] != "0/0"
            else video["avg_frame_rate"]
        )
    )
    pts = [
        float(p["pts_time"])
        for p in info.get("packets", [])
        if p.get("stream_index") == video["index"] and "pts_time" in p
    ]
    vstart = float(video.get("start_time", start))
    vend = vstart + float(video.get("duration", "inf"))
    expected = sum(1 for p in pts if p < vend - 1e-6) or None
    last = max(pts) - start if pts else 0.0
    duration = float(info["format"].get("duration", last + 1 / fps))
    meta = dict(
        file=Path(path).name,
        duration=duration,
        width=video["width"],
        height=video["height"],
        fps=fps,
    )
    extra = dict(start=start, frames_expected=expected)
    return (
        meta,
        extra,
        None if audio is None else float(audio.get("start_time", start)) - start,
    )



def progress(stage):
    import os
    if os.environ.get("TENNIS_PROGRESS") == "1":
        print("STAGE " + stage, flush=True)
