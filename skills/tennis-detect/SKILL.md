---
name: tennis-detect
description: Detect racket hits, bounces, sounds, players and the ball track from a tennis broadcast video. Use for local rally analysis, static court calibration and replay review.
---

# Detect and review a rally

Work from the repository root. Use a trusted short local file with an end
camera showing the painted court, a static or slowly moving viewpoint,
and synchronised sound. Cuts, zooms, occlusion and music can spoil the
result. Silent footage loses acoustic cues. The player IDs are near (red)
and far (white) regardless of clothing. This was tuned on one rally.

## Prepare

Use uv, Python 3.11, FFmpeg and ffprobe. Use Chrome for the replay.
Setup downloads dependencies and verifies the tiny.en weights. Detection
itself runs offline.

```sh
make setup
```

## Run

Substitute the input path and choose a fresh output under out/. The
wrapper takes video, output and then flags. These are independent examples.

```sh
scripts/detect.sh app/clip.mp4 out/precise.json --device auto --timings out/timing.json
scripts/detect.sh app/clip.mp4 out/sprint.json --fast
scripts/detect.sh app/clip.mp4 out/plain.json --fast --no-yolo --no-whisper
scripts/detect.sh app/clip.mp4 out/hybrid.json --camera astra/camera/camera.json --fast
scripts/detect.sh app/clip.mp4 out/base.json --baseline
```

Prefer precise for comparisons. The supplied warm M4 Pro medians for this
28.06 s clip are 2.71 s precise, 1.94 s with `--fast`, 1.57 s with
`--fast --no-yolo --no-whisper` and 13.83 s for the baseline with models.
The speed profile samples court and people less often and reduces ball
resolution. Model-free mode uses motion and speech regions instead of YOLO
and English Whisper transcription. The optimized detector accepts
`--device` with auto, coreml, cpu, opencv or ane. The mps and mlx names
alias CoreML. Check detector_backend in the timing file for fallback.

Only reuse a camera file for the same static framing and resolution.
Supply camera_static true, video width and height, and court_corners_px
with near_left, near_right, far_right and far_left doubles corners in
image pixels. It bypasses automatic line fits. For a new venue inspect the
painted lines and players_note first. If the fit drifts or falls back,
consider a new Astra still-frame calibration for a static shot. Request
fresh audiovisual labels for unfamiliar footage or unexplained misses.
Get explicit approval before sending footage to any model.

## Check and open

```sh
.venv/bin/python pipelines/local-fast/tennis_detect/schema.py out/precise.json
make app
```

Visit the printed loopback URL. Choose **Open result** and select the JSON
and matching video together (put them together for the picker). For the
bundled clip, select only the JSON. Check the ball at contacts and replay
isolated sounds from the timeline. Run controls return to the demo clip.
Stop the server with Control-C.

The JSON includes video and court metadata. Times are seconds. Racket hits
have t, visual_t, player and shot. Bounces add x, y, position and audible.
Shoe squeaks, player grunts, crowd and commentary use t and end. Speech
includes text. Chapters have labels. Players sample red and white foot
coordinates in metres. Ball path segments use `from`, `to`, `kind` and
timestamped x, y, z points. Heights are modelled. Validation checks format
and continuity in time. Inspect accuracy separately.
