# Film source

Run from the repository root on macOS after setup. For the same edit,
keep the existing timestamped Chrome recordings under `out/recording/`.

```sh
.venv/bin/python -m video.build --proof
.venv/bin/python -m video.build
```

The proof renders one preview per scene. The full build writes the score,
chapter metadata and PNGs extracted from the encoded film to
`out/v3-frames/`. It replaces the MP4 in `media/` and refreshes
`media/stills/`. The edit list in [build.py](build.py) drives the MP4
chapters, progress indicator, musical cues and still timestamps.

Only if the recordings are missing, run `make video` with Chrome installed.
The Python Playwright driver uses an isolated headless profile and a
temporary loopback server on port 8796. It closes both before compositing.
New recordings time the detectors again, so their results will vary.

The two opening stills are `slide1.png` (after the second line appears)
and `slide2.png`. The four title stills are `label.png`, `distill.png`,
`optimise.png` and `build.png`. The last card is `closing.png`. The
other scenes use their function names.

The editor uses Pillow, OpenCV, Avenir Next, Menlo and FFmpeg with
libx264. The opening slowly zooms into the local announcement screenshot.
The next shot projects the estimated path from `astra/detections.json`
onto the rally using the saved camera pose. The request chart draws
the clip ranges in `astra/run-stats.json` in logged order, evenly spaced
because the log lacks per-call timestamps. The race edit compresses the wait
and holds the finish. The benchmark cards use the figures supplied for
v3, independently of the clocks in the browser recordings.

The captions are part of the picture. [music.py](music.py) synthesizes
the score locally. The tennis footage is OpenAI's GPT-6.3 Astra demo clip, credited to OpenAI.
