# Astra Tennis Distill

## Where this started

![Screenshot of the "Reconstructing a tennis rally" demo in OpenAI's GPT-6.3 Astra announcement](media/openai-release-tennis.png)

*Screenshot of the "Reconstructing a tennis rally" demo in OpenAI's [GPT-6.3 Astra announcement](https://openai.com/index/introducing-gpt-6-3-astra/#visual-and-audio-intelligence) (Visual and audio intelligence section).*

OpenAI showed Astra reconstructing this rally from video and audio; this repo shows Astra can also turn those labels into a fast local pipeline, and build everything around it.

## What Astra did here

1. **Label.** GPT-6.3 Astra watched the rally and listened to the audio to mark **18 hits and 19 bounces** in 629.5 s (about 10.5 min, $2.92 API-equivalent).
2. **Distill.** Astra spent about 12 min writing a local detector from those labels (about $4.43 API-equivalent). In precise mode with models, it matched **18/18 hits and 19/19 bounces** against Astra’s labels in **2.51 s**.
3. **Optimise.** On a MacBook, `--fast` took **1.59 s** with models and **1.48 s** with algorithms alone. With models, that’s about **396× faster** than Astra’s own labelling run (629.5 ÷ 1.59 ≈ 396).
4. **Build.** Astra built the web app, explainer video and this repository in 870.3 s (14.5 min, $6.77 API-equivalent). It also [re-cut the video](#how-this-repo-was-built) (307.9 s, $2.21 API-equivalent) and wrote this overview (55.5 s, $0.49 API-equivalent).

The six Astra runs before this cut totalled **about $17.26 API-equivalent**, including the optional [camera calibration](#hybrid-option-astra-as-a-one-shot-camera-calibrator) (62.3 s, $0.44 API-equivalent), the re-cut and the README overview. A ChatGPT subscription covered all six. The local detector now processes this clip in **under 2 s** with `--fast` and no API fees.

**Astra labelled a rally, wrote a detector from those labels, then made the detector faster.** On this clip, precise mode reproduced the baseline JSON byte for byte and cut the [in-app time](#speed) with models from **13.26 s** to **2.51 s**.

[Watch the explainer](https://youtu.be/agxTyz-bx7E) · [Inspect the recorded run](astra/run-stats.json) · [Run the detector](skills/tennis-detect/SKILL.md) · [Build notebook](BUILD_LOG.md)

![Rally analysis showing the original broadcast, two court views, sound lanes and chapters](media/hero.png)

> **About the clip.** The 28.06 s, 1920 × 1080, 24 fps clip is OpenAI's AI-generated tennis demo footage from the [GPT-6.3 Astra launch](https://openai.com/index/introducing-gpt-6-3-astra/#visual-and-audio-intelligence), credited to OpenAI. The [MIT license](LICENSE) covers the original code in this repository; the footage and third-party model files keep their own terms.

## Video

https://github.com/user-attachments/assets/4c779285-bd7d-4694-a5a3-7b8d448c8bc4

[▶ Watch on YouTube](https://youtu.be/agxTyz-bx7E) · [Full-quality mp4](media/astra-tennis-distill-explainer.mp4) (2:00). The film has burned-in captions, an original synthesised score and chapter markers.

| Start | Chapter | What to watch for |
|---|---|---|
| 0:00 | Opening | OpenAI’s announcement introduces the rally. At 0:08, Astra’s estimated ball path and contact markers appear over the footage. |
| 0:14 | Label | Astra spent 629.5 s labelling 18 hits and 19 bounces. The animated chart shows which parts of the rally it replayed. |
| 0:34 | Distill | The detector rebuilds the timeline. With models, baseline took 13.26 s and Precise took 2.51 s. Precise took 2.19 s with algorithms alone. |
| 0:58 | Optimise | On a MacBook, `--fast` took 1.59 s with models (about 396× faster than Astra’s labelling) and 1.48 s with algorithms alone. The race and optional camera calibration follow. |
| 1:28 | Build | The first build took 870.3 s across 107 requests. Astra then re-cut the video and wrote the README overview. |
| 1:48 | Closing | Six runs totalled about $17.26 API-equivalent before this cut. The local detector runs for free. The final caption compares mean hit errors against both references. |

The chart spaces requests evenly because the [recorded log](astra/run-stats.json) gives their order without individual timestamps. The benchmark cards use the [in-app timings](#speed). The race shows separate runs with their own measured times.

The total covers labelling, algorithm writing, camera calibration, the first build, the [re-cut and the README overview](astra/recut-run-stats.json). It excludes the original app run, the separate reviewer and v3.

## What Astra did

On the first pass Astra built the replay and labelled the footage from native audio and video tokens. On a fresh, data-only pass it watched the exchanges again, listening for quiet bounces even where shoes and voices overlapped. That second pass is the app's recorded reference. Its [prompt](astra/prompt.txt), [schema](astra/SCHEMA.md) and [detections](astra/detections.json) are preserved.

Astra then used those labels as a development set. It wrote signal processing, court fitting, tracking and fusion code, with optional pretrained YOLO and Whisper models. Finally it moved independent work into parallel and checked the resulting JSON. Here, *distillation* means turning labelled examples into local algorithms. There was no student-model training. The detectors take only the video, local assets and optional calibration. The app compares their completed outputs with Astra afterwards.

## Quick start

On macOS with uv, FFmpeg, ffprobe and Google Chrome available, run from the repository root.

```sh
make setup
make app
```

Open [127.0.0.1:8790](http://127.0.0.1:8790). Stop with Control-C. To change ports use `make app PORT=8791`. Setup creates a Python 3.11 virtual environment, installs pinned direct dependencies and [downloads](scripts/models.py) the missing [tiny.en weights](https://huggingface.co/Systran/faster-whisper-tiny.en). It verifies SHA-256 before installation and on subsequent runs. YOLOv10n is included. Replay and detection work offline after setup.

### Follow a point

| Control | What happens |
|---|---|
| **Astra · Recorded** | Replays the data-only session. One metadata call and 302 video views appear in order with the original notes. The log lacks per-call timestamps, so the time-lapse spaces calls evenly and interpolates usage and cost. Expand the history to read every entry. |
| **Baseline** | Runs the original serial code. **Models** enables YOLO people and Whisper commentary. **Algorithms** uses motion and spectral speech regions. Both choices apply to all local groups. |
| **Precise** | Runs the optimized implementation with the original settings. |
| **--fast** | Uses fewer court and player samples and smaller ball-search images. |
| **Race** | Times all six local runs one at a time. Replays the measured finishes on a shared clock with the recorded professor. Once the locals finish, the remaining Astra time runs at 100×. **Replay race** reuses those results. **View fastest local run** opens the winning local timeline. |
| **Overlay Astra** | Draws thin lavender reference onsets behind local marks. |
| **Open result** | Reads a validated JSON and matching video in the browser. No upload. For the bundled video, select the JSON alone. The run buttons always return to the bundled clip. |
| **Live Astra rerun** | Displays a warning and a terminal command only. The local server has no live-model route. |

A local run clears the lanes, chapters and court tracks, then streams stages and elapsed time. When it finishes, inspect a mark to hear the sound or use a chapter to jump. Hollow bounces are visual estimates. Drag the perspective court, rotate or reset it, switch the ball path, change speed, toggle sound, seek or go full screen. Space plays or pauses and M toggles audio.

### Use a different clip

Choose a short, uninterrupted end-camera shot with clear court lines and synchronised sound. Put the input and result alongside each other for the file picker.

```sh
make detect VIDEO="out/new rally.mp4" OUT="out/new rally.json" FLAGS="--fast"
.venv/bin/python pipelines/local-fast/tennis_detect/schema.py "out/new rally.json"
```

Use **Open result** to select both files. Inspect the feet and landing marks at several contacts. The red and white IDs stand for near and far players. Cuts, occlusion, music, camera movement or a different court may break these assumptions.

## Results on the demo clip

### Speed

**In-app timings** come from browser verification in headless Chrome on an M4 Pro MacBook, one run per variant. With models, baseline took **13.26 s**, precise **2.51 s** and `--fast` **1.59 s**. With algorithms alone, `--fast` took **1.48 s**.

The table shows **warm benchmark medians** from five runs per variant on the M4 Pro. Both sets of timings include Python start-up. Realtime is clip duration divided by elapsed time. Speedup compares each warm median with the corresponding baseline.

| Local variant | Warm median | Realtime | Speedup |
|---|---:|---:|---:|
| Baseline · models | 13.83 s | 2.0× | 1× |
| Baseline · algorithms | 8.35 s | 3.4× | 1× |
| Precise · models | **2.71 s** | 10.4× | 5.1× |
| Precise · algorithms | 2.50 s | 11.2× | 3.3× |
| `--fast` · models | **1.94 s** | 14.5× | 7.1× |
| `--fast` · algorithms | 1.57 s | 17.9× | 5.3× |

The supplied cold full run took 3.2 s. Peak memory grew from 524 to 776 MB. Neither local profile spends Astra tokens.

### Agreement depends on the reference

The following table uses the **published OpenAI demo labels**, as reported in the original measurements. Errors are mean / maximum absolute differences. The published reference itself isn't bundled.

| Detector | Hits | Bounces | Median ball error |
|---|---|---|---|
| Astra data-only | 18/18 · 12.9 / 43 ms | 17/17 plus 2 extra · 15.1 / 57 ms | — |
| Local baseline / precise | 2 / 5 ms | 1 / 3 ms | 0.83 px over 669/674 frames |
| Local --fast | — | — | 1.00 px |

Here is the separate comparison **against Astra's recorded labels**, rerun with [eval_dev.py](scripts/eval_dev.py). Each onset can match once within ±0.15 s. The app reports matched/reference, extras when present, and mean absolute error. All six local buttons reproduced the hit and bounce rows. The remaining rows use precise with models.

| Lane or attribute | Matches | Mean / maximum timing error |
|---|---:|---:|
| Racket hits | 18/18 | 14.5 / 44.8 ms |
| Bounces | 19/19 | 18.2 / 83.3 ms |
| Grunts | 17/17 | 14.8 / 52.0 ms |
| Shoe squeaks | 27/33, 7 extra | 45.9 / 124.0 ms |
| Hitter and stroke type | 18/18 each | — |
| Direction when classified | 15/16 | — |

The two extra Astra bounces explain why the app scores against 19. Sample-level onset refinement brings local timings closer to OpenAI's labels than the native estimates. Agreement on the development clip says little about unseen venues.

**What changed with speed?** Both precise files matched their corresponding baselines byte for byte here. In the model-assisted `--fast` comparison, hit and bounce sound times, hitter IDs, shot strings and sound lanes held steady. Four hit `visual_t` estimates changed. Player and bounce coordinates, some confidence flags, chapters and flight geometry also changed.

### Where the time went

Original M4 Pro stage measurements, except the final row measured here. The optimized stages overlap.

| Stage | Original work | Optimized path |
|---|---|---|
| Probe | 1.5 s | Under 0.1 s using packet timestamps |
| Decode | 0.68 s, two passes | 0.35 s, one pass |
| Court | 62 fits at 31 ms each | 10 threads during decode |
| YOLO | 21 ms per frame | 4.5–6 ms on the CoreML GPU, separate thread |
| Ball proposals | 2.6 s | Parallel motion masks, then vectorized filtering with court geometry |
| Audio onsets + Whisper | 1.9 s | Separate process alongside vision |
| scipy.signal startup | About 0.8 s | Avoided via tested kernels and precomputed constants |
| Fusion, schema, write | Measured in this checkout | 0.060 s in a precise CLI run |

| Backend or alternative | Original observation |
|---|---|
| CoreML GPU | Winner on the M4 Pro, with a compiled model cache |
| Neural Engine | 4.41 s |
| ONNX Runtime CPU | 6.72 s |
| OpenCV DNN | 6.73 s |
| Numba, VideoToolbox, PyAV | No winning replacement under the speed and parity requirements |

Use `--device auto` for the optimized default or request `coreml`, `ane`, `cpu` or `opencv`. The `mps` and `mlx` options are CoreML aliases. Check the timing JSON for the selected backend and stderr for fallback warnings.

## Court projection, honestly

The local pipelines need no Astra at runtime and have no hard-coded projection. By default `court.py` finds painted lines with Hough, fits the ITF court template (23.77 × 10.97 m) as a homography every 0.45 s (every 1.8 s with `--fast`) and interpolates between fits. A generic fallback quad is used only if no court is found.

The homography describes the ground plane. Full 3D calibration would require more information. Heights are modelled assumptions (1.75 m player, 1.05 m contact, 2.68 m serve). Thresholds were tuned on this one end-camera clip with Astra's labels as the dev set, so a second clip is the real generalization test.

## Hybrid option: Astra as a one-shot camera calibrator

At a new static angle, a fragile line fit may justify asking Astra for geometry once. The [camera-only run](astra/camera/run-stats.json) viewed full-resolution stills at 0.0 and 0.5 s and checked 9, 18 and 27 s at 960 px without audio. It took **62.3 s and $0.44 API-equivalent**, compared with **629.5 s and $2.92 API-equivalent** for full labelling. Run the local detector on footage from that same view.

```sh
scripts/detect.sh app/clip.mp4 out/hybrid.json --camera astra/camera/camera.json --fast
```

The optimized detector validates the static flag, dimensions and ordered doubles corners, then constructs a fixed homography. It skips local court fitting. Matching resolution alone cannot establish matching framing. Recalibrate after any camera move or crop.

![Painted court overlay with green local fit and red Astra fit](astra/camera/overlay.png)

The [camera estimate](astra/camera/camera.json) puts the focal length at 3208 px and position at (0.06, −17.39, 6.13) m with 13.52° downward pitch. The [evaluation](astra/camera/evaluation.json) found a 3.1 px mean corner difference from the local fit. Mean distance to painted lines was 0.84–0.93 px for Astra and 1.2–1.5 px locally. These are image-space checks. They cannot verify ball height.

To repeat the geometric comparison, run `make camera-check`. This writes a fresh overlay, local debug tracks and evaluation under `out/camera/`. I reproduced the archived overlay exactly and matched every regenerated field. The archive also contains `arcs_anchored` and `arcs_physics_anchored`, whose generating code was absent from the supplied scripts.

## Reproduce the checks

```sh
make test
make bench
make browser
make detect VIDEO=app/clip.mp4
.venv/bin/python scripts/eval_dev.py out/detections.json
scripts/detect.sh app/clip.mp4 out/precise.json --device auto --timings out/timing.json
scripts/detect.sh app/clip.mp4 out/plain.json --fast --no-yolo --no-whisper
scripts/detect.sh app/clip.mp4 out/base.json --baseline
make video
```

`make test` exercises both test suites, schema and camera checks, and real byte comparisons. `make bench` runs each variant once in sequence and writes results under `out/bench/`. Repeat for a distribution. The [Chrome driver](video/capture.py) uses loopback port 8796 for browser verification and for recording. [Film source](video/README.md) explains how to re-edit the recording and regenerate the [stills](media/stills/).

**Optional live labelling.** Only with permission to send the clip, a configured Codex CLI with Astra and video understanding, and acceptance of about **$3 API-equivalent** and roughly **10 minutes**, use `make astra-rerun CONFIRM=1`. This separate [guarded command](scripts/rerun.py) creates a fresh directory under `out/`. The page cannot execute it. The live path was deliberately left unrun.

## Agent skill

[AGENTS.md](AGENTS.md) points to [tennis-detect](skills/tennis-detect/SKILL.md). It covers the input assumptions, wrappers, schema validator, new-video workflow, camera requirements and when to request fresh labels.

## Third-party models and licences

The [MIT license](LICENSE) covers only the original code in this repository. These bundled or downloaded model files keep their own licences:

| File | Model | Licence |
|---|---|---|
| `models/yolov10n.onnx` | [YOLOv10-N](https://github.com/THU-MIG/yolov10) (Tsinghua University), exported to ONNX | [AGPL-3.0](https://github.com/THU-MIG/yolov10/blob/main/LICENSE) |
| `models/tiny.en/` | [faster-whisper tiny.en](https://huggingface.co/Systran/faster-whisper-tiny.en) (Systran), a CTranslate2 conversion of OpenAI Whisper | MIT |

If you redistribute or serve the YOLO weights, follow the AGPL-3.0 terms. The algorithms-only mode (`--no-yolo --no-whisper`) uses neither model.

## How this repo was built

Astra assembled this repository from the recorded runs, extended the replay, built the server and skill, automated Chrome, and made the video. [BUILD_LOG.md](BUILD_LOG.md) records the checks, failures and production choices. The original run figures below come from the supplied measurements and the [labelling](astra/run-stats.json) and [camera](astra/camera/run-stats.json) logs. Robert's ChatGPT subscription covered these runs. Prices are API-equivalent estimates, with no separate API bill.

| Run | Wall time | Input (cached) | Output | API-equivalent cost |
|---|---:|---:|---:|---:|
| Original app | 808.9 s | 4.57M (4.48M) | 24.4k | $3.54 API-equivalent |
| Data-only labelling | 629.5 s | 3,723,953 (3,606,364) | 13,345 | $2.92 API-equivalent |
| Algorithm writing | About 12 min | — | — | About $4.43 API-equivalent |
| Camera only | 62.3 s | 178,133 (142,829) | 2,563 | $0.44 API-equivalent |
| **This build** (repo, app extension, skill, video) | 870.3 s (14.5 min) | 10,260,306 (10,102,496) | 36,696 | $6.77 API-equivalent |
| **Video re-cut** (four acts, README, build log) | 307.9 s | 2,168,221 (2,071,464) | 15,065 | $2.21 API-equivalent |
| **README follow-up** ("What Astra did here") | 55.5 s | 221,832 (183,262) | 2,670 | $0.49 API-equivalent |
| **Video v3** (LABEL / DISTILL / OPTIMISE / BUILD cut) | 247.3 s | 2,106,141 (2,009,362) | 11,271 | $2.03 API-equivalent |

The build run made 107 model requests, none above 272k input tokens, so no long-context pricing applied; its stats are in [astra/build-run-stats.json](astra/build-run-stats.json) (recorded by the orchestrator from the Codex event log). The labelling input included 117,589 uncached tokens. The separate auto-reviewer estimate was $0.28 API-equivalent. Neither the race nor the labelling row adds that reviewer cost.
