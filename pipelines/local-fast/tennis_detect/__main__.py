import argparse
import json
import resource
import subprocess
import sys
import time
import warnings
from dataclasses import asdict
from pathlib import Path

from . import io, vision
from .config import Config

FILES = ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")


def main():
    parser = argparse.ArgumentParser(description="Detect a tennis rally offline (optimised)")
    parser.add_argument("video", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("detections.json"))
    parser.add_argument("--debug-dir", type=Path)
    parser.add_argument("--no-whisper", action="store_true")
    parser.add_argument("--no-yolo", action="store_true")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "coreml", "ane", "opencv", "mps", "mlx"],
        help="YOLO backend. auto/coreml: ONNX Runtime CoreML EP on the Apple GPU (default); "
        "ane: CoreML on the Neural Engine; cpu: ONNX Runtime CPU; opencv: OpenCV DNN as in the "
        "baseline. mps/mlx are aliases for coreml (see README).",
    )
    parser.add_argument(
        "--fast", action="store_true",
        help="speed profile with small, measured quality trade-offs (see README)",
    )
    parser.add_argument("--workers", type=int, default=None, help="frame worker threads")
    parser.add_argument("--timings", type=Path, help="write per-stage timings JSON here")
    parser.add_argument("--camera", type=Path, help="Static camera JSON with doubles corners")
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error("A local video file is required")
    if args.video.resolve() == args.output.resolve():
        parser.error("Output would overwrite the input video")
    begin = time.perf_counter()
    T = {}
    c = Config.fast() if args.fast else Config()
    # Sound worker process (audio decode + spectral analysis + Whisper) starts at t=0 so its
    # interpreter start-up and imports overlap probing; the job follows on stdin.
    folder = c.models / "tiny.en"
    use_whisper = not args.no_whisper and all((folder / f).is_file() for f in FILES)
    io.progress("Probe and launch audio worker")
    worker = subprocess.Popen(
        [sys.executable, "-m", "tennis_detect.sound_worker", "1" if use_whisper else "0"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    s = time.perf_counter()
    meta, extra, offset = io.probe_fast(args.video)
    T["probe"] = time.perf_counter() - s
    corners = None
    if args.camera:
        from .court import fixed_corners
        try:
            corners = fixed_corners(json.loads(args.camera.read_text()), meta)
        except (ValueError, KeyError, OSError, TypeError, AttributeError) as exc:
            worker.terminate()
            worker.wait()
            parser.error(f"Invalid camera file: {exc}")
    job = dict(
        config=json.loads(json.dumps(asdict(c), default=str)),
        video=str(args.video), offset=offset, duration=meta["duration"], whisper=use_whisper,
    )
    worker.stdin.write(json.dumps(job).encode())
    worker.stdin.close()
    worker.stdin = None
    # Vision: single decode pass, frame thread pool + GPU detector thread.
    vt = {}
    io.progress("Decode · court, players and ball in parallel with sound")
    times, tracks = vision.analyse(
        args.video, {**meta, **extra}, c, not args.no_yolo, args.debug_dir,
        device=args.device, workers=args.workers, timer=vt, corners=corners,
    )
    T.update({f"vision.{k}": v for k, v in vt.items()})
    s = time.perf_counter()
    io.progress("Join sound worker")
    out, err = worker.communicate()
    T["sound_wait_after_vision"] = time.perf_counter() - s
    if worker.returncode:
        raise SystemExit(f"sound worker failed: {err.decode(errors='replace')[-2000:]}")
    result = json.loads(out)
    if result["error"]:
        warnings.warn(f"Whisper unavailable ({result['error']}), using spectral speech regions")
    T.update({f"sound.{k}": v for k, v in result["timings"].items()})
    acoustics, speech = result["acoustics"], result["speech"]
    for key in ("crowd", "chirps", "voices", "bass", "strong"):
        if key in acoustics:
            acoustics[key] = [tuple(r) for r in acoustics[key]]
    if args.debug_dir:
        io.dump(args.debug_dir / "audio.json", acoustics)
    from . import fuse, schema

    s = time.perf_counter()
    io.progress("Fuse events and validate")
    lanes = fuse.combine(meta, times, tracks, acoustics, speech, c)
    doc = schema.build(meta, tracks[-1], lanes, c)
    io.dump(args.output, doc)
    T["fuse_schema_write"] = time.perf_counter() - s
    T["total"] = time.perf_counter() - begin
    print(tracks[-1])
    print({key: len(doc[key]) for key in schema.LANES})
    print(f"Validated {args.output} in {T['total']:.2f} seconds")
    if args.timings:
        ru = resource.getrusage(resource.RUSAGE_SELF)
        rc = resource.getrusage(resource.RUSAGE_CHILDREN)
        T["cpu_self"] = ru.ru_utime + ru.ru_stime
        T["cpu_children"] = rc.ru_utime + rc.ru_stime
        T["maxrss_self_mb"] = ru.ru_maxrss / 2**20
        T["detector_backend"] = T.pop("vision.detector_backend", None)
        io.dump(args.timings, {k: round(v, 4) if isinstance(v, float) else v for k, v in T.items()})


if __name__ == "__main__":
    main()

