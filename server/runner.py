"""One allow-listed set of runs shared by HTTP, tests and the benchmark."""
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
CLIP = ROOT / "app/clip.mp4"
REFERENCE = json.loads((ROOT / "astra/detections.json").read_text())
VARIANTS = {
    "baseline": ["--baseline"],
    "baseline-plain": ["--baseline", "--no-yolo", "--no-whisper"],
    "precise": [],
    "precise-plain": ["--no-yolo", "--no-whisper"],
    "fast": ["--fast"],
    "fast-plain": ["--fast", "--no-yolo", "--no-whisper"],
}


def score(events, reference):
    """Ordered onsets. Maximise pairs, then minimise total absolute error."""
    previous = [(0, 0.)] * (len(reference) + 1)
    for event in events:
        row = [(0, 0.)]
        for i, ref in enumerate(reference):
            options = [previous[i+1], row[-1]]
            diff = abs(event["t"] - ref["t"])
            if diff <= .15:
                n, error = previous[i]
                options.append((n+1, error-diff))
            row.append(max(options))
        previous = row
    n, error = previous[-1]
    return dict(matches=n, total=len(reference), extra=len(events)-n,
                ms=round(-1000*error/n, 1) if n else None)


def run(key, progress, folder):
    args = VARIANTS[key]
    if "--no-yolo" not in args:
        for name in ("yolov10n.onnx", "tiny.en/model.bin", "tiny.en/config.json",
                     "tiny.en/tokenizer.json", "tiny.en/vocabulary.txt"):
            if not (ROOT / "models" / name).is_file():
                raise RuntimeError("Missing model files. Run make setup.")
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{key}.json"
    cmd = [ROOT / "scripts/detect.sh", CLIP, dest, *args]
    timings = folder / f"{key}-stages.json"
    if "--baseline" not in args:
        cmd += ["--timings", timings]
    progress("Starting Python")
    start = perf_counter()
    with subprocess.Popen(cmd, cwd=ROOT, env=dict(os.environ, TENNIS_PROGRESS="1"),
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
        log = []
        for line in proc.stdout:
            if line.startswith("STAGE "):
                progress(line[6:].strip())
            else:
                log.append(line)
        status = proc.wait()
    elapsed = perf_counter() - start
    if status or ("--no-yolo" not in args and
                  ("YOLOv10n" not in "".join(log) or "Whisper unavailable" in "".join(log))):
        print("".join(log)[-2000:], flush=True)
        raise RuntimeError("Detector or model failed. See the server terminal.")
    data = json.loads(dest.read_text())
    scores = {lane: score(data[lane], REFERENCE[lane]) for lane in ("racket_hits", "bounces")}
    return dict(key=key, seconds=elapsed, speed=data["video"]["duration"]/elapsed,
                agreement=scores, data=data,
                stages=json.loads(timings.read_text()) if "--baseline" not in args else {})


def bench():
    folder = ROOT / "out/bench"
    results = []
    for key in VARIANTS:
        result = run(key, lambda stage: None, folder)
        result.pop("data")
        print(key, f"{result['seconds']:.2f} s  {result['speed']:.1f}×", result["agreement"], flush=True)
        results.append(result)
    (folder / "results.json").write_text(json.dumps(results, indent=2))
    for suffix in ("", "-plain"):
        if (folder / f"baseline{suffix}.json").read_bytes() != (folder / f"precise{suffix}.json").read_bytes():
            raise SystemExit(f"Precise{suffix} differs from baseline")
    print("Both precise outputs are byte-identical to baseline.")


if __name__ == "__main__":
    bench()
