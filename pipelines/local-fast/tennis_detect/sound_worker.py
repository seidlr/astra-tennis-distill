"""Sound worker process: audio decode, spectral analysis and Whisper, off the main process.

The main process only does vision (OpenCV + ONNX Runtime). This process imports SciPy's
signal package (~1 s) and faster-whisper/PyAV in parallel with it, so neither the import
cost nor the GIL contention lands on the vision critical path. It also keeps PyAV and
OpenCV's bundled FFmpeg libraries in separate processes, as the baseline did.
"""

import json
import subprocess
import sys

import numpy as np


def soundtrack(path, rate, offset):
    """Same as io.soundtrack (mono), without importing OpenCV."""
    if offset is None:
        return np.empty(0, np.float32)
    raw = subprocess.check_output(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe",
            "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-",
        ]
    )
    x = np.frombuffer(raw, "<f4").reshape(-1, 1)
    n = round(offset * rate)
    x = np.pad(x[max(0, -n) :], ((max(n, 0), 0), (0, 0)))
    return x[:, 0]


def whisper(x, c):
    import os
    from pathlib import Path
    from .scipy_lite import resample_poly

    os.environ.update(
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HOME=str(Path(c.models) / "hf")
    )
    from faster_whisper import WhisperModel

    model = WhisperModel(
        str(Path(c.models) / "tiny.en"), device="cpu", compute_type="int8",
        cpu_threads=c.threads, local_files_only=True,
    )
    audio = resample_poly(x, c.asr_rate, c.rate)
    segments, _ = model.transcribe(
        audio, language=c.asr_language, vad_filter=True, word_timestamps=True,
        condition_on_previous_text=False, beam_size=c.asr_beam,
    )
    return [
        dict(t=s.start, end=s.end, text=s.text.strip())
        for s in segments
        if s.text.strip() and s.avg_logprob >= c.asr_logprob
    ]


def main():
    import time
    from pathlib import Path
    from .config import Config
    from . import audio

    want_whisper = sys.argv[1] == "1"
    if want_whisper:  # import while the parent probes the file (job arrives on stdin)
        import faster_whisper  # noqa: F401
    job = json.loads(sys.stdin.read())
    settings = job["config"]
    settings["models"] = Path(settings["models"])
    c = Config(**{k: tuple(v) if isinstance(v, list) else v for k, v in settings.items()})
    T = {}
    s = time.perf_counter()
    x = soundtrack(job["video"], c.rate, job["offset"])
    T["audio_decode"] = time.perf_counter() - s
    s = time.perf_counter()
    acoustics = audio.analyse(x, job["duration"], c)
    T["audio_analyse"] = time.perf_counter() - s
    speech, error = [], None
    if job["whisper"] and len(x):
        s = time.perf_counter()
        try:
            speech = whisper(x, c)
        except Exception as e:  # mirror the baseline's fallback
            error = f"{type(e).__name__}: {e}"
        T["whisper"] = time.perf_counter() - s
    sys.stdout.write(json.dumps(dict(acoustics=acoustics, speech=speech, error=error, timings=T)))


if __name__ == "__main__":
    main()

