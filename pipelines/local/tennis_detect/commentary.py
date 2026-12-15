"""Offline Whisper in a separate process to isolate PyAV and OpenCV libraries."""

import json
import subprocess
import sys
import warnings
from dataclasses import asdict
import numpy as np


def transcribe(x, c, enabled=True):
    folder = c.models / "tiny.en"
    files = ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")
    if not enabled or not len(x) or not all((folder / f).is_file() for f in files):
        return []
    try:
        settings = json.dumps(asdict(c), default=str)
        run = subprocess.run(
            [sys.executable, "-m", "tennis_detect.commentary", settings],
            input=x.astype("<f4").tobytes(),
            capture_output=True,
            check=True,
        )
        return json.loads(run.stdout)
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        warnings.warn(
            f"Whisper unavailable ({type(e).__name__}), using spectral speech regions"
        )
        return []


if __name__ == "__main__":
    import os
    from pathlib import Path
    from scipy.signal import resample_poly
    from .config import Config

    c = Config(**json.loads(sys.argv[1]))
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HOME=str(Path(c.models) / "hf"),
    )
    from faster_whisper import WhisperModel

    model = WhisperModel(
        str(Path(c.models) / "tiny.en"),
        device="cpu",
        compute_type="int8",
        cpu_threads=c.threads,
        local_files_only=True,
    )
    samples = np.frombuffer(sys.stdin.buffer.read(), "<f4")
    audio = resample_poly(samples, c.asr_rate, c.rate)
    segments, _ = model.transcribe(
        audio,
        language=c.asr_language,
        vad_filter=True,
        word_timestamps=True,
        condition_on_previous_text=False,
        beam_size=c.asr_beam,
    )
    print(
        json.dumps(
            [
                dict(t=s.start, end=s.end, text=s.text.strip())
                for s in segments
                if s.text.strip() and s.avg_logprob >= c.asr_logprob
            ]
        )
    )
