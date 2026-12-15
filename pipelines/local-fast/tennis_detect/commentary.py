"""Offline Whisper in a separate process to isolate PyAV and OpenCV libraries.

Optimised: the worker process is started at t=0 (Python start-up, faster-whisper import and
model load overlap with the main process's decoding); audio is streamed to it as soon as it is
decoded, and the result is collected at the end.
"""

import json
import subprocess
import sys
import threading
import warnings
from dataclasses import asdict
import numpy as np


FILES = ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")


class Pending:
    def __init__(self, proc=None):
        self.proc, self.writer, self.failed = proc, None, proc is None

    def feed(self, x):
        if self.proc is None:
            return
        if not len(x):
            self.proc.kill()
            self.proc = None
            return

        def write():
            try:
                self.proc.stdin.write(x.astype("<f4").tobytes())
                self.proc.stdin.close()
            except OSError:
                pass

        self.writer = threading.Thread(target=write, daemon=True)
        self.writer.start()

    def result(self):
        if self.proc is None:
            return []
        try:
            if self.writer is not None:
                self.writer.join()
                self.proc.stdin = None  # already written and closed by the feeder
            out, err = self.proc.communicate()
            if self.proc.returncode:
                raise subprocess.CalledProcessError(self.proc.returncode, "whisper", out, err)
            if not out.strip():
                raise ValueError(err.decode(errors="replace")[-800:])
            return json.loads(out)
        except (OSError, ValueError, subprocess.CalledProcessError) as e:
            warnings.warn(
                f"Whisper unavailable ({type(e).__name__}: {e}), using spectral speech regions"
            )
            return []


def start(c, enabled=True):
    folder = c.models / "tiny.en"
    if not enabled or not all((folder / f).is_file() for f in FILES):
        return Pending()
    settings = json.dumps(asdict(c), default=str)
    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", "tennis_detect.commentary", settings],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError:
        return Pending()
    return Pending(proc)


def transcribe(x, c, enabled=True):
    """Baseline-compatible blocking API."""
    if not len(x):
        return []
    p = start(c, enabled)
    p.feed(x)
    return p.result()


if __name__ == "__main__":
    import os
    from pathlib import Path
    from .config import Config

    c = Config(**json.loads(sys.argv[1]))
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HOME=str(Path(c.models) / "hf"),
    )
    from scipy.signal import resample_poly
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

