import argparse
from pathlib import Path
from time import perf_counter
from . import audio, commentary, fuse, io, schema, vision
from .config import Config


def main():
    parser = argparse.ArgumentParser(description="Detect a tennis rally offline")
    parser.add_argument("video", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("detections.json"))
    parser.add_argument("--debug-dir", type=Path)
    parser.add_argument("--no-whisper", action="store_true")
    parser.add_argument("--no-yolo", action="store_true")
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error("A local video file is required")
    if args.video.resolve() == args.output.resolve():
        parser.error("Output would overwrite the input video")
    start = perf_counter()
    c = Config()
    io.progress("Probe frame timestamps")
    meta, times, offset = io.probe(args.video)
    io.progress("Find audio onsets")
    x = io.soundtrack(args.video, c.rate, offset)
    acoustics = audio.analyse(x, meta["duration"], c)
    io.progress("Analyse commentary")
    speech = commentary.transcribe(x, c, not args.no_whisper)
    if args.debug_dir:
        io.dump(args.debug_dir / "audio.json", acoustics)
    io.progress("Fit court and locate players")
    tracks = vision.analyse(
        args.video, meta, times, c, not args.no_yolo, args.debug_dir
    )
    io.progress("Fuse events and validate")
    lanes = fuse.combine(meta, times, tracks, acoustics, speech, c)
    doc = schema.build(meta, tracks[-1], lanes, c)
    io.dump(args.output, doc)
    print(tracks[-1])
    print({key: len(doc[key]) for key in schema.LANES})
    print(f"Validated {args.output} in {perf_counter() - start:.2f} seconds")


if __name__ == "__main__":
    main()
