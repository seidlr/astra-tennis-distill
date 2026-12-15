"""Fetch only the omitted Whisper weights. Never install an unverified download."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
import subprocess

WEIGHTS = Path(__file__).resolve().parents[1] / "models/tiny.en/model.bin"
URL = "https://huggingface.co/Systran/faster-whisper-tiny.en/resolve/main/model.bin"
SHA = "1a5afae06a4db91c975c9a9d78be5cc110ee4ea022ad57d55492e4550e936b2a"


def valid(path):
    if not path.is_file():
        return False
    digest = sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest() == SHA


def main():
    if not valid(WEIGHTS):
        with NamedTemporaryFile(dir=WEIGHTS.parent, delete=False) as temp:
            path = Path(temp.name)
        try:
            subprocess.run(["curl", "-q", "-fsSL", "--proto", "=https", "--retry", "2",
                            "--max-time", "180", URL, "-o", str(path)], check=True)
            if not valid(path):
                raise SystemExit("Whisper checksum mismatch")
            path.replace(WEIGHTS)
        finally:
            path.unlink(missing_ok=True)
    print("Whisper tiny.en SHA-256 verified")


if __name__ == "__main__":
    main()
