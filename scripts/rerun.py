"""Manual opt-in only. Never imported by the app, setup, tests or video build."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

if os.environ.get("CONFIRM") != "1":
    raise SystemExit("Refusing a live model call. About $3 API-equivalent and 10 min. "
                     "Only proceed with make astra-rerun CONFIRM=1 if authorised.")
root = Path(__file__).resolve().parents[1]
(root / "out").mkdir(exist_ok=True)
work = Path(tempfile.mkdtemp(dir=root / "out", prefix="live-"))
shutil.copyfile(root / "app/clip.mp4", work / "clip.mp4")
schema = (root / "astra/SCHEMA.md").read_text().replace("/tmp/astra-rerun", str(work))
(work / "SCHEMA.md").write_text(schema)
prompt = (root / "astra/prompt.txt").read_text().replace("/tmp/astra-rerun", str(work))
prompt = "\n".join(line for line in prompt.splitlines() if not line.startswith("Optionally,"))
print("New run directory", work, flush=True)
subprocess.run(["codex", "exec", "--sandbox", "workspace-write", "--model", "gpt-6.3-astra",
                "-c", 'model_reasoning_effort="high"', "-"], input=prompt, text=True,
               cwd=work, check=True)
subprocess.run([root / ".venv/bin/python", root / "pipelines/local-fast/tennis_detect/schema.py",
                work / "detections.json"], check=True)
