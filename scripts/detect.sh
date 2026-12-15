#!/bin/sh
set -eu
if [ "$#" -lt 2 ]; then
  echo "Usage: scripts/detect.sh VIDEO OUT [--baseline] [detector flags...]" >&2
  exit 2
fi
root=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
video=$1 output=$2
shift 2
mode=local-fast
if [ "${1:-}" = --baseline ]; then mode=local; shift; fi
mkdir -p "$root/.cache/home"
export CFFIXED_USER_HOME="$root/.cache/home"
export PYTHONPATH="$root/pipelines/$mode" HF_HUB_OFFLINE=1 HF_HOME="$root/.cache/hf"
exec "$root/.venv/bin/python" -m tennis_detect "$video" -o "$output" "$@"
