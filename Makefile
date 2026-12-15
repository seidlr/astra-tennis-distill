export UV_CACHE_DIR := $(CURDIR)/.cache/uv
export npm_config_cache := $(CURDIR)/.cache/npm
export PIP_CACHE_DIR := $(CURDIR)/.cache/pip
export XDG_CACHE_HOME := $(CURDIR)/.cache
export TMPDIR := $(CURDIR)/.cache/tmp
export HF_HUB_OFFLINE := 1
export PATH := $(CURDIR)/.venv/bin:$(HOME)/.local/bin:/opt/homebrew/bin:$(PATH)
PY := .venv/bin/python
VIDEO ?= app/clip.mp4
OUT ?= out/detections.json
export VIDEO OUT CONFIRM
.PHONY: setup app test bench detect video astra-rerun browser
setup:
	mkdir -p .cache/tmp out
	command -v ffmpeg && command -v ffprobe
	test -x $(PY) || uv venv --python 3.11 .venv
	uv pip install --python $(PY) -r requirements-dev.txt
	$(PY) scripts/models.py
app:
	$(PY) -m server
detect:
	scripts/detect.sh "$$VIDEO" "$$OUT" $(FLAGS)
bench:
	$(PY) -m server.runner
test:
	PYTHONPATH=pipelines/local $(PY) -m unittest discover -s pipelines/local/tests
	PYTHONPATH=pipelines/local-fast $(PY) -m unittest discover -s pipelines/local-fast/tests
	PYTHONPATH=pipelines/local-fast $(PY) -m unittest discover -s tests
browser:
	$(PY) -m video.capture --test
video:
	$(PY) -m video.capture
	$(PY) -m video.build
astra-rerun:
	$(PY) scripts/rerun.py

.PHONY: camera-check
camera-check:
	scripts/detect.sh app/clip.mp4 out/camera/local-detections.json --debug-dir out/camera/debug
	$(PY) scripts/camera/evaluate.py
	$(PY) scripts/camera/run_arcs.py
