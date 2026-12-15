"""Single-pass, multi-threaded vision: court registration, people and ball proposals.

Optimised version of the baseline vision.py. Results are identical by design:
- the video is decoded once (OpenCV/FFmpeg) and frame timestamps are read from the
  decoder instead of a separate full ffprobe decode;
- court fits, the H-independent part of ball proposals and person detection run
  concurrently on a thread pool (OpenCV releases the GIL) while the main thread decodes;
- the homography-dependent part of each proposal (court scale, lateral margin, score)
  is applied afterwards, vectorised, once all court fits are known;
- YOLOv10n runs on ONNX Runtime's CoreML execution provider (Apple GPU) when available.
"""

import os
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import court, io


def resize(im, width):
    scale = min(1.0, width / im.shape[1])
    return im if scale == 1 else cv2.resize(im, None, fx=scale, fy=scale)


# --------------------------------------------------------------------------- people


def _boxes(detections, h, w, c):
    for x1, y1, x2, y2, score, label in detections:
        if label == 0 and score >= c.person_min:
            yield (
                (x1 + x2) * w / (2 * c.net_size),
                y2 * h / c.net_size,
                (y2 - y1) * h / c.net_size,
                score,
            )


def yolo_boxes(net, im, c):
    """Baseline OpenCV DNN path (kept for parity tests)."""
    h, w = im.shape[:2]
    net.setInput(cv2.dnn.blobFromImage(im, 1 / 255.0, (c.net_size,) * 2, swapRB=True))
    yield from _boxes(net.forward().reshape(-1, 6), h, w, c)


class Detector:
    """YOLOv10n person detector with selectable backend.

    auto   -> coreml if ONNX Runtime has the CoreML EP, else cpu
    coreml -> ONNX Runtime + CoreML EP, MLProgram, CPU+GPU (Apple GPU via Metal)
    ane    -> ONNX Runtime + CoreML EP restricted to CPU + Neural Engine
    cpu    -> ONNX Runtime CPU EP (4 threads)
    opencv -> OpenCV DNN exactly as the baseline
    mps/mlx are accepted as aliases for coreml: there is no PyTorch/MLX port of the
    exported YOLOv10n here, and the Apple-GPU path is already served by CoreML.
    """

    def __init__(self, model, c, device="auto"):
        self.c, self.name, self.run = c, None, None
        if device in ("mps", "mlx"):
            warnings.warn(f"--device {device}: using the CoreML (Apple GPU) backend")
        want = {"auto": "coreml", "mps": "coreml", "mlx": "coreml"}.get(device, device)
        if want in ("coreml", "ane", "cpu"):
            try:
                import onnxruntime as ort

                so = ort.SessionOptions()
                so.log_severity_level = 3
                so.intra_op_num_threads = c.threads if want == "cpu" else 2
                so.add_session_config_entry("session.intra_op.allow_spinning", "0")
                if want == "cpu":
                    providers = ["CPUExecutionProvider"]
                else:
                    if "CoreMLExecutionProvider" not in ort.get_available_providers():
                        raise RuntimeError("CoreML EP unavailable")
                    units = "CPUAndNeuralEngine" if want == "ane" else "CPUAndGPU"
                    cache = Path(c.models) / "coreml-cache" / units
                    cache.mkdir(parents=True, exist_ok=True)
                    providers = [
                        (
                            "CoreMLExecutionProvider",
                            dict(
                                ModelFormat="MLProgram",
                                MLComputeUnits=units,
                                ModelCacheDirectory=str(cache),
                            ),
                        ),
                        "CPUExecutionProvider",
                    ]
                sess = ort.InferenceSession(str(model), so, providers=providers)
                name = sess.get_inputs()[0].name
                self.run = lambda blob: sess.run(None, {name: blob})[0].reshape(-1, 6)
                self.name = f"YOLOv10n (onnxruntime {want})"
            except Exception as e:  # fall back to the baseline backend
                warnings.warn(f"{want} backend unavailable ({e}); using OpenCV DNN")
        if self.run is None:
            net = cv2.dnn.readNetFromONNX(str(model))
            lock = threading.Lock()

            def run(blob):
                with lock:
                    cv2.setNumThreads(c.threads)  # baseline DNN speed needs its threads
                    net.setInput(blob)
                    return net.forward().reshape(-1, 6)

            self.run, self.name = run, "YOLOv10n (opencv dnn)"

    def __call__(self, im):
        c = self.c
        h, w = im.shape[:2]
        blob = cv2.dnn.blobFromImage(im, 1 / 255.0, (c.net_size,) * 2, swapRB=True)
        return list(_boxes(self.run(blob), h, w, c))


def motion_boxes(bg, frame, c):
    small = resize(frame, c.bg_width)
    yield from _motion(bg, small, frame.shape[1] / small.shape[1], c)


def _motion(bg, small, ratio, c):
    mask = (cv2.absdiff(small, bg).max(axis=2) > c.bg_delta).astype("uint8")
    size = max(1, round(c.close_size * small.shape[1]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        fill = area / (w * h)
        if w <= h * c.body_aspect and fill >= c.body_fill:
            yield (x + w / 2) * ratio, (y + h) * ratio, h * ratio, fill


def players(boxes, H, times, c):
    track = np.full((len(H), 2, 2), np.nan)
    last = [None, None]
    for i, people in boxes:
        best = [0.0, 0.0]
        m, b = court.pixel_scale(H[i], c)
        inv = np.linalg.inv(H[i]) if people else None
        for x, y, height, conf in people:
            pos = court.project(inv, [x, y])
            size = height / max(1, m * y + b)
            side = int(pos[1] > c.length / 2)
            if (
                abs(pos[0]) > c.player_x
                or not -c.behind <= pos[1] <= c.length + c.behind
            ):
                continue
            if not c.heights[0] <= size <= c.heights[1]:
                continue
            prior = np.linalg.norm(pos - last[side]) if last[side] is not None else 0
            score = conf * np.exp(
                -prior / c.track_scale - abs(np.log(size / c.person_height))
            )
            if score > best[side]:
                best[side], track[i, side] = score, pos
        for side in range(2):
            if best[side]:
                last[side] = track[i, side]
    counts = np.isfinite(track[:, :, 0]).sum(axis=0)
    for s in range(2):
        valid = np.isfinite(track[:, s, 0])
        if not valid.any():
            track[:, s] = [0, s * c.length]
            continue
        for a in range(2):
            track[:, s, a] = np.interp(times, times[valid], track[valid, s, a])
    return gaussian_filter1d(
        track, c.player_smooth * len(times) / max(times[-1], c.player_smooth), axis=0
    ), counts.tolist()


# ----------------------------------------------------------------------------- ball


def raw_proposals(im, prev_im, c):
    """Everything in the baseline proposals() that does not need the homography."""
    frame = resize(im, c.ball_width)
    ratio = im.shape[1] / frame.shape[1]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(
        hsv, (c.hue[0], c.saturation, c.ball_luma), (c.hue[1], 255, 255)
    )
    white = cv2.inRange(hsv, (0, 0, c.white_luma), (179, c.white_sat, 255))
    moving_px = None
    if prev_im is not None:
        prev = cv2.cvtColor(resize(prev_im, c.ball_width), cv2.COLOR_BGR2GRAY)
        motion = cv2.subtract(gray, prev)
        # 255 where motion >= threshold, 0 elsewhere (same test as baseline)
        moving_px = cv2.threshold(motion, c.motion - 1, 255, cv2.THRESH_BINARY)[1]
        white = cv2.bitwise_and(white, moving_px)
    else:
        white.fill(0)
    mask = cv2.bitwise_or(yellow, white)
    mask[: round(c.ball_top * len(mask))] = 0
    return _components(ratio, yellow, moving_px, mask, c)


def _components(ratio, yellow, moving_px, mask, c):
    _, _, stats, centres = cv2.connectedComponentsWithStats(mask)
    x, y, w, h, a = stats[1:].T
    keep = np.flatnonzero(np.maximum(w, h) <= np.minimum(w, h) * c.stretch)
    x, y, w, h, a = x[keep], y[keep], w[keep], h[keep], a[keep]
    n = len(keep)
    coloured = np.empty(n)
    moving = np.ones(n, bool)
    if n > 24:
        iy = cv2.integral(yellow)
        sy = iy[y + h, x + w] - iy[y, x + w] - iy[y + h, x] + iy[y, x]
        coloured[:] = (sy // 255) / a
        if moving_px is not None:
            im_ = cv2.integral(moving_px)
            moving = (im_[y + h, x + w] - im_[y, x + w] - im_[y + h, x] + im_[y, x]) > 0
    else:
        for k in range(n):
            sl = np.s_[y[k] : y[k] + h[k], x[k] : x[k] + w[k]]
            coloured[k] = np.count_nonzero(yellow[sl]) / a[k]
            if moving_px is not None:
                moving[k] = bool(moving_px[sl].any())
    return ratio, a, centres[1:][keep], coloured, moving


def finish_proposals(raw, H, c):
    """Homography-dependent part of the baseline proposals(), vectorised."""
    ratio, a, cen, coloured, moving = raw
    if not len(a):
        return []
    m, b = court.pixel_scale(H, c)
    scale = np.maximum(1, cen[:, 1] * m + b / ratio)
    size = np.sqrt(4 * a / np.pi) / scale
    indices = np.flatnonzero((size >= c.ball_size[0]) & (size <= c.ball_size[1]))
    if not len(indices):
        return []
    positions = court.project(np.linalg.inv(H), cen[indices] * ratio)
    result = []
    for j in indices[abs(positions[:, 0]) <= c.ball_margin]:
        if not moving[j]:
            continue
        score = (
            1.0
            + c.yellow_bonus * min(1, coloured[j])
            - c.size_weight * abs(np.log(size[j] / c.ball_diameter))
        )
        if score >= c.min_blob_score:
            result.append([*(cen[j] * ratio), scale[j] * ratio, score])
    return sorted(result, key=lambda p: -p[3])[: c.proposals]


def proposals(im, prev, H, c):
    """Baseline-compatible single-frame API (prev is a BGR frame here)."""
    return finish_proposals(raw_proposals(im, prev, c), H, c)


def link(candidates, times, c):
    """Dynamic programming over short tracklets with constant velocity extrapolation."""
    prevalence = np.mean(
        [bool(row and row[0][3] >= c.colour_score) for row in candidates]
    )
    if prevalence >= c.colour_prevalence:
        strong = [
            (i, row[0])
            for i, row in enumerate(candidates)
            if row and row[0][3] >= c.colour_score
        ]
        anchors = np.array([i for i, _ in strong])
        xy = np.array([p[:2] for _, p in strong])
        centre = np.column_stack(
            [np.interp(times, times[anchors], axis) for axis in xy.T]
        )
        candidates = [
            [
                p
                for p in row
                if p[3] >= c.colour_score
                or np.linalg.norm(p[:2] - centre[i]) < c.pale_radius * p[2]
            ]
            for i, row in enumerate(candidates)
        ]
    tracks = []
    for i, row in enumerate(candidates):
        current = []
        for x, y, scale, quality in row:
            p = np.array([x, y])
            best, parent = 0.0, None
            for j in range(i - 1, -1, -1):
                dt = times[i] - times[j]
                if dt > c.gap:
                    break
                if dt <= 0:
                    continue
                for node in tracks[j]:
                    old, score, velocity, _, _ = node
                    d = p - old
                    dist = np.hypot(*d) / scale
                    if not c.min_displacement < dist <= c.max_speed * dt:
                        continue
                    residual = np.linalg.norm(d - velocity * dt) / scale
                    bonus = c.velocity_weight * np.exp(
                        -residual / c.link_error
                    ) - c.turn_cost * np.log1p(residual / c.link_error)
                    merit = score + c.link_reward * (1 - dt / c.gap) + bonus
                    if merit > best:
                        best, parent = merit, node
            speed = (
                (p - parent[0]) / (times[i] - times[parent[4]])
                if parent
                else np.zeros(2)
            )
            current.append((p, best + quality, speed, parent, i))
        tracks.append(current)
    ball = np.full((len(times), 2), np.nan)
    chains = sorted((n for row in tracks for n in row), key=lambda n: -n[1])
    occupied = np.zeros(len(times), bool)
    for node in chains:
        end = node[4]
        chain = []
        while node is not None and not occupied[node[4]]:
            chain.append(node)
            node = node[3]
        if not chain or times[end] - times[chain[-1][4]] < c.track_min:
            continue
        idx = [n[4] for n in reversed(chain)]
        sl = slice(idx[0], end + 1)
        if occupied[sl].any():
            continue
        occupied[sl] = True
        for axis in range(2):
            ball[sl, axis] = np.interp(
                times[sl], times[idx], [n[0][axis] for n in reversed(chain)]
            )
    return ball


# ------------------------------------------------------------------------- pipeline


def analyse(path, meta, c, use_yolo=True, debug=None, device="auto", workers=None,
            timer=None, detector=None, corners=None):
    """Decode once; returns (times, (H, feet, ball, stats))."""
    timer = timer if timer is not None else {}
    workers = workers or max(2, (os.cpu_count() or 4) - 2)
    cv2.setNumThreads(1)  # parallelism comes from the frame pool
    model = c.models / "yolov10n.onnx"
    det_pool = ThreadPoolExecutor(2, thread_name_prefix="yolo")
    det_future = None
    if detector is not None:
        det_future = det_pool.submit(lambda: detector)
    elif use_yolo and model.is_file():
        det_future = det_pool.submit(Detector, model, c, device)
    pool = ThreadPoolExecutor(workers, thread_name_prefix="frame")
    gate = threading.BoundedSemaphore(2 * workers)
    det_gate = threading.BoundedSemaphore(12)  # detector queue must not stall decoding

    def submit(ex, fn, *args, g=gate):
        g.acquire()
        f = ex.submit(fn, *args)
        f.add_done_callback(lambda _: g.release())
        return f

    def detect(im):
        return det_future.result()(im)

    expected = meta.get("frames_expected")
    bg_indices = (
        set(np.linspace(0, expected - 1, c.bg_samples).astype(int)) if expected else set()
    )
    start, duration = meta.get("start", 0.0), meta["duration"]
    cap = cv2.VideoCapture(str(path))
    times, raws, fits, boxes, smalls, backgrounds = [], [], [], [], [], {}
    next_fit = next_person = 0.0
    prev = None
    no_net = det_future is None
    t0 = time.perf_counter()
    try:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = round(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000, 6) - start
            t = min(max(t, 0.0), duration)
            times.append(t)
            if corners is None and t >= next_fit:
                fits.append((t, submit(pool, court.fit, frame, c)))
                next_fit = t + c.court_period
            if not no_net and t >= next_person:
                boxes.append((i, submit(det_pool, detect, frame, g=det_gate)))
                next_person = t + c.detect_dt
            elif no_net:
                if i in bg_indices:
                    backgrounds[i] = resize(frame, c.bg_width)
                if t >= next_person:
                    smalls.append((i, resize(frame, c.bg_width), frame.shape[1]))
                    next_person = t + c.detect_dt
            raws.append(submit(pool, raw_proposals, frame, prev, c))
            prev = frame
            i += 1
    finally:
        cap.release()
    timer["decode_dispatch"] = time.perf_counter() - t0
    if not times:
        raise ValueError("No decodable frames")
    times = np.asarray(times)
    samples = [(t, q) for t, f in fits if (q := f.result()) is not None]
    if corners is not None:
        samples = [(0, corners)]
    timer["court_wait"] = time.perf_counter() - t0
    H = court.register(samples, times, meta, c)
    raws = [f.result() for f in raws]
    timer["proposals_wait"] = time.perf_counter() - t0
    candidates = list(pool.map(finish_proposals, raws, H, [c] * len(raws)))
    detector_name = "temporal median"
    if no_net:
        if expected != len(times):  # rare: frame-count prediction failed, re-read
            want = set(np.linspace(0, len(times) - 1, c.bg_samples).astype(int))
            backgrounds = {
                j: resize(f, c.bg_width)
                for j, f in enumerate(io.frames(path))
                if j in want
            }
        stack = np.array([backgrounds[k] for k in sorted(backgrounds)])
        if len(stack) % 2:  # odd count: the median is an element, partition is exact
            bg = np.partition(stack, len(stack) // 2, axis=0)[len(stack) // 2]
        else:
            bg = np.median(stack, axis=0).astype("uint8")
        timer["background"] = time.perf_counter() - t0
        boxes = list(
            zip(
                [j for j, _, _ in smalls],
                pool.map(lambda r: list(_motion(bg, r[1], r[2] / r[1].shape[1], c)), smalls),
            )
        )
    else:
        boxes = [(j, f.result()) for j, f in boxes]
        timer["detector_backend"] = det_future.result().name
        detector_name = "YOLOv10n"
    timer["vision_join"] = time.perf_counter() - t0
    pool.shutdown()
    det_pool.shutdown()
    io.progress("Link players and ball trajectories")
    feet, counts = players(boxes, H, times, c)
    ball = link(candidates, times, c)
    timer["vision_total"] = time.perf_counter() - t0
    stats = dict(
        court_fits=len(samples),
        player_detections=counts,
        detector=detector_name,
        ball_frames=int(np.isfinite(ball[:, 0]).sum()),
        frames=len(times),
    )
    if corners is not None:
        stats.update(camera_fixed=True, court_fits=0)
    if debug:
        io.dump(debug / "vision.json", stats)
        io.dump(
            debug / "ball_track.json",
            [
                dict(
                    frame=i,
                    t=t,
                    x_px=x if np.isfinite(x) else None,
                    y_px=y if np.isfinite(y) else None,
                )
                for i, (t, (x, y)) in enumerate(zip(times, ball))
            ],
        )
        np.savez_compressed(
            debug / "geometry.npz", times=times, H=H, feet=feet, ball=ball
        )
    return times, (H, feet, ball, stats)

