"""Two-pass court registration, person tracks and motion-blob ball linking."""

import warnings
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from . import court, io


def resize(im, width):
    scale = min(1.0, width / im.shape[1])
    return im if scale == 1 else cv2.resize(im, None, fx=scale, fy=scale)


def yolo_boxes(net, im, c):
    h, w = im.shape[:2]
    net.setInput(cv2.dnn.blobFromImage(im, 1 / 255.0, (c.net_size,) * 2, swapRB=True))
    detections = net.forward().reshape(-1, 6)
    for x1, y1, x2, y2, score, label in detections:
        if label == 0 and score >= c.person_min:
            yield (
                (x1 + x2) * w / (2 * c.net_size),
                y2 * h / c.net_size,
                (y2 - y1) * h / c.net_size,
                score,
            )


def motion_boxes(bg, frame, c):
    small = resize(frame, c.bg_width)
    ratio = frame.shape[1] / small.shape[1]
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
        for x, y, height, conf in people:
            pos = court.project(np.linalg.inv(H[i]), [x, y])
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


def proposals(im, prev, H, c):
    frame = resize(im, c.ball_width)
    ratio = im.shape[1] / frame.shape[1]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(
        hsv, (c.hue[0], c.saturation, c.ball_luma), (c.hue[1], 255, 255)
    )
    white = cv2.inRange(hsv, (0, 0, c.white_luma), (179, c.white_sat, 255))
    if prev is not None:
        motion = cv2.subtract(gray, prev)
        white[motion < c.motion] = 0
    else:
        white.fill(0)
    mask = cv2.bitwise_or(yellow, white)
    mask[: round(c.ball_top * len(mask))] = 0
    m, b = court.pixel_scale(H, c)
    inv = np.linalg.inv(H)
    _, labels, stats, centres = cv2.connectedComponentsWithStats(mask)
    x, y, w, h, a = stats[1:].T
    scale = np.maximum(1, centres[1:, 1] * m + b / ratio)
    size = np.sqrt(4 * a / np.pi) / scale
    valid = (
        (size >= c.ball_size[0])
        & (size <= c.ball_size[1])
        & (np.maximum(w, h) <= np.minimum(w, h) * c.stretch)
    )
    indices = np.flatnonzero(valid)
    positions = court.project(inv, centres[indices + 1] * ratio)
    result = []
    for j in indices[abs(positions[:, 0]) <= c.ball_margin]:
        sl = np.s_[y[j] : y[j] + h[j], x[j] : x[j] + w[j]]
        coloured = np.count_nonzero(yellow[sl]) / a[j]
        moving = prev is None or np.max(motion[sl]) >= c.motion
        if not moving:
            continue
        score = (
            float(moving)
            + c.yellow_bonus * min(1, coloured)
            - c.size_weight * abs(np.log(size[j] / c.ball_diameter))
        )
        if score >= c.min_blob_score:
            result.append([*(centres[j + 1] * ratio), scale[j] * ratio, score])
    return sorted(result, key=lambda p: -p[3])[: c.proposals], gray


def link(candidates, times, c):
    """Dynamic programming over short tracklets with constant velocity extrapolation."""
    prevalence = np.mean(
        [bool(row and row[0][3] >= c.colour_score) for row in candidates]
    )
    if prevalence >= c.colour_prevalence:
        # Keep pale motion near a coloured track (blur or white paint).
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
    # Take the best chain in each uncovered interval, then interpolate internal gaps.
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


def analyse(path, meta, times, c, use_yolo=True, debug=None):
    cv2.setNumThreads(c.threads)
    net = None
    model = c.models / "yolov10n.onnx"
    if use_yolo and model.is_file():
        try:
            net = cv2.dnn.readNetFromONNX(str(model))
        except cv2.error as e:
            warnings.warn(str(e))
    samples, boxes, backgrounds = [], [], []
    next_fit = next_person = 0.0
    bg_indices = set(np.linspace(0, len(times) - 1, c.bg_samples).astype(int))
    for i, (t, frame) in enumerate(zip(times, io.frames(path))):
        if t >= next_fit:
            quad = court.fit(frame, c)
            if quad is not None:
                samples.append((t, quad))
            next_fit = t + c.court_period
        if i in bg_indices:
            backgrounds.append(resize(frame, c.bg_width))
        if net is not None and t >= next_person:
            try:
                boxes.append((i, list(yolo_boxes(net, frame, c))))
            except cv2.error as e:
                warnings.warn(str(e))
                net, boxes = None, []
            next_person = t + c.detect_dt
    if not backgrounds:
        raise ValueError("No decodable frames")
    H = court.register(samples, times, meta, c)
    if net is None:
        bg = np.median(backgrounds, axis=0).astype("uint8")
    io.progress("Track moving ball candidates")
    candidates, prev, next_person = [], None, 0.0
    for i, (t, frame) in enumerate(zip(times, io.frames(path))):
        if net is None and t >= next_person:
            boxes.append((i, list(motion_boxes(bg, frame, c))))
            next_person = t + c.detect_dt
        row, prev = proposals(frame, prev, H[i], c)
        candidates.append(row)
    if len(candidates) != len(times):
        raise ValueError("ffprobe and OpenCV disagree about decoded frame count")
    io.progress("Link players and ball trajectories")
    feet, counts = players(boxes, H, times, c)
    ball = link(candidates, times, c)
    stats = dict(
        court_fits=len(samples),
        player_detections=counts,
        detector="YOLOv10n" if net is not None else "temporal median",
        ball_frames=int(np.isfinite(ball[:, 0]).sum()),
        frames=len(times),
    )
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
    return H, feet, ball, stats
