"""Fit the doubles rectangle by support for the entire painted court template."""

from itertools import combinations, product
import cv2
import numpy as np


def project(matrix, points):
    p = np.asarray(points, dtype=np.float64)
    flat = p.reshape(-1, 2)
    v = flat @ matrix[:, :2].T + matrix[:, 2]
    return (v[:, :2] / np.where(abs(v[:, 2:]) < 1e-9, 1e-9, v[:, 2:])).reshape(p.shape)


def template(c):
    a, b, length = c.width / 2, c.singles / 2, c.length
    low, high = length / 2 - c.service, length / 2 + c.service
    corners = np.float32([[-a, 0], [a, 0], [a, length], [-a, length]])
    lines = [((x, 0), (x, length)) for x in (-a, -b, b, a)]
    lines += [((-w, y), (w, y)) for w, y in ((a, 0), (a, length), (b, low), (b, high))]
    lines.append(((0, low), (0, high)))
    return corners, np.concatenate(
        [np.linspace(u, v, c.grid_samples) for u, v in lines]
    )


def fit(frame, c):
    scale = min(1, c.fit_width / frame.shape[1])
    gray = cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    threshold = np.clip(np.percentile(gray, c.line_quantile), *c.line_limits)
    mask = (gray >= threshold).astype("uint8")
    lines = cv2.HoughLinesP(
        mask,
        1,
        np.deg2rad(c.hough_step),
        round(w * c.votes),
        minLineLength=w * c.min_line,
        maxLineGap=w * c.line_gap,
    )
    if lines is None:
        return None
    tol = max(1, round(h * c.line_tol))
    support = cv2.dilate(mask, np.ones((2 * tol + 1,) * 2, np.uint8))
    flat, left, right = [], [], []
    for x, y, u, v in sorted(
        lines.reshape(-1, 4).astype(float), key=lambda r: -np.linalg.norm(r[:2] - r[2:])
    ):
        dx, dy = u - x, v - y
        if abs(dy) < abs(dx) * c.flat_slope:
            family, m, k = flat, dy / dx, y - dy / dx * x
            centre = w / 2
        elif dy and c.side_slopes[0] < abs(dx / dy) < c.side_slopes[1]:
            family, m, k = left if dx / dy < 0 else right, dx / dy, x - dx / dy * y
            centre = h / 2
        else:
            continue
        if len(family) < c.line_count and all(
            abs((m - a) * centre + k - b) > tol for a, b in family
        ):
            family.append((m, k))

    def cross(horizontal, side):
        m, b = horizontal
        n, d = side
        y = (m * d + b) / (1 - m * n)
        return n * y + d, y

    corners, grid = template(c)
    best, result = c.min_support, None
    flat.sort(key=lambda line: line[0] * w / 2 + line[1])
    for (far, near), a, b in product(combinations(flat, 2), left, right):
        quad = np.float32(
            [cross(near, a), cross(near, b), cross(far, b), cross(far, a)]
        )
        if (
            quad[0, 1] - quad[3, 1] < h * c.min_depth
            or quad[2, 0] - quad[3, 0] < w * c.min_span
        ):
            continue
        H = cv2.getPerspectiveTransform(corners, quad)
        x, y = np.rint(project(H, grid)).astype(int).T
        valid = (x >= 0) & (y >= 0) & (x < w) & (y < h)
        score = support[y[valid], x[valid]].sum() / len(grid)
        if score > best:
            best, result = score, quad / scale
    return result


def register(samples, times, meta, c):
    corners, _ = template(c)
    if not samples:
        w, y, v, z = c.fallback
        quad = np.array(
            [[(1 - w) / 2, y], [(1 + w) / 2, y], [(1 + v) / 2, z], [(1 - v) / 2, z]]
        )
        samples = [(0, quad * [meta["width"], meta["height"]])]
    t, q = zip(*samples)
    quads = np.array([np.interp(times, t, a) for a in np.array(q).reshape(len(q), 8).T])
    return np.array(
        [
            cv2.getPerspectiveTransform(corners, p)
            for p in quads.T.astype("float32").reshape(-1, 4, 2)
        ]
    )


def pixel_scale(H, c):
    """Interpolate pixels/metre with scanline for the end-camera view."""
    a, b, d, e = project(H, template(c)[0])
    return np.polyfit(
        [a[1], e[1]], [(b[0] - a[0]) / c.width, (d[0] - e[0]) / c.width], 1
    )


def fixed_corners(calibration, meta):
    """Read a static doubles quad in source pixels, in template() order."""
    if calibration.get("camera_static") is not True:
        raise ValueError("--camera requires a static end-camera calibration")
    for key in ("width", "height"):
        if calibration["video"][key] != meta[key]:
            raise ValueError("Calibration resolution differs from video")
    names = ("near_left", "near_right", "far_right", "far_left")
    quad = np.float32([calibration["court_corners_px"][k] for k in names])
    if (quad.shape != (4, 2) or not np.isfinite(quad).all()
            or not cv2.isContourConvex(quad) or cv2.contourArea(quad) < 1
            or quad[0, 0] >= quad[1, 0] or quad[3, 0] >= quad[2, 0]
            or min(quad[:2, 1]) <= max(quad[2:, 1])):
        raise ValueError("Invalid doubles corners for end-camera view")
    return quad
