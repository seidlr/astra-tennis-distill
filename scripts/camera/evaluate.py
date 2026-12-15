"""Evaluate Astra's camera.json against the local court fit, and fit ballistic arcs.

Run make camera-check. The recorded calibration lives in astra/camera.
Local debug data and regenerated files stay in out/camera.
No model calls.
"""
import json
from pathlib import Path
import numpy as np, cv2
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
AN = ROOT / "out/camera"
G = 9.81
L, WD, SW, SV = 23.77, 10.97, 8.23, 6.40
NET_Y = L / 2
CORNERS = np.float64([[-WD/2, 0], [WD/2, 0], [WD/2, L], [-WD/2, L]])
CN = ["near_left", "near_right", "far_right", "far_left"]


def proj(M, pts):
    p = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ np.asarray(M, float).T
    return p[:, :2] / p[:, 2:]


def court_lines():
    a, b = WD / 2, SW / 2
    lo, hi = NET_Y - SV, NET_Y + SV
    lines = [((x, 0), (x, L)) for x in (-a, -b, b, a)]
    lines += [((-w, y), (w, y)) for w, y in ((a, 0), (a, L), (b, lo), (b, hi))]
    lines.append(((0, lo), (0, hi)))
    return lines


def template_points(n=60):
    return np.concatenate([np.linspace(u, v, n) for u, v in court_lines()])


def line_mask(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    thr = np.clip(np.percentile(gray, 93), 150, 235)
    return (gray >= thr).astype(np.uint8)


def line_distance(frame, H, exclude_net=True):
    """Distance (px) from projected court-template samples to the nearest bright line pixel."""
    m = line_mask(frame)
    dt = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    pts = proj(H, template_points())
    h, w = m.shape
    ok = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    d = dt[np.rint(pts[ok, 1]).astype(int), np.rint(pts[ok, 0]).astype(int)]
    return dict(n=int(ok.sum()), mean=float(d.mean()), median=float(np.median(d)),
                p90=float(np.percentile(d, 90)), frac_within_3px=float((d <= 3).mean()))


def read_frame(t):
    cap = cv2.VideoCapture(str(ROOT / "app/clip.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * 24)))
    ok, f = cap.read()
    cap.release()
    assert ok
    return f


# ---------------------------------------------------------------- cameras
def camera_from_homography(H, cx=960.0, cy=540.0):
    """Decompose court->image homography assuming principal point (cx,cy), square pixels, no skew."""
    H = np.asarray(H, float)
    best = None
    for f in np.linspace(300, 12000, 40000):
        Ki = np.linalg.inv(np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]))
        a, b = Ki @ H[:, 0], Ki @ H[:, 1]
        r = (a @ b) ** 2 / ((a @ a) * (b @ b)) + ((a @ a - b @ b) / (a @ a + b @ b)) ** 2
        if best is None or r < best[0]:
            best = (r, f)
    # refine
    from scipy.optimize import minimize_scalar
    def cost(f):
        Ki = np.linalg.inv(np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]))
        a, b = Ki @ H[:, 0], Ki @ H[:, 1]
        return (a @ b) ** 2 / ((a @ a) * (b @ b)) + ((a @ a - b @ b) / (a @ a + b @ b)) ** 2
    f = minimize_scalar(cost, bounds=(best[1] - 5, best[1] + 5), method="bounded").x
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    Ki = np.linalg.inv(K)
    h1, h2, h3 = Ki @ H[:, 0], Ki @ H[:, 1], Ki @ H[:, 2]
    lam = 2 / (np.linalg.norm(h1) + np.linalg.norm(h2))
    if h3[2] * lam < 0:  # court in front of camera
        lam = -lam
    r1, r2, t = lam * h1, lam * h2, lam * h3
    r1 /= np.linalg.norm(r1)
    r2 = r2 - r1 * (r1 @ r2); r2 /= np.linalg.norm(r2)
    r3 = np.cross(r1, r2)
    R = np.c_[r1, r2, r3]
    C = -R.T @ t
    return dict(K=K, R=R, C=C, f=f, **angles(R, C))


def angles(R, C):
    # camera forward axis in world coords = R^T [0,0,1]
    fwd = R.T @ np.array([0, 0, 1.0])
    pitch = np.degrees(np.arcsin(-fwd[2]))
    yaw = np.degrees(np.arctan2(fwd[0], fwd[1]))
    right = R.T @ np.array([1.0, 0, 0])
    roll = np.degrees(np.arctan2(-right[2], np.hypot(right[0], right[1])))
    # image roll: angle of world vertical? use camera x axis tilt vs horizon
    horiz_right = np.cross(np.array([0, 0, 1.0]), fwd); horiz_right /= np.linalg.norm(horiz_right)
    down = np.cross(fwd, horiz_right)
    roll = np.degrees(np.arctan2(right @ down, right @ horiz_right))
    return dict(pitch_deg=float(pitch), yaw_deg=float(yaw), roll_deg=float(roll), height_m=float(C[2]))


def P_of(cam):
    return cam["K"] @ np.c_[cam["R"], -cam["R"] @ cam["C"]]


def project3d(P, pts):
    p = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ P.T
    return p[:, :2] / p[:, 2:]


# ---------------------------------------------------------------- arcs
def fit_arc(P, ts, uv, t_hit, t_bounce, z_hit0=2.0):
    """Ballistic arc: ground (x,y) linear in time, z quadratic with g.
    Params: x0,y0 (at hit), vx, vy, z0 (height at hit), vz (vertical speed at hit)."""
    def traj(p, t):
        x0, y0, vx, vy, z0, vz = p
        s = t - t_hit
        return np.c_[x0 + vx * s, y0 + vy * s, z0 + vz * s - 0.5 * G * s * s]
    def res(p):
        return (project3d(P, traj(p, ts)) - uv).ravel()
    T = t_bounce - t_hit
    best = None
    for z0 in (0.3, 1.0, 2.0, 2.7, 3.5):
        for vz in (-5, 0, 5, 12):
            p0 = [0, 11.885, 0, 0, z0, vz]
            # initialise ground positions from ray/ground intersections
            try:
                r = least_squares(res, p0, loss="soft_l1", f_scale=3.0, max_nfev=400)
            except Exception:
                continue
            if best is None or r.cost < best.cost:
                best = r
    p = best.x
    s = np.linspace(0, T, 400)
    Z = traj(p, t_hit + s)
    rms = float(np.sqrt(np.mean(res(p) ** 2)))
    # net crossing
    net = None
    yn = Z[:, 1]
    cross = np.where(np.diff(np.sign(yn - NET_Y)) != 0)[0]
    if len(cross):
        i = cross[0]
        a = (NET_Y - yn[i]) / (yn[i + 1] - yn[i])
        net = float(Z[i, 2] + a * (Z[i + 1, 2] - Z[i, 2]))
    return dict(params=p.tolist(), rms_px=rms, peak_m=float(Z[:, 2].max()),
                z_hit_m=float(Z[0, 2]), z_bounce_m=float(Z[-1, 2]),
                net_height_m=net, ground_start=Z[0, :2].tolist(), ground_end=Z[-1, :2].tolist(),
                flight_s=float(T), n_obs=int(len(ts)))


def main():
    out = {}
    cam_a = json.load(open(ROOT / "astra/camera/camera.json"))
    g = np.load(AN / "debug/geometry.npz")
    times, Hl, ball = g["times"], g["H"], g["ball"]
    det = json.load(open(AN / "local-detections.json"))

    # local reference homography: median over frames of the projected corners -> refit
    Qc = np.array([proj(h, CORNERS) for h in Hl])
    Qmed = np.median(Qc, axis=0)
    H_local = cv2.getPerspectiveTransform(CORNERS.astype(np.float32), Qmed.astype(np.float32)).astype(float)
    H_local /= H_local[2, 2]
    out["local_corners_px"] = dict(zip(CN, np.round(Qmed, 1).tolist()))
    out["local_corner_frame_std_px"] = np.round(Qc.std(0), 2).tolist()

    Ha = np.asarray(cam_a["homography_court_to_image"], float)
    Ha = Ha / Ha[2, 2]
    Qa_from_H = proj(Ha, CORNERS)
    Qa = np.array([cam_a["court_corners_px"][k] for k in CN], float)
    out["astra_corners_px"] = dict(zip(CN, np.round(Qa, 1).tolist()))
    out["astra_corners_from_its_homography_px"] = dict(zip(CN, np.round(Qa_from_H, 1).tolist()))
    out["astra_corner_vs_own_H_px"] = np.round(np.linalg.norm(Qa - Qa_from_H, axis=1), 2).tolist()
    err = np.linalg.norm(Qa - Qmed, axis=1)
    out["corner_error_astra_vs_local_px"] = dict(zip(CN, np.round(err, 2).tolist()))
    out["corner_error_mean_px"] = float(err.mean())
    errH = np.linalg.norm(Qa_from_H - Qmed, axis=1)
    out["corner_error_astraH_vs_local_px"] = dict(zip(CN, np.round(errH, 2).tolist()))
    # homography disagreement over the template
    tp = template_points()
    dh = np.linalg.norm(proj(Ha, tp) - proj(H_local, tp), axis=1)
    out["template_disagreement_astraH_vs_local_px"] = dict(mean=float(dh.mean()), median=float(np.median(dh)), max=float(dh.max()))

    frames = {t: read_frame(t) for t in (0.5, 10.0, 20.0)}
    out["line_distance_px"] = {}
    for t, fr in frames.items():
        i = int(np.argmin(abs(times - t)))
        out["line_distance_px"][str(t)] = dict(astra_H=line_distance(fr, Ha),
                                                astra_corners=line_distance(fr, cv2.getPerspectiveTransform(CORNERS.astype(np.float32), Qa.astype(np.float32))),
                                                local_frame_H=line_distance(fr, Hl[i]),
                                                local_median_H=line_distance(fr, H_local))

    # cameras
    cams = {}
    cl = camera_from_homography(H_local)
    cams["local"] = cl
    ca = cam_a["camera"]
    f = float(ca["focal_length_px"]); cx, cy = ca.get("principal_point_px", [960, 540])
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    C = np.asarray(ca["position_m"], float)
    if "rotation_world_to_camera" in ca:
        R = np.asarray(ca["rotation_world_to_camera"], float)
    else:
        R = None
    cams["astra"] = dict(K=K, R=R, C=C, f=f)
    # consistency: does Astra's camera reproduce its homography?
    Pa = P_of(cams["astra"]) if R is not None else None
    if Pa is not None:
        Ha_cam = Pa[:, [0, 1, 3]]
        Ha_cam /= Ha_cam[2, 2]
        dcam = np.linalg.norm(proj(Ha_cam, tp) - proj(Ha, tp), axis=1)
        out["astra_camera_vs_astra_homography_px"] = dict(mean=float(dcam.mean()), max=float(dcam.max()))
        Ha_cam_corners = proj(Ha_cam, CORNERS)
        out["astra_camera_ground_corners_px"] = np.round(Ha_cam_corners, 1).tolist()
    # camera derived from Astra's own homography (independent of its stated camera)
    cams["astra_H_decomp"] = camera_from_homography(Ha)
    out["cameras"] = {k: dict(f_px=float(v["f"]), position_m=np.round(v["C"], 2).tolist(),
                              **{a: round(float(b), 2) for a, b in angles(v["R"], v["C"]).items()})
                      for k, v in cams.items() if v["R"] is not None}
    out["astra_stated_angles"] = {k: ca.get(k) for k in ("focal_length_px", "pitch_deg", "yaw_deg", "roll_deg")}

    # sanity: project net top / known heights
    # arcs
    hits = det["racket_hits"]; bounces = det["bounces"]
    ok = np.isfinite(ball[:, 0])
    arcs = {}
    for cname, cam in cams.items():
        if cam["R"] is None:
            continue
        P = P_of(cam)
        rows = []
        for k, h in enumerate(hits):
            th = h["visual_t"]
            nb = [b for b in bounces if b["visual_t"] > th + 0.05]
            if not nb:
                continue
            tb = nb[0]["visual_t"]
            sel = ok & (times >= th - 0.01) & (times <= tb + 0.01)
            if sel.sum() < 4:
                continue
            r = fit_arc(P, times[sel], ball[sel], th, tb)
            r.update(shot=k + 1, player=h["player"], label=h["shot"], t_hit=th, t_bounce=tb,
                     bounce_xy=[nb[0]["x"], nb[0]["y"]])
            rows.append(r)
        arcs[cname] = rows
    out["arcs"] = arcs
    json.dump(out, open(AN / "evaluation.json", "w"), indent=1, default=float)

    # overlay
    fr = frames[0.5].copy()
    def draw(H, col, thick=2):
        for (u, v) in court_lines():
            pts = proj(H, np.linspace(u, v, 50))
            cv2.polylines(fr, [np.rint(pts).astype(np.int32)], False, col, thick, cv2.LINE_AA)
    draw(H_local, (0, 255, 0), 2)
    draw(Ha, (0, 0, 255), 2)
    for q, col in ((Qmed, (0, 255, 0)), (Qa, (0, 0, 255))):
        for p in q:
            cv2.circle(fr, tuple(np.rint(p).astype(int)), 7, col, 2, cv2.LINE_AA)
    cv2.putText(fr, "green = local court fit (median), red = Astra homography", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.imwrite(str(AN / "overlay.png"), fr)
    print(json.dumps({k: v for k, v in out.items() if k != "arcs"}, indent=1, default=float))
    for cname, rows in arcs.items():
        print("==", cname)
        for r in rows:
            net = r["net_height_m"]
            print(f"#{r['shot']:2d} {r['player']:5s} {r['label'][:32]:32s} T={r['flight_s']:.2f}s n={r['n_obs']:2d} "
                  f"peak={r['peak_m']:.2f} z_hit={r['z_hit_m']:.2f} z_bnc={r['z_bounce_m']:.2f} "
                  f"net={'-' if net is None else f'{net:.2f}'} rms={r['rms_px']:.1f}px "
                  f"end=({r['ground_end'][0]:.1f},{r['ground_end'][1]:.1f}) bnc=({r['bounce_xy'][0]:.1f},{r['bounce_xy'][1]:.1f})")


if __name__ == "__main__":
    main()
