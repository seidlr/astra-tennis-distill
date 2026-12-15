"""Ballistic arc fits per shot (hit -> next bounce) from the local pixel ball track and a camera.

Model: ground (x, y) linear in time; z(t) = z0 + vz*s - g s^2/2 with z = 0 at the bounce
(vz fixed by z0 and the flight time). Unknowns: x_hit, y_hit, x_bounce, y_bounce, z0.
Drag is ignored. Observations: local ball-track pixels strictly between hit and bounce frames.
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

AN = Path(__file__).resolve().parents[2] / "out/camera"
G = 9.81
NET_Y = 23.77 / 2


def project3d(P, pts):
    p = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ P.T
    return p[:, :2] / p[:, 2:]


def traj(p, t, th, tb):
    xh, yh, xb, yb, z0 = p
    T = tb - th
    s = np.asarray(t) - th
    u = s / T
    vz = 0.5 * G * T - z0 / T
    return np.c_[xh + (xb - xh) * u, yh + (yb - yh) * u, z0 + vz * s - 0.5 * G * s * s]


def fit(P, ts, uv, th, tb, guess):
    def res(p):
        return (project3d(P, traj(p, ts, th, tb)) - uv).ravel()
    best = None
    for z0 in (0.2, 0.8, 1.2, 2.0, 2.7, 3.2):
        p0 = [*guess, z0]
        r = least_squares(res, p0, bounds=([-15, -8, -15, -8, 0.0], [15, 32, 15, 32, 4.5]),
                          loss="soft_l1", f_scale=2.0)
        if best is None or r.cost < best.cost:
            best = r
    p = best.x
    # uncertainty of z0 from the Jacobian (linearised, 1-sigma)
    J = best.jac
    try:
        cov = np.linalg.inv(J.T @ J) * max(best.cost * 2 / max(1, len(best.fun) - 5), 1e-6)
        sd = float(np.sqrt(cov[4, 4]))
    except np.linalg.LinAlgError:
        sd = float("nan")
    T = tb - th
    ss = np.linspace(0, T, 600)
    Z = traj(p, th + ss, th, tb)
    net = None
    yn = Z[:, 1]
    cr = np.where(np.diff(np.sign(yn - NET_Y)) != 0)[0]
    if len(cr):
        i = cr[0]
        a = (NET_Y - yn[i]) / (yn[i + 1] - yn[i])
        net = float(Z[i, 2] + a * (Z[i + 1, 2] - Z[i, 2]))
    # apex time
    vz = 0.5 * G * T - p[4] / T
    return dict(params=[float(v) for v in p], z0_sd=sd, rms_px=float(np.sqrt(np.mean(res(p) ** 2))),
                z_hit_m=float(p[4]), peak_m=float(Z[:, 2].max()), apex_after_hit_s=float(np.clip(vz / G, 0, T)),
                net_height_m=net, hit_xy=[float(p[0]), float(p[1])], bounce_xy_fit=[float(p[2]), float(p[3])],
                flight_s=float(T), n_obs=int(len(ts)),
                speed_kmh=float(np.hypot(p[2] - p[0], p[3] - p[1]) / T * 3.6))


def run(cams, P_of):
    g = np.load(AN / "debug/geometry.npz")
    times, ball = g["times"], g["ball"]
    det = json.load(open(AN / "local-detections.json"))
    hits, bounces = det["racket_hits"], det["bounces"]
    ok = np.isfinite(ball[:, 0])
    # local modelled path for reference (assumed heights)
    lp = [(q["t"], q["z"]) for s in det["ball_path"] for q in s["points"]]
    out = {}
    for cname, cam in cams.items():
        P = P_of(cam)
        rows = []
        for k, h in enumerate(hits):
            th = h["visual_t"]
            nb = [b for b in bounces if b["visual_t"] > th + 0.05]
            if not nb:
                continue
            b = nb[0]; tb = b["visual_t"]
            sel = ok & (times > th + 0.02) & (times < tb - 0.02)
            if sel.sum() < 4:
                continue
            prev = [x for x in bounces if x["visual_t"] < th]
            if k == 0 or not prev:
                guess = [h and 1.7, -0.3, b["x"], b["y"]]
            else:
                guess = [prev[-1]["x"], prev[-1]["y"], b["x"], b["y"]]
            r = fit(P, times[sel], ball[sel], th, tb, guess)
            zs = [z for (t, z) in lp if th - 1e-3 <= t <= tb + 1e-3]
            r.update(shot=k + 1, player=h["player"], label=h["shot"], t_hit=th, t_bounce=tb,
                     bounce_xy_local=[b["x"], b["y"]], local_model_peak_m=max(zs) if zs else None)
            rows.append(r)
        out[cname] = rows
    return out
