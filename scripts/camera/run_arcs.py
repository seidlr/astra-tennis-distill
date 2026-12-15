import json
import numpy as np
import evaluate as E
import arcs

cam_a = json.load(open(E.ROOT / "astra/camera/camera.json"))
g = np.load(E.AN / "debug/geometry.npz")
Hl = g["H"]
Qc = np.array([E.proj(h, E.CORNERS) for h in Hl]); Qmed = np.median(Qc, axis=0)
import cv2
H_local = cv2.getPerspectiveTransform(E.CORNERS.astype(np.float32), Qmed.astype(np.float32)).astype(float)
ca = cam_a["camera"]
f = ca["focal_length_px"]; cx, cy = ca["principal_point_px"]
cams = {
    "astra": dict(K=np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]), R=np.asarray(ca["rotation_world_to_camera"]), C=np.asarray(ca["position_m"])),
    "local": E.camera_from_homography(H_local),
}
res = arcs.run(cams, E.P_of)
ev = json.load(open(E.AN / "evaluation.json"))
ev["arcs_bounce_constrained"] = res
json.dump(ev, open(E.AN / "evaluation.json", "w"), indent=1, default=float)
for cname, rows in res.items():
    print("==", cname)
    for r in rows:
        nh = r["net_height_m"]
        print(f"#{r['shot']:2d} {r['player']:5s} {r['label'][:30]:30s} T={r['flight_s']:.2f}s n={r['n_obs']:2d} "
              f"z_hit={r['z_hit_m']:.2f}±{r['z0_sd']:.2f} peak={r['peak_m']:.2f} net={'-' if nh is None else f'{nh:.2f}'} "
              f"rms={r['rms_px']:.1f}px v={r['speed_kmh']:.0f}km/h hit=({r['hit_xy'][0]:.1f},{r['hit_xy'][1]:.1f}) "
              f"bnc_fit=({r['bounce_xy_fit'][0]:.1f},{r['bounce_xy_fit'][1]:.1f}) bnc_local=({r['bounce_xy_local'][0]:.1f},{r['bounce_xy_local'][1]:.1f}) "
              f"localmodel_peak={r['local_model_peak_m']:.2f}")
