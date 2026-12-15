Created and validated [camera.json](./camera.json).

| Court corner | Pixel coordinates (u, v) |
|---|---:|
| Near-left | (−10.03, 870.60) |
| Near-right | (1908.97, 871.90) |
| Far-right | (1380.06, 256.79) |
| Far-left | (531.06, 256.21) |

The near-left corner was extrapolated just outside the frame.

**Estimated camera**

- Focal length — 3207.88 px
- Position — (0.058, −17.387, 6.128) m
- Height — 6.128 m
- Pitch — 13.519° downward
- Yaw — +0.003°
- Roll — +0.040°
- **Static — Yes**, across all sampled frames.

**Frames viewed**

- Geometry at 0.0 and 0.5 s in 1920×1080.
- Static checks at 9, 18 and 27 s in 960×540.

No computer-vision or frame-extraction code was used. All landmarks were read visually through `video_view`. Only numerical calculations on those readings were used to derive the geometry. JSON parsing passed.