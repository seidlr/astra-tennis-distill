"""Local four-act edit. Run with --proof for a quick check of every composition."""
from bisect import bisect_right
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .music import compose

W, H, FPS = 1920, 1080, 30
OUT = Path("out/recording")
FRAMES = Path("out/v3-frames")
MEDIA = Path("media")
MOVIE = MEDIA / "astra-tennis-distill-explainer.mp4"
BG, WHITE, MUTED, LINE = "#09111f", "#f7f9fc", "#afc1d8", "#33475f"
LIME, BLUE, LILAC, GOLD = "#d0fb61", "#74ccff", "#c9abff", "#ffb96f"
COLORS = (LILAC, BLUE, LIME, GOLD)
CLIP = json.loads(Path("astra/detections.json").read_text())
CAMERA = json.loads(Path("astra/camera/camera.json").read_text())["camera"]
BUILD = json.loads(Path("astra/build-run-stats.json").read_text())
RECUT, OVERVIEW = json.loads(Path("astra/recut-run-stats.json").read_text())["runs"]
VIEWS = json.loads(Path("astra/run-stats.json").read_text())["calls"][1:]
ACTS = [
    ("LABEL", "629.5 s", "Astra’s labelling time", "Astra watched the ball and listened for each impact."),
    ("DISTILL", "2.51 s", "Precise with models", "Astra turned its labels into a local algorithm."),
    ("OPTIMISE", "396×", "faster than Astra’s labelling", "With models, --fast processed the rally in 1.59 s on a MacBook."),
    ("BUILD", "870.3 s", "First build  /  14.5 min", "Astra built the app, the video and the repository."),
]
cv2.setNumThreads(2)


@lru_cache(None)
def font(size, weight):
    if weight == 10:
        return ImageFont.truetype("Menlo.ttc", size)
    return ImageFont.truetype("Avenir Next.ttc", size, index=weight)


def label(im, x, y, value, size, color=WHITE, weight=2, anchor="lm", width=None):
    f = font(size, weight)
    if width:
        while f.getlength(value) > width:
            size -= 1
            f = font(size, weight)
    draw = ImageDraw.Draw(im)
    xy = round(x), round(y)
    box = draw.textbbox(xy, value, font=f, anchor=anchor)
    if size < 24 or box[0] < 0 or box[1] < 0 or box[2] > im.width or box[3] > im.height:
        raise ValueError((value, size, box))
    draw.text(xy, value, font=f, fill=color, anchor=anchor)


def line(im, x, y, x2, y2, col=LINE, w=2):
    ImageDraw.Draw(im).line((x, y, x2, y2), fill=col, width=w)


def dot(im, x, y, r, col):
    ImageDraw.Draw(im).ellipse((x-r, y-r, x+r, y+r), fill=col)


def ease(v):
    return 1 - (1 - max(0, min(1, v))) ** 3


@lru_cache(None)
def take(name):
    frames = json.loads((OUT / (name+".json")).read_text())
    return [f[0] for f in frames], [f[1] for f in frames]


def capture(name, t):
    times, paths = take(name)
    return OUT / paths[max(0, bisect_right(times, t)-1)]


@lru_cache(8)
def plate(filename, rect, width):
    src = cv2.imread(str(filename))
    if rect:
        a, b, c, d = rect
        src = src[b:d, a:c]
    h, w = src.shape[:2]
    src = cv2.resize(src, (width, round(h*width/w)), interpolation=cv2.INTER_LINEAR)
    return Image.fromarray(cv2.cvtColor(src, cv2.COLOR_BGR2RGB))


def header(im, act, progress):
    for i, (name, *_) in enumerate(ACTS):
        x = 84 + 444*i
        active = i+1 == act
        col = COLORS[i] if active else MUTED
        label(im, x, 60, f"0{i+1}", 28, col, 10)
        label(im, x+65, 60, name, 35, col, 0 if active else 2)
        line(im, x, 107, x+420, 107, LINE, 4)
        if active:
            end = x + progress*420
            line(im, x, 107, end, 107, col, 5)
            dot(im, end, 107, 8, col)


def heading(im, title, t):
    label(im, 80, 206+18*(1-ease(t*2)), title, 72, WHITE, 0, width=1755)


def caption(im, message, col):
    line(im, 84, 948, 1836, 948)
    line(im, 84, 948, 215, 948, col, 5)
    label(im, 84, 1009, message, 43, WHITE, 2, width=1748)


def lanes(im, t, x, y, w, start=0, duration=CLIP["video"]["duration"]):
    for i, (key, text, col) in enumerate([("racket_hits", "HITS", LIME), ("bounces", "BOUNCES", BLUE)]):
        row = y+68*i
        label(im, x, row, text, 27, col, 10)
        line(im, x+150, row, x+w, row, LINE, 3)
        for event in CLIP[key]:
            s = event["t"]
            if start <= s <= start+duration:
                px = x+150 + (w-150)*(s-start)/duration
                dot(im, px, row, 10, col if s <= t else "#536785")
    pos = x+150 + (w-150)*(t-start)/duration
    line(im, pos, y-25, pos, y+93, WHITE, 3)


@lru_cache(None)
def announcement():
    return cv2.cvtColor(cv2.imread(str(MEDIA / "openai-release-tennis.png")), cv2.COLOR_BGR2RGB)


def slide1(im, t, n):
    # Keep the screenshot's typography sharp with a single, subpixel transform.
    src = announcement()
    h, w = src.shape[:2]
    scale = (994 + 46*(1-np.cos(np.pi*t/n))/2)/w
    matrix = np.array([[scale, 0, (1040-scale*w)/2], [0, scale, (920-scale*h)/2]])
    zoom = cv2.warpAffine(src, matrix, (1040, 920), flags=cv2.INTER_CUBIC)
    im.paste("black", (0, 0, W, H))
    im.paste(Image.fromarray(zoom), (880, 35))
    label(im, 1400, 994, "From OpenAI's GPT-6.3 Astra announcement", 34, MUTED, 5, "mm")
    label(im, 74, 220, "GPT-6.3 Astra", 104, WHITE, 0)
    for i, text in enumerate(["can listen to audio", "and watch video", "to label a tennis rally…"]):
        label(im, 78, 369+89*i, text, 69, WHITE, 5)
    beat = ease((t-4.5)/.45)
    if beat:
        words = Image.new("RGB", (800, 228))
        label(words, 0, 53, "BUT it can do", 92, LIME, 0)
        label(words, 0, 157, "much more…", 92, LIME, 0)
        im.paste(words, (76, round(709+24*(1-beat))),
                 Image.new("L", words.size, round(255*beat)))


def slide2(im, t, n):
    # Crop around the singles court. Project the recorded estimates with
    # the archived pose. The trail only shows the most recent part of a shot.
    s = 1+t
    index = round(s*CLIP["video"]["fps"])
    s = index/CLIP["video"]["fps"]
    video = slide2.video
    while video.get(cv2.CAP_PROP_POS_FRAMES) <= index:
        ok, frame = video.read()
        if not ok:
            raise RuntimeError("Missing rally frame")
        slide2.last = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    shot = slide2.last.copy()
    for segment in CLIP["ball_path"]:
        if segment["to"] < s-.43 or segment["from"] > s:
            continue
        ts, xyz = zip(*[(p["t"], (p["x"], p["y"], p["z"])) for p in segment["points"]])
        sample = np.linspace(max(ts[0], s-.43), min(ts[-1], s), 30)
        world = np.array([np.interp(sample, ts, axis) for axis in zip(*xyz)]).T
        cam = (world-CAMERA["position_m"]) @ np.array(CAMERA["rotation_world_to_camera"]).T
        xy = CAMERA["principal_point_px"] + CAMERA["focal_length_px"]*cam[:, :2]/cam[:, 2:]
        points = np.rint(xy).astype(np.int32)
        cv2.polylines(shot, [points], False, (208, 251, 97), 5, cv2.LINE_AA)
        if sample[0] == ts[0] and segment["kind"] in ("shot", "rebound"):
            color = (116, 204, 255) if segment["kind"] == "rebound" else (208, 251, 97)
            cv2.circle(shot, points[0], 13, (9, 17, 31), -1, cv2.LINE_AA)
            cv2.circle(shot, points[0], 10, color, -1, cv2.LINE_AA)
        if ts[0] <= s <= ts[-1]:
            cv2.circle(shot, points[-1], 15, (208, 251, 97), 4, cv2.LINE_AA)
    im.paste(Image.fromarray(cv2.resize(shot[:, 300:1620], (990, 810), interpolation=cv2.INTER_AREA)), (930, 0))
    details = ("the rally", "the labels into a local algorithm", "for speed on a MacBook", "the app, video and repo")
    for i, ((name, *_), detail) in enumerate(zip(ACTS, details)):
        enter = ease((t-.5*i)/.35) if i else 1
        if i and not enter:
            continue
        y = 125+249*i+round(25*(1-enter))
        label(im, 73, y, name, 109, COLORS[i], 8)
        label(im, 80, y+99, detail, 47, WHITE, 2, width=800)
        if i < 3:
            line(im, 80, y+164, 847, y+164)
        if enter < 1:
            area = (60, 249*i+36, 903, min(H, y+166))
            im.paste(BG, area, Image.new("L", (843, area[3]-area[1]), round(255*(1-enter))))
    label(im, 977, 869, "ASTRA’S ESTIMATED PATH", 30, LIME, 10)
    label(im, 1844, 869, f"{s:.2f} s", 26, WHITE, 10, "rm")
    lanes(im, s, 977, 943, 866, 1, n)


@lru_cache(None)
def court():
    # Oblique court in metres, drawn at double resolution for fine lines.
    surface = Image.new("RGB", (1700, 1500), BG)
    d = ImageDraw.Draw(surface)
    corners = [project(x, y) for x, y in [(-5.485, 0), (5.485, 0), (5.485, 23.77), (-5.485, 23.77)]]
    d.polygon([(x, y+26) for x, y in corners], "#142944")
    d.polygon(corners, "#184374", "#82b5e9", 5)
    for x in (-4.115, 4.115):
        d.line([project(x, 0), project(x, 23.77)], "#82b5e9", 5)
    for y in (5.485, 18.285):
        d.line([project(-4.115, y), project(4.115, y)], "#82b5e9", 5)
    d.line([project(0, 5.485), project(0, 18.285)], "#82b5e9", 5)
    net = [project(x, 11.885, z) for x, z in [(-5.7, 0), (5.7, 0), (5.7, 1), (-5.7, 1)]]
    d.polygon(net, "#091e37")
    d.line(net[2:], WHITE, 6)
    return surface


def project(x, y, z=0):
    return round(2*(169+21*y+20*x)), round(2*(506-11*y+15*x-39*z))


def chapter(im, t, n, act):
    col = COLORS[act-1]
    title, number, detail, message = ACTS[act-1]
    lift = round(32*(1-ease(t/.45)))
    label(im, 78, 306, title, 116, col, 8)
    label(im, 71, 554+lift, number, 220, WHITE, 0, width=912)
    label(im, 85, 746+lift, detail, 56, col, 2)
    # Each act picks up a different exchange from the recorded trajectory.
    diagram = court().copy()
    d = ImageDraw.Draw(diagram)
    segments = CLIP["ball_path"][1+8*(act-1):9+8*(act-1)]
    start = segments[0]["from"]
    now = start+(segments[-1]["to"]-start)*(.2+.8*t/n)
    for seg in segments:
        pts = [project(p["x"], p["y"], p["z"]) for p in seg["points"]]
        d.line(pts, "#6982a4", 3)
        if now < seg["from"]:
            continue
        times = [p["t"] for p in seg["points"]]
        x, y = (np.interp(now, times, axis) for axis in zip(*pts))
        d.line(pts[:bisect_right(times, now)]+[(x, y)], col, 7)
        if now < seg["to"]:
            d.ellipse((x-25, y-25, x+25, y+25), col, WHITE, 5)
            break
        d.ellipse((x-13, y-13, x+13, y+13), BG, col, 5)
    im.paste(diagram.resize((850, 750), Image.Resampling.LANCZOS), (991, 137))
    label(im, 1836, 866, "ESTIMATED BALL PATH", 28, col, 10, "rm")
    caption(im, message, col)


def rally(im, t, n):
    path = capture("rally", t)
    im.paste(plate(path, (39, 195, 1401, 862), 1610), (155, 133))
    caption(im, "A hit gives the shot a start time. A bounce marks where it lands.", LILAC)


def replay(im, t, n):
    # One horizontal stroke per actual request, in logged order. X is clip time.
    heading(im, "Where Astra replayed the rally", t)
    label(im, 84, 370, "302", 118, LILAC, 0)
    label(im, 86, 477, "video views", 54)
    label(im, 87, 566, "+ 1 metadata call", 38, MUTED)
    palette = [(LILAC, "Audio"), (BLUE, "Frames"), (GOLD, "Both")]
    for i, (color, text) in enumerate(palette):
        y = 690+72*i
        line(im, 90, y, 145, y, color, 8)
        label(im, 172, y, text, 38)
    for pos, text, anchor in [(602, "Start of rally", "lm"), (1836, "28.06 s", "rm")]:
        label(im, pos, 329, text, 34, MUTED, 2, anchor)
    for x in np.linspace(602, 1836, 9):
        line(im, x, 380, x, 876)
    for i, view in enumerate(VIEWS[:round(len(VIEWS)*min(1, t/(n-1)))]):
        x, end = [602+1234*view[k]/CLIP["video"]["duration"] for k in ("start", "end")]
        y = 380+496*i/len(VIEWS)
        kind = view["modalities"]
        color = palette[2 if len(kind)>1 else int("frames" in kind)][0]
        line(im, x, y, max(x+3, end), y, color, 4)
    caption(im, "Each line is a request. We spaced them evenly because the log has no timestamps.", LILAC)


def labelling(im, t, n):
    heading(im, "One rally, labelled in about 10.5 minutes", t)
    for i, (num, text, color) in enumerate([("18", "racket hits", LIME), ("19", "bounces", BLUE),
                                            ("$2.92", "API-equivalent", LILAC)]):
        x = 84+603*i
        label(im, x, 426, num, 141, color, 0)
        label(im, x+4, 557, text, 47)
    lanes(im, min(1, t/4)*CLIP["video"]["duration"], 84, 739, 1745)
    caption(im, "Could a local program find those same hits and bounces?", LILAC)


@lru_cache(None)
def waveform():
    data = subprocess.check_output(["ffmpeg", "-v", "error", "-i", "app/clip.mp4", "-vn",
                                    "-ac", "1", "-ar", "24000", "-f", "f32le", "-"])
    samples = np.abs(np.frombuffer(data, "<f4"))
    peaks = np.array([s.max() for s in np.array_split(samples, 798)])
    im = Image.new("RGB", (1596, 276), BG)
    for i, h in enumerate(np.sqrt(peaks/peaks.max())*134):
        line(im, 2*i, 138-h, 2*i, 138+h, "#79b2de", 1)
    return im


def writing(im, t, n):
    heading(im, "Finding the instant of impact", t)
    label(im, 84, 342, "About 12 min to write the code", 56, BLUE, 0)
    label(im, 1836, 342, "About $4.43 API-equivalent", 50, WHITE, 2, "rm")
    im.paste(waveform(), (234, 440))
    f = min(1, t/(n-1))
    lanes(im, f*CLIP["video"]["duration"], 84, 784, 1745)
    x = 234+1595*f
    line(im, x, 440, x, 760, WHITE, 3)
    caption(im, "Astra used the labels to tune the code to the sound of each impact.", BLUE)


def detector(im, t, n):
    # Keep the timeline full width and identify the state above it.
    if t < 1.25:
        state = "Astra’s reference labels"
        path = capture("rally", 6.95)
    elif t < 4.25:
        state = "Precise is analysing the clip…"
        path = capture("precise", (t-1.25)*take("precise")[0][-1]/3)
    else:
        state = "Precise has rebuilt the timeline"
        path = OUT / "precise-done.jpg"
    heading(im, "From an empty timeline to a full rally", t)
    label(im, 84, 373, state, 56, BLUE, 2)
    im.paste(plate(path, (39, 599, 1401, 865), 1752), (84, 480))
    caption(im, "Precise gets the clip without Astra’s labels. It finds the events locally.", BLUE)


def precise(im, t, n):
    heading(im, "Precise matched every hit and bounce", t)
    label(im, 84, 328, "MACBOOK   /   IN-APP BENCHMARK", 28, MUTED, 10)
    for i, (name, value, timing) in enumerate([
        ("Baseline with models", 13.26, "13.26 s"),
        ("Precise with models", 2.51, "2.51 s"),
        ("Precise with algorithms only", 2.19, "2.19 s"),
    ]):
        y = 421+101*i
        label(im, 84, y, name, 40)
        line(im, 711, y, 1511, y, LINE, 18)
        line(im, 711, y, 711+800*value/13.26*ease((t-i*.12)/1.4), y, MUTED if not i else BLUE, 18)
        label(im, 1836, y, timing, 47, WHITE, 10, "rm")
    line(im, 84, 711, 1836, 711)
    label(im, 84, 815, "18/18 hits", 74, LIME, 0)
    label(im, 680, 815, "19/19 bounces", 74, BLUE, 0)
    label(im, 1836, 816, "vs Astra’s labels (±0.15 s)", 35, WHITE, 5, "rm")
    caption(im, "On this clip, Precise reproduced the baseline output byte for byte.", BLUE)


def stages(im, t, n):
    heading(im, "The MacBook does more work in parallel", t)
    label(im, 84, 347, "YOLO PLAYER DETECTION   /   M4 PRO", 32, MUTED, 10)
    for i, (name, value, ratio) in enumerate([("Before", "21 ms", 1), ("CoreML GPU", "4.5–6 ms", 6/21)]):
        y = 465+i*154
        label(im, 84, y, name, 51)
        line(im, 541, y, 1380, y, LINE, 27)
        line(im, 541, y, 541+839*ratio*ease((t-.18*i)/1.1), y, MUTED if not i else LIME, 27)
        label(im, 1836, y, value, 70, WHITE if not i else LIME, 0, "rm")
    label(im, 1836, 758, "per frame", 40, MUTED, 2, "rm")
    caption(im, "Player detection, audio analysis and court fitting now run in parallel.", LIME)


def race(im, t, n):
    # Magnify the live table's first three columns and preserve the actual times.
    elapsed = np.interp(t, [0, 3, n-2, n], [0, 3, take("race")[0][-1], take("race")[0][-1]])
    im.paste(plate(capture("race", elapsed), (55, 262, 584, 618), 1100), (84, 169))
    label(im, 1251, 267, "THE RACE", 77, LIME, 0)
    label(im, 1254, 401, "Six local runs", 54)
    label(im, 1254, 470, "vs recorded Astra", 54)
    line(im, 1254, 569, 1836, 569)
    label(im, 1254, 656, "Separate timings", 43, MUTED)
    label(im, 1254, 723, "Shared replay clock", 43, MUTED)
    caption(im, "The app timed each detector separately. We speed up the replay after the first results.", LIME)


def sprint(im, t, n):
    heading(im, "Under two seconds on a MacBook", t)
    label(im, 84, 341, "IN-APP BENCHMARK   /   --fast", 30, MUTED, 10)
    label(im, 77, 546, "396×", 201, LIME, 0)
    label(im, 84, 723, "629.5 s ÷ 1.59 s", 49, WHITE, 10)
    label(im, 84, 821, "Astra labelling vs local with models", 38, MUTED)
    line(im, 890, 350, 890, 856)
    for i, (value, mode) in enumerate([("1.59 s", "with YOLO and Whisper"), ("1.48 s", "with algorithms only")]):
        y = 438+252*i
        label(im, 996, y, value, 104, WHITE, 0)
        label(im, 999, y+103, mode, 42, LIME)
    caption(im, "--fast samples fewer court frames and looks for the ball in smaller images.", LIME)


def hybrid(im, t, n):
    heading(im, "Optional step for a fixed camera", t)
    im.paste(plate(Path("astra/camera/overlay.png"), (0, 78, 1920, 1080), 1072), (84, 317))
    label(im, 1216, 364, "62.3 s", 93, LIME, 0)
    label(im, 1216, 481, "$0.44 API-equivalent", 46)
    label(im, 1216, 612, "Ground-plane calibration", 40)
    label(im, 1216, 680, "2 stills and 3 spot checks", 40, MUTED, 5)
    label(im, 1216, 826, "Local fit", 39, "#72f58c")
    label(im, 1490, 826, "Astra fit", 39, "#ff857a")
    caption(im, "Use Astra only to calibrate the court, then pass the corners to --fast.", LIME)


def artifacts(im, t, n):
    heading(im, "Inside the repository", t)
    im.paste(plate(capture("rally", t+1), (43, 242, 565, 537), 1068), (84, 295))
    for i, (path, text) in enumerate([("app/", "Interactive rally review"),
                                      ("pipelines/", "Local detectors"),
                                      ("skills/tennis-detect/", "Instructions for agents"),
                                      ("video/", "Film editor and music")]):
        y = 324+i*161
        label(im, 1220, y, path, 37, GOLD, 10)
        label(im, 1220, y+62, text, 42, WHITE, 2)
        if i < 3:
            line(im, 1220, y+111, 1836, y+111)
    caption(im, "This video was made by Astra too.", GOLD)


def build_stats(im, t, n):
    heading(im, "The first build used mostly cached input", t)
    usage = BUILD["usage"]
    label(im, 80, 420, f'{BUILD["wall_seconds"]:.1f} s', 115, GOLD, 0)
    label(im, 85, 539, f'{BUILD["model_requests"]} model requests', 46)
    label(im, 81, 727, f'${BUILD["cost_usd_api_equivalent"]:.2f}', 99, GOLD, 0)
    label(im, 85, 834, "API-equivalent", 43)
    for i, (key, value) in enumerate([
        ("Input tokens", f'{usage["input_tokens"]/1e6:.2f}M'),
        ("Cached input", f'{usage["cached_input_tokens"]/1e6:.2f}M'),
        ("Output tokens", f'{usage["output_tokens"]/1e3:.1f}k'),
    ]):
        y = 420+i*144
        label(im, 855, y, key, 43, MUTED)
        label(im, 1836, y, value, 61, WHITE, 10, "rm")
        line(im, 855, y+68, 1836, y+68)
    line(im, 855, 846, 1836, 846, LINE, 18)
    line(im, 855, 846, 855+981*ease(t/2)*usage["cached_input_tokens"]/usage["input_tokens"], 846, GOLD, 18)
    caption(im, "Of the 10.26M input tokens, 10.10M came from the cache.", GOLD)


def followups(im, t, n):
    heading(im, "Two more runs before this cut", t)
    for i, (name, run) in enumerate([("Video re-cut", RECUT), ("README overview", OVERVIEW)]):
        x = 84+923*i
        label(im, x, 398, name, 61)
        label(im, x-5, 590+25*(1-ease((t-.2*i)/.5)), f'{run["wall_seconds"]:.1f} s', 144, GOLD, 0)
        label(im, x, 759, f'${run["cost_usd_api_equivalent"]:.2f} API-equivalent', 49, MUTED)
    line(im, 927, 345, 927, 815)
    caption(im, "Astra split the story into four acts, then summarised the results in the README.", GOLD)


def closing(im, t, n):
    label(im, 84, 102, "SIX ASTRA RUNS BEFORE THIS CUT", 36, LILAC, 0)
    label(im, 80, 260, "≈ $17.26", 144, WHITE, 0)
    label(im, 85, 394, "API-equivalent", 50, LILAC)
    for i, (name, price) in enumerate([("Labelling", "2.92"), ("Algorithms", "4.43"),
                                      ("Camera", "0.44"), ("First build", "6.77"),
                                      ("Re-cut", "2.21"), ("README", "0.49")]):
        y = 505+i*69
        label(im, 85, y, name, 39)
        label(im, 863, y, f"${price}", 39, WHITE, 10, "rm")
        if i < 5:
            line(im, 84, y+34, 863, y+34)
    line(im, 950, 75, 950, 879)
    label(im, 1042, 102, "LOCAL PIPELINE   /   --fast", 36, LIME, 0)
    label(im, 1037, 260, "Under 2 s", 144, WHITE, 0)
    label(im, 1042, 394, "per clip on this MacBook", 50, LIME)
    label(im, 1042, 558, "Runs locally for free.", 61, WHITE, 0)
    label(im, 1042, 717, "A ChatGPT subscription", 49)
    label(im, 1042, 785, "covered all six Astra runs.", 49)
    caption(im, "Tuned on one clip. Heights assumed. Mean hit error was 2 ms vs OpenAI’s labels and 14.5 ms vs Astra’s.", LIME)


# Chapter metadata, animated progress and still extraction share one edit list.
INTRO_LENGTH = 8
CHAPTERS = [
    ("Opening", [(slide1, INTRO_LENGTH), (slide2, 6)]),
    ("LABEL", [(chapter, 4), (rally, 5), (replay, 6), (labelling, 5)]),
    ("DISTILL", [(chapter, 4), (writing, 6), (detector, 6), (precise, 8)]),
    ("OPTIMISE", [(chapter, 4), (stages, 5), (sprint, 6), (race, 9), (hybrid, 6)]),
    ("BUILD", [(chapter, 4), (artifacts, 5), (build_stats, 6), (followups, 5)]),
    ("Closing", [(closing, 12)]),
]
DURATIONS = [sum(n for _, n in scenes) for _, scenes in CHAPTERS]
STILLS = {rally: "rally", replay: "labelling", race: "race", hybrid: "camera"}


def encoder():
    meta = FRAMES / "chapters.ffmeta"
    content = ";FFMETADATA1\ntitle=Astra Tennis Distill\n"
    start = 0
    for (name, _), duration in zip(CHAPTERS, DURATIONS):
        content += f"[CHAPTER]\nTIMEBASE=1/1\nSTART={start}\nEND={start+duration}\ntitle={name}\n"
        start += duration
    meta.write_text(content)
    score = FRAMES / "score.wav"
    compose(score, DURATIONS, INTRO_LENGTH)
    return subprocess.Popen([
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
        "-r", str(FPS), "-i", "-", "-i", score, "-i", meta, "-map", "0:v", "-map", "1:a",
        "-map_metadata", "2", "-map_chapters", "2", "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "15", "-maxrate", "4800k", "-bufsize", "8500k", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", FRAMES / MOVIE.name,
    ], stdin=subprocess.PIPE)


def render(proof):
    FRAMES.mkdir(exist_ok=True, parents=True)
    slide2.video = cv2.VideoCapture("app/clip.mp4")
    enc = None if proof else encoder()
    stills = {}
    start = 0
    try:
        for act, (_, scenes) in enumerate(CHAPTERS):
            offset = 0
            for fn, duration in scenes:
                name = ACTS[act-1][0].lower() if fn is chapter else fn.__name__
                print(start, name, flush=True)
                sample = 6 if fn is slide1 else duration/2
                stills[name] = (start+sample, STILLS.get(fn))
                for i in ([int(sample*FPS)] if proof else range(duration*FPS)):
                    t = i/FPS
                    im = Image.new("RGB", (W, H), BG)
                    if 1 <= act <= 4:
                        header(im, act, (offset+t)/DURATIONS[act])
                    if fn is chapter:
                        chapter(im, t, duration, act)
                    else:
                        fn(im, t, duration)
                    if fn is closing and duration-t < .5:
                        im = Image.blend(Image.new("RGB", im.size), im, (duration-t)*2)
                    if proof:
                        im.resize((960, 540)).save(FRAMES / f"proof-{name}.jpg", quality=94)
                    else:
                        enc.stdin.write(im.tobytes())
                start += duration
                offset += duration
    finally:
        slide2.video.release()
        if enc:
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError("Encoder failed")
    if proof:
        return
    movie = FRAMES / MOVIE.name
    if movie.stat().st_size >= 50_000_000:
        raise ValueError("Video exceeds the repository limit")
    movie.replace(MOVIE)
    (MEDIA / "stills").mkdir(exist_ok=True)
    for name, (time, published) in stills.items():
        path = FRAMES / f"{name}.png"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(time), "-i", MOVIE,
                        "-frames:v", "1", path], check=True)
        if published:
            (MEDIA / "stills" / f"{published}.png").write_bytes(path.read_bytes())


if __name__ == "__main__":
    render("--proof" in sys.argv)
