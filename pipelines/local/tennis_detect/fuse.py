"""Associate transient and trajectory candidates, then reconstruct the rally."""

import numpy as np
from .court import project, pixel_scale

NAMES = ("red", "white")


class Rally:
    def __init__(self, times, H, feet, ball, duration, c):
        self.t, self.H, self.feet, self.ball = times, H, feet, ball
        self.duration, self.c = duration, c
        self.inv = np.linalg.inv(H)
        self.scale = np.array([pixel_scale(h, c) for h in H])
        self.ground = np.array([project(h, p) for h, p in zip(self.inv, ball)])
        self.shoes = np.array([project(h, p) for h, p in zip(H, feet)])
        self.ppm = np.maximum(
            1, self.scale[:, 0, None] * self.shoes[:, :, 1] + self.scale[:, 1, None]
        )
        self.offset = (ball[:, None, :] - self.shoes) / self.ppm[:, :, None]
        self.offset[:, :, 1] *= -1
        self.dist = np.linalg.norm(self.offset - [0, c.strike_z], axis=2)
        self.side = self.dist.argmin(axis=1)
        self.nearest = self.dist.min(axis=1)
        prev = np.maximum(
            0, np.searchsorted(times, times - c.velocity_dt, side="right") - 1
        )
        nxt = np.minimum(len(times) - 1, np.searchsorted(times, times + c.velocity_dt))
        scale = np.maximum(1, self.scale[:, 0] * ball[:, 1] + self.scale[:, 1])
        self.before = (ball - ball[prev]) / np.maximum(
            1e-9, (times - times[prev]) * scale
        )[:, None]
        self.after = (ball[nxt] - ball) / np.maximum(
            1e-9, (times[nxt] - times) * scale
        )[:, None]
        self.turn = np.linalg.norm(self.after - self.before, axis=1)
        self.reversal = self.before[:, 1] * self.after[:, 1] < 0

    def hits(self, impulses):
        c, t = self.c, self.t
        # A far-side strike tends to be an image-y minimum, near-side a maximum.
        orientation = (1 - 2 * self.side) * (self.before[:, 1] - self.after[:, 1])
        score = (
            np.log1p(self.turn / c.turn_scale)
            + c.reversal_bonus * self.reversal
            - c.proximity_weight * self.nearest
        )
        plausible = (self.nearest < c.reach) & (self.turn > c.turn_min)
        overhead = self.offset[np.arange(len(t)), self.side, 1] >= c.overhead_z
        supported = plausible & ((orientation > 0) | overhead | self.reversal)
        events = []
        for a in sorted(impulses, key=lambda v: -v["strength"]):
            if a["kind"] != "hit":
                continue
            dt = t - a["t"]
            options = np.flatnonzero(
                supported & (dt >= -c.contact_before) & (dt <= c.contact_after)
            )
            if len(options):
                timing = abs(dt[options]) / c.contact_before
                i = options[np.argmax(score[options] - c.timing_weight * timing)]
            else:
                continue
            if any(abs(t[i] - t[j]) < c.hit_gap for j, _ in events):
                continue
            events.append((i, a))
        # Strong visual reversals can recover muted contacts. With some audio
        # available, only fill a gap between strokes by the same player.
        valid = (
            supported
            & self.reversal
            & (orientation > np.take(c.silent_turn, self.side))
            & ((self.nearest < c.silent_reach) | overhead)
            & ((self.side == 1) | (self.after[:, 1] < -c.silent_departure))
        )
        muted = not events
        for i in sorted(np.flatnonzero(valid), key=lambda j: -score[j]):
            if any(abs(t[i] - t[j]) < c.hit_gap for j, _ in events):
                continue
            if not muted:
                left = max((j for j, _ in events if j < i), default=None)
                right = min((j for j, _ in events if j > i), default=None)
                if (
                    left is None
                    or right is None
                    or self.side[left] != self.side[right]
                    or self.side[left] == self.side[i]
                ):
                    continue
            events.append((i, None))
        return sorted(events, key=lambda e: e[0])

    def bounces(self, hits, impulses):
        c, t = self.c, self.t
        dy = self.before[:, 1] - self.after[:, 1]
        clear = np.linalg.norm(self.ground[:, None, :] - self.feet, axis=2).min(axis=1)
        valid = (
            (dy >= c.bounce_turn)
            & (self.before[:, 1] >= c.bounce_down)
            & (self.after[:, 1] <= c.bounce_up)
            & (clear >= c.bounce_clearance)
            & (abs(self.ground[:, 0]) < c.ball_margin)
        )
        candidates = [a for a in impulses if a["kind"] == "bounce"]
        found = []
        for k, (i, _) in enumerate(hits):
            last = k == len(hits) - 1
            stop = self.duration if last else t[hits[k + 1][0]] - c.bounce_guard
            ids = np.flatnonzero(valid & (t >= t[i] + c.bounce_guard) & (t < stop))
            ranked = []
            for j in ids:
                opposite = (self.ground[j, 1] - c.length / 2) * (1 - 2 * self.side[i])
                if not last and opposite < -c.bounce_side:
                    continue
                sound = min(
                    (
                        a
                        for a in candidates
                        if -c.contact_after <= a["t"] - t[j] <= c.contact_before
                    ),
                    key=lambda a: abs(a["t"] - t[j]),
                    default=None,
                )
                merit = dy[j] + c.turn_scale * int(sound is not None)
                ranked.append((merit, j, sound))
            chosen = []
            for _, j, sound in sorted(ranked, reverse=True):
                if all(abs(t[j] - t[other]) >= c.bounce_gap for other, _ in chosen):
                    chosen.append((j, sound))
                if not last:
                    break
            found.extend(chosen)
        return sorted(found, key=lambda e: e[0])

    def zone(self, x, y):
        c = self.c
        side = "Near" if y < c.length / 2 else "Far"
        lane = "left" if x < 0 else "right"
        depth = min(y, c.length - y)
        if depth < 0:
            area = "beyond the baseline"
        elif abs(x) > c.singles / 2:
            area = "outside the singles line"
        elif depth < c.zone_width:
            area = "near the baseline"
        elif abs(y - c.length / 2) <= c.service:
            area = "service box"
        else:
            area = "backcourt"
        return f"{side} {lane} {area}"

    def serve(self, i):
        c = self.c
        s = self.side[i]
        look = (self.t < self.t[i]) & (self.t >= self.t[i] - c.toss_window)
        high = self.offset[i, s, 1] >= c.overhead_z
        toss = np.any(self.offset[look, s, 1] > self.offset[i, s, 1] + c.toss_rise)
        return bool(high and toss)

    def describe(self, hits, bounces):
        c, t = self.c, self.t
        shots, lands = [], []
        for j, a in bounces:
            x, y = self.ground[j].round(c.position_precision)
            event = dict(
                t=a["t"] if a else t[j],
                visual_t=t[j],
                x=x,
                y=y,
                audible=a is not None,
                position=self.zone(x, y),
            )
            if not a:
                event["confidence"] = "low"
            lands.append(event)
        for k, (i, a) in enumerate(hits):
            side = self.side[i]
            dx, height = self.offset[i, side]
            hand = (
                "Forehand"
                if (dx * (1 - 2 * side) > 0) == c.right_handed[side]
                else "Backhand"
            )
            stop = hits[k + 1][0] if k + 1 < len(hits) else len(t)
            landing = next((j for j, _ in bounces if i < j < stop), None)
            is_serve = k == 0 and self.serve(i)
            if is_serve:
                hand = "Serve"
            elif height >= c.overhead_z:
                hand = "Overhead"
            elif k and not any(hits[k - 1][0] < j < i for j, _ in bounces):
                hand += " volley"
            event = dict(t=a["t"] if a else t[i], visual_t=t[i], player=NAMES[side])
            if (
                not a
                or self.turn[i] < c.turn_scale
                or (
                    not is_serve
                    and (
                        self.nearest[i] > c.silent_reach or abs(dx) < c.side_uncertainty
                    )
                )
            ):
                event["confidence"] = "low"
            if not a:
                event["note"] = "Visual estimate only, no reliable sound onset"
            if landing is not None:
                x, y = self.ground[landing]
                origin = self.feet[i, side, 0]
                if is_serve:
                    hand += " to the " + ("left" if x < 0 else "right") + " service box"
                elif (
                    k == len(hits) - 1
                    and (y - c.length / 2) * (1 - 2 * side) < 0
                    and (abs(x) > c.width / 2 or y < 0 or y > c.length)
                    and self.before[i, 0] * self.after[i, 0] > 0
                ):
                    hand += " deflection"
                    event["confidence"] = "low"
                elif abs(x) <= c.middle:
                    hand += " through the middle"
                elif origin * x < 0 or abs(origin - x) >= c.cross_shift:
                    hand += " crosscourt"
                else:
                    hand += " down the line"
            shots.append(dict(**event, shot=hand))
        return shots, lands

    def lifted(self, i, z):
        """Solve v_ground - v_ball = z * pixels_per_metre(v_ground)."""
        u, v = self.ball[i]
        slope, base = self.scale[i]
        if slope * z >= 1:
            return np.full(2, np.nan)
        return project(self.inv[i], [u, (v + base * z) / (1 - slope * z)])

    def path(self, hits, bounces, shots):
        c, t = self.c, self.t
        segments = []

        def segment(start, end, kind, a, b):
            if end <= start:
                return
            n = 1 if kind == "rest" else int(np.ceil((end - start) / c.key_dt))
            points = []
            for j in range(n + 1):
                u = j / n
                time = start if not j else end if j == n else start + u * (end - start)
                x, y, z = (1 - u) * a + u * b
                if kind != "rest":
                    z += c.gravity * (time - start) * (end - time) / 2
                    i = int(np.argmin(abs(t - time)))
                    observed = self.lifted(i, z)
                    delta = observed - [x, y]
                    if 0 < j < n and np.linalg.norm(delta) < c.projection_limit:
                        x, y = [x, y] + c.track_mix * delta
                points.append(
                    dict(
                        t=time,
                        x=round(x, c.position_precision),
                        y=round(y, c.position_precision),
                        z=round(z, c.position_precision),
                    )
                )
            segments.append({"from": start, "to": end, "kind": kind, "points": points})

        if not hits:
            known = self.ground[np.isfinite(self.ground).all(axis=1)]
            a = np.r_[known[0], 0.0] if len(known) else np.zeros(3)
            segment(0, self.duration, "rest", a, a)
            return segments
        anchors = []
        for (i, _), event in zip(hits, shots):
            side = self.side[i]
            z = np.clip(self.offset[i, side, 1], c.min_z, c.max_z)
            if event["shot"].startswith("Serve"):
                z = c.serve_z
            pos = project(self.inv[i], [self.ball[i, 0], self.shoes[i, side, 1]])
            kind = "deflection" if "deflection" in event["shot"] else "shot"
            anchors.append((i, kind, np.r_[pos, z]))
        for i, _ in bounces:
            anchors.append((i, "rebound", np.r_[self.ground[i], 0.0]))
        anchors.sort(key=lambda item: item[0])
        first, _, a = anchors[0]
        if shots[0]["shot"].startswith("Serve"):
            begin = max(0, t[first] - c.toss_window)
            idx = np.argmin(abs(t - begin))
            side = self.side[first]
            hand = np.r_[self.feet[idx, side], c.person_height]
            segment(0, begin, "rest", hand, hand)
            segment(begin, t[first], "toss", hand, a)
        else:
            segment(0, t[first], "rest", a, a)
        for (i, kind, a), (j, next_kind, b) in zip(anchors, anchors[1:]):
            if kind == "rebound" and next_kind == "rebound":
                kind = "run-off"
            segment(t[i], t[j], kind, a, b)
        i, kind, a = anchors[-1]
        end = min(self.duration, t[i] + c.run_time)
        j = int(np.argmin(abs(t - end)))
        pos = self.ground[j]
        if not np.isfinite(pos).all() or np.linalg.norm(
            pos - a[:2]
        ) > c.max_run_speed * (end - t[i]):
            pos = a[:2]
        final = np.r_[pos, 0.0]
        segment(t[i], end, "run-off" if kind == "rebound" else kind, a, final)
        segment(end, self.duration, "rest", final, final)
        return segments

    def samples(self):
        times = np.r_[np.arange(0, self.duration, self.c.player_dt), self.duration]
        positions = np.array(
            [
                [np.interp(times, self.t, v) for v in side.T]
                for side in self.feet.transpose(1, 0, 2)
            ]
        )
        return [
            dict(
                t=s,
                **{
                    name: positions[j, :, i].round(self.c.position_precision).tolist()
                    for j, name in enumerate(NAMES)
                },
            )
            for i, s in enumerate(times)
        ]

    def chapters(self, shots, path):
        first = "Serve" if shots and shots[0]["shot"].startswith("Serve") else "Rally"
        chapters = [dict(t=0.0, label=first)]
        for k, shot in enumerate(shots):
            if k == 1:
                label = "Return"
            elif k and k == len(shots) - 2:
                label = "Final exchange"
            elif k >= 2 and (k - 2) % self.c.phase_hits == 0 and k < len(shots) - 2:
                label = f"Rally · shot {k + 1}"
            else:
                continue
            start = max(
                shot["visual_t"] - self.c.chapter_lead, shots[k - 1]["visual_t"]
            )
            if start > chapters[-1]["t"]:
                chapters.append(dict(t=start, label=label))
        end = next((p["from"] for p in path if p["kind"] == "run-off"), None)
        if end is None and shots and path[-1]["kind"] == "rest":
            end = path[-1]["from"]
        if end is not None and end > chapters[-1]["t"]:
            chapters.append(dict(t=end, label="Point end"))
        return chapters


def sounds(a, shots, speech, duration, c):
    """Attribute post-impact vocal regions, retaining unassigned speech as fallback."""
    grunts, unused = [], []
    for start, end in a["voices"]:
        nearest = min(shots, key=lambda h: abs(h["t"] - start), default=None)
        # If the voice already sits on a crowd bed, use the stronger vocal attack.
        if nearest and any(s <= start < e for s, e in a["crowd"]):
            start = next(
                (
                    s
                    for s, _ in a.get("strong", [])
                    if start <= s < end
                    and c.grunt_window[0] <= s - nearest["t"] <= c.grunt_window[1]
                ),
                start,
            )
        if (
            nearest
            and c.grunt_window[0] <= start - nearest["t"] <= c.grunt_window[1]
            and end - nearest["t"] >= c.grunt_duration
            and not any(s["t"] <= start < s["end"] for s in speech)
        ):
            if start > nearest["t"] - c.voice_lead:
                start = max(start, nearest["t"] + c.ringdown)
            end = min(end, duration)
            if end - start >= c.grunt_duration:
                grunts.append(
                    dict(t=start, end=end, player=nearest["player"], confidence="low")
                )
        else:
            unused.append((start, end))
    if not speech:
        groups = []
        for start, end in unused:
            if groups and start - groups[-1][1] <= c.speech_gap:
                groups[-1][1] = end
            else:
                groups.append([start, end])
        speech = [
            dict(t=s, end=min(e, duration), text="[Placeholder: possible speech]")
            for s, e in groups
            if e - s >= c.speech_duration and s < duration
        ]
    else:
        for item in speech:
            # Whisper word timestamps can lag voice onset. Look for low harmonics.
            item["t"] = min(
                [item["t"]]
                + [
                    s
                    for s, _ in a.get("bass", [])
                    if item["t"] - c.asr_margin <= s <= item["t"]
                ]
            )
            item["end"] = min(duration, item["end"])
        speech = [s for s in speech if s["t"] < s["end"]]
    crowd = [
        dict(t=s, end=min(e, duration), note="Sustained broadband reaction")
        for s, e in a["crowd"]
        if s < duration
    ]
    squeaks = []
    for start, end in a["chirps"]:
        if start >= duration or any(s["t"] <= start < s["end"] for s in speech + crowd):
            continue
        if any(abs(start - h["t"]) < c.sound_guard for h in shots):
            continue
        squeaks.append(
            dict(t=start, end=min(end, duration), player=None, confidence="low")
        )
    return dict(
        crowd=crowd, commentary=speech, shoe_squeaks=squeaks, player_grunts=grunts
    )


def combine(meta, times, vision, audio, speech, c):
    H, feet, ball, stats = vision
    rally = Rally(times, H, feet, ball, meta["duration"], c)
    hits = rally.hits(audio["impulses"])
    bounces = rally.bounces(hits, audio["impulses"])
    shots, lands = rally.describe(hits, bounces)
    if not stats["court_fits"] or not all(stats["player_detections"]):
        for event in shots + lands:
            event["confidence"] = "low"
    path = rally.path(hits, bounces, shots)
    return dict(
        racket_hits=shots,
        bounces=lands,
        players=rally.samples(),
        ball_path=path,
        chapters=rally.chapters(shots, path),
        **sounds(audio, shots, speech, meta["duration"], c),
    )
