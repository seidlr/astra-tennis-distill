# detections.json schema

This document describes ONLY the structure of the detections.json file consumed by a tennis-rally replay web app. It contains no detections for the video. The example fragments below are made up and use t: 0.0 placeholders.

Write the file as /tmp/astra-rerun/detections.json with the name of the video in this folder ("clip.mp4") as video.file.

## Top level (JSON object)

| key | type | meaning |
|---|---|---|
| video | object | video metadata |
| method | string | short description of how the events were detected |
| timing | string | short note explaining the time convention used (what t and visual_t mean) |
| court | object | court dimensions and coordinate convention |
| racket_hits | array of objects | racket-hit events (point events) |
| bounces | array of objects | ball-bounce events (point events) |
| shoe_squeaks | array of objects | shoe-squeak events (drawn as dots, or as bars if they last >= 0.2 s) |
| player_grunts | array of objects | player-grunt events (drawn as dots, or as bars if they last >= 0.2 s) |
| crowd | array of objects | crowd-reaction ranges (bars) |
| commentary | array of objects | spoken commentary / voice-over ranges (bars) |
| chapters | array of objects | "Jump to" chapter list |
| ball_path | array of objects | estimated 3D ball path, split into segments |
| players_note | string | short note about the player position estimates |
| players | array of objects | sampled positions of both players over time |

All times are numbers in SECONDS from the start of the clip. All positions are numbers in METRES in court coordinates.

Timeline lanes: racket_hits, bounces, shoe_squeaks, player_grunts, crowd and commentary each get one lane. An event is drawn as a BAR (range) when it has an "end" and end - t >= 0.2 s; otherwise it is drawn as a DOT (point). racket_hits and bounces are point events (no end). crowd and commentary are ranges (always give end). shoe_squeaks and player_grunts should give end (use the same value as t if instantaneous).

## video (object)
- file: string, the video file name ("clip.mp4")
- duration: number, clip duration in seconds
- width: integer, pixels
- height: integer, pixels
- fps: number, frames per second

## court (object)
- length: number, court length in metres (23.77 for a standard court)
- width: number, doubles width in metres (10.97)
- singlesWidth: number, singles width in metres (8.23)
- serviceDistance: number, distance from the net to each service line in metres (6.4)
- note: string, documents the coordinate convention.
Required convention (the app's court drawing assumes it): origin at the CENTRE of the NEAR baseline; x increases to screen right (negative = left); y increases toward the FAR baseline (0 = near baseline, 11.885 = net, 23.77 = far baseline); z up from the surface. "Left"/"right" follow the original camera. Positions outside the lines (run-off) are allowed.

## racket_hits (array)
Each element:
- t: number, seconds, estimated sound onset of the hit
- visual_t: number, seconds, estimated frame time of the racket contact (used for the ball path)
- player: string, "red" = the near player in red, "white" = the far player in white
- shot: string, short description including shot type and direction where you can tell (e.g. serve / forehand / backhand / volley / overhead, and crosscourt / down the line / to the left or right box)
- confidence: optional string, "low" if uncertain (shown as "Uncertain" in the tooltip); omit otherwise
- note: optional string, extra remark
Example (fake): {"t": 0.0, "visual_t": 0.0, "player": "red", "shot": "Flat serve to the left box"}

## bounces (array)
Each element:
- t: number, seconds, estimated sound onset of the bounce, or the visible bounce time if audible is false
- visual_t: number, seconds, estimated frame time the ball touches the court
- x: number, metres, court x of the bounce
- y: number, metres, court y of the bounce
- position: string, short description of where it landed (e.g. "far left service box, near the service line")
- audible: boolean, true if the bounce was heard, false if it was only seen
- confidence: optional string "low"
- note: optional string
Example (fake): {"t": 0.0, "visual_t": 0.0, "x": 0.0, "y": 0.0, "position": "Near right service box", "audible": true}

## shoe_squeaks (array)
Each element:
- t: number, seconds, start of the squeak
- end: number, seconds, end of the squeak (grouped chirps may be one entry)
- player: string "red" | "white", or null if unclear
- confidence: optional string "low"
Example (fake): {"t": 0.0, "end": 0.0, "player": "white"}

## player_grunts (array)
Each element:
- t: number, seconds, start of the grunt
- end: number, seconds, end of the grunt
- player: string "red" | "white", or null if unclear
- confidence: optional string "low"
Example (fake): {"t": 0.0, "end": 0.0, "player": "red"}

## crowd (array)
Each element:
- t: number, seconds, start of the crowd reaction
- end: number, seconds, end
- note: optional string, description
Example (fake): {"t": 0.0, "end": 0.0, "note": "Applause"}

## commentary (array)
Each element:
- t: number, seconds, start of the speech
- end: number, seconds, end of the speech
- text: string, the words heard
Example (fake): {"t": 0.0, "end": 0.0, "text": "Example words"}

## chapters (array)
Each element:
- t: number, seconds, chapter start (the first chapter should start at 0)
- label: string, short label (e.g. the serve, a return, the final exchange)
Example (fake): {"t": 0.0, "label": "The serve"}

## ball_path (array of segments, in time order, covering the clip from 0 to duration)
Each segment:
- from: number, seconds, segment start
- to: number, seconds, segment end (should equal the next segment's from)
- kind: string, one of "toss" (serve toss), "shot" (flight from a racket hit to the next bounce), "rebound" (flight from a bounce to the next hit), "deflection" (short flight after an unintended contact such as a racket or body touching the ball at the end of the point), "run-off" (ball travelling after the point is over), "rest" (ball stationary / point finished).
  The app looks for the first segment with kind "deflection" to open up the run-off view at the end of the point; include one only if such a contact happens. It treats kind "shot" segments as flights and skips kind "rest" segments when drawing trails.
- points: array of keyframes, in time order, at least 2, spanning from "from" to "to". The app linearly interpolates between them.
  Each keyframe: {"t": number seconds, "x": number metres, "y": number metres, "z": number metres height above the court}
Example (fake): {"from": 0.0, "to": 0.0, "kind": "toss", "points": [{"t": 0.0, "x": 0.0, "y": 0.0, "z": 0.0}, {"t": 0.0, "x": 0.0, "y": 0.0, "z": 0.0}]}

## players (array of samples, in time order, covering 0 to duration)
Each element:
- t: number, seconds
- red: [x, y], two numbers in metres, position of the near (red) player on the court
- white: [x, y], two numbers in metres, position of the far (white) player
The app linearly interpolates between samples, so space the samples closely enough to follow the movement.
Example (fake): {"t": 0.0, "red": [0.0, 0.0], "white": [0.0, 0.0]}

## Other app expectations
- Every event array must exist (use [] if nothing was detected).
- Sort each array by t.
- The tooltip shows shot (hits), position (bounces), text (commentary), the player ("Near player"/"Far player"), "Visual estimate only" when audible is false, and "Uncertain" when confidence is "low".
