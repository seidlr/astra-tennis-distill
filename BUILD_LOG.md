# Build notebook

## Source inventory

I worked from the supplied read-only inputs. SHA-256 matched across all
three source clips and between the original dev references and the recorded
labels. I retained one clip, one recorded reference and a shared models
directory. The historical prompts are archival evidence, including their
original paths. I omitted prior generated outputs, caches and logs.

I pinned the tiny.en checksum from the supplied weights and downloaded
the file from Systran to exercise the installer. The hash matched. Git
initialization needed local metadata write permission in this sandbox.

## Local runner and projection

The first shared-path edit stopped at pipelines/ and silently selected
the motion fallback. I fixed the path and made the app runner reject
missing or failed model runs. I reproduced agreement with the archived
reference via eval_dev.py, added streamed stages and checked the optimized
precise file against the supplied baseline. A stale tools.eval_dev import
broke the first test run. After correction, all 21 tests passed, including
real CLI comparisons with and without models and a fixed-camera geometry
check. The fixed option takes the corner quad and uses the existing ITF
registration code. It bypasses Hough fitting and reports that in the output.

Setup ran twice successfully. The public npm registry refused connections,
including the retry. I used Python Playwright from the project venv instead.
Chrome required permission to launch outside the sandbox with a fresh
profile in the project. CoreML reported a denied OS cache write in the
sandbox. I set CFFIXED_USER_HOME inside the project for the wrapper.
An early sandbox make bench measured 16.02 / 8.68 / 6.52 / 2.36 / 3.63 /
1.49 s in benchmark order. Both byte comparisons passed. See below for
the separate in-app measurements. The live rerun script was never invoked.

## Browser and skill

I ran every command in the skill, including the camera example, the bare
make app target, and a schema check. I also ran make detect, checked
the HTTP file allowlist, and verified rejection of an unapproved origin
and the nonexistent Astra endpoint. The first browser test's polling
helper conflicted with the app content security policy. I changed the
test helper and kept the policy. Chrome then completed recorded playback,
all six buttons and a fresh serial race without console errors. I reviewed
the desktop, phone, trace and score screenshots. The first successful
button pass measured 13.44 / 8.01 / 2.55 / 2.25 / 1.70 / 1.41 s in
benchmark order. I fixed the replay note link formatting and stabilized
column widths for the film.

I compared precise and --fast JSON fields on the model runs. Acoustic hit
and bounce t values, shot strings, hitter IDs and sound lanes matched.
Four hit visual_t values changed, as did player positions, bounce geometry,
some confidence flags, path points and chapter times. I narrow the supplied
summary accordingly. The full precise comparison remains byte-for-byte.

## Camera reproduction

I adapted the supplied evaluation scripts to read the tracked clip and
write only to out/camera/. The new make camera-check regenerated a
byte-identical overlay and every regenerated evaluation field matched.
The two archived sections arcs_anchored and arcs_physics_anchored have no
generator in the supplied sources. I kept the complete original JSON
and documented the partial regeneration. The fixed-corner flag uses
neither of those curve fits.

## Film and release checks

I used project-local Python Playwright and installed Chrome for real frame
capture. Pillow and OpenCV composed the graphics, FFmpeg encoded H.264
and AAC, and a local synthesizer made the music. I chose captions and
music without voiceover. The time-lapse interpolates usage and spaces the
ordered calls evenly, since only the total runtime was logged. The film
holds completed states, shortens the time-lapse and skips the serial
waiting period before the shared race replay.

I moved the perspective panel after a preview exposed overlapping text.
The make video run then recorded 2.89 s precise and 1.68 s --fast with
models. Its separate serial race measured 13.06 / 8.16 / 2.70 / 2.30 /
1.90 / 1.49 s in benchmark order. I spotted a cropped final timeline
lane in a short lead-in shot, replaced that shot using the full rally
capture and re-ran the compositor on those same recordings. I inspected
frames from the encoded file before and after correction, at 2.5, 10,
18, 28, 37, 40.4, 42, 45, 49, 52, 61, 70, 77, 85, 91, 95, 102,
110, 118 and 128 s. The final file decoded without errors. ffprobe
reported 131 s, 1920 × 1080 at 30 fps, 3,930 frames and 7,482,048 bytes.
The final make test pass succeeded. No publication or model API calls.

## Four-act re-cut

I reused the existing Chrome captures for the rally, labelling replay,
Precise run and race. The opening projects the recorded ball estimates
through the saved camera pose. Each act follows a different exchange on
an animated court. The same edit list controls the chapter bar, MP4
markers, synthesized score and still extraction.

The benchmark cards use the supplied re-cut measurements. The race is a
separate recording with its original clock and results. For example,
the recorded race shows 1.90 s for `--fast` with models. The 396×
comparison uses 629.5 s divided by the supplied 1.59 s benchmark.
The closing estimate covers the four named runs. Re-cut usage is pending
in the README.

I ran the proof and full compositor locally, then inspected decoded PNGs
from all 19 scenes, including the opening, all four titles, mid-act shots
and closing. I also checked the timeline before, during and after the
local run, and the final race standings. FFmpeg decoded the complete
picture and soundtrack without errors. FFprobe reported 142 s, 4,260
H.264 frames at 1920 × 1080 and 30 fps, 48 kHz AAC audio and 8,816,354
bytes. The six chapter starts were 0, 8, 36, 70, 110 and 130 s. No server
was needed. I made no model API calls and kept the media private.

## Orchestrator notes (re-cut)

- The re-cut run (307.9 s, 31 requests, $2.21 API-equivalent) and a README follow-up run (55.5 s, 7 requests, $0.49) were made by Astra; stats in astra/recut-run-stats.json.
- Codex's auto-review blocked Astra from committing to main, so the orchestrator committed and pushed the working tree.
- The orchestrator added the "Where this started" section and the screenshot of OpenAI's announcement (media/openai-release-tennis.png) and filled the cost rows.

## V3 · Two-minute explainer

I opened with a slow zoom on the credited announcement screenshot, then
projected Astra’s estimated ball path and contacts over the rally. The
four words enter on musical beats. Each act leads with its key number.
The Label chart draws the actual time ranges of the 302 video views,
spaced evenly in request order because the log lacks per-call timestamps.
I reused the local app captures and enlarged the race standings. The
race has its own timings. The 396× comparison uses the in-app benchmark
of 1.59 s with models against 629.5 s for Astra.

The closing estimate of about $17.26 API-equivalent covers six runs
through the README overview. It excludes this cut. The V3_RUN row stays
pending for the orchestrator.

I ran the proof and full render locally. I replaced the small toolbar
with larger status text and cropped the duplicate camera legend. I
inspected frames decoded from the finished MP4 for all 20 scenes and
nine more points, including each act midpoint, the announcement before
the second line, the refilled timeline and the race finish. The PNGs
are in out/v3-frames/. I checked the chapter bar and titles for British
spelling and matched the README to all six embedded chapter starts
(0, 14, 34, 58, 88 and 108 seconds).

FFprobe reported 120 s, 3,600 H.264 frames at 1920 × 1080 and 30 fps,
48 kHz AAC audio and 12,743,626 bytes. FFmpeg decoded both streams
through the end without errors. No server or model API was used. All
media stayed private.

- Video v3 was made by Astra (247.3 s, 32 requests, $2.03 API-equivalent); the orchestrator committed it and filled the cost row. All seven Astra runs total about $19.29 API-equivalent.
