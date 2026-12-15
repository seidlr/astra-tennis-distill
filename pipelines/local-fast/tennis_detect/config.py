"""Detector settings. Lengths in metres, time in seconds, image fractions as indicated."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    models: Path = Path(__file__).resolve().parents[3] / "models"
    threads: int = 4  # OpenCV and ASR workers
    length: float = 23.77
    width: float = 10.97
    singles: float = 8.23
    service: float = 6.4  # from the net
    # Court registration
    court_period: float = 0.45  # seconds between independent fits
    fit_width: int = 1280  # maximum Hough working width
    line_quantile: float = 87  # brightness percentile, clipped below
    line_limits: tuple = (135, 205)  # 8-bit luma
    hough_step: float = 0.25  # degrees
    votes: float = 0.055  # fractions of frame width
    min_line: float = 0.15  # minimum painted length / image width
    line_gap: float = 0.023  # maximum interrupted length / image width
    flat_slope: float = 0.065  # |dy/dx| for baselines
    side_slopes: tuple = (0.09, 2.0)  # |dx/dy| for sidelines
    line_tol: float = 0.006  # support tolerance as fraction of height
    line_count: int = 8  # strongest distinct lines per family
    grid_samples: int = 60  # per painted segment
    min_depth: float = 0.28  # projected court depth / frame height
    min_span: float = 0.24  # projected far baseline / frame width
    min_support: float = 0.49  # mean fraction of matching painted lines
    fallback: tuple = (
        0.9,
        0.85,
        0.42,
        0.25,
    )  # near width,y and far width,y (normalized)
    # Players
    player_dt: float = 0.2  # output interval
    detect_dt: float = 0.125  # detector cadence
    person_min: float = 0.17  # YOLO confidence
    net_size: int = 640  # pretrained model input
    heights: tuple = (0.64, 3.1)  # apparent human size in local court scale
    person_height: float = 1.75  # expected standing height
    player_x: float = 7.3  # lateral reach of search region
    behind: float = 5.5  # space behind baseline
    track_scale: float = 2.0  # motion prior decay length
    player_smooth: float = 0.08  # Gaussian sigma
    bg_samples: int = 17  # frames for classical temporal median
    bg_width: int = 800  # maximum background width in pixels
    bg_delta: int = 31  # minimum channel difference
    close_size: float = 0.014  # fraction of width for joining body parts
    # Ball
    ball_width: int = 1920  # cap working resolution
    motion: int = 15  # luma change
    ball_luma: int = 128  # minimum luma
    hue: tuple = (17, 51)  # OpenCV yellow to yellow-green
    saturation: int = 38  # minimum 8-bit yellow saturation
    white_luma: int = 194  # low-chroma white ball fallback
    ball_size: tuple = (0.016, 0.21)  # equivalent diameter in local court metres
    stretch: float = 4.5  # maximum bounding-box aspect
    ball_diameter: float = 0.067  # nominal tennis ball
    ball_margin: float = 12.0  # max lateral extent incl. run-off
    ball_top: float = 0.035  # fraction of frame height excluded
    proposals: int = 14  # strongest blobs retained per frame
    max_speed: float = 65.0  # apparent metres/s
    link_error: float = 0.18  # constant velocity prediction tolerance in metres
    gap: float = 0.21  # maximum interpolated gap
    yellow_bonus: float = 4.0  # preference over uncoloured motion
    track_min: float = 0.12  # minimum coherent track duration
    size_weight: float = 0.65  # penalty per log diameter ratio
    link_reward: float = 3.0  # per coherent neighbour
    velocity_weight: float = 2.0  # reward for linear continuation
    min_blob_score: float = 0.1  # reject very weak proposals
    min_displacement: float = 0.018  # metres, reject static speckles
    white_sat: int = 65  # maximum saturation of white
    body_aspect: float = 1.6  # maximum width / height
    body_fill: float = 0.09  # minimum foreground occupancy
    turn_cost: float = 1.8  # log penalty for velocity discontinuity
    colour_prevalence: float = (
        0.55  # require yellow evidence this often before suppressing white clutter
    )
    colour_score: float = 2.0  # minimum yellow-weighted blob score
    pale_radius: float = 0.68  # metres around yellow track for low-chroma infill
    # Audio analysis. Levels are dB relative to local/clip statistics.
    rate: int = 24000
    window: float = 0.030  # STFT window
    hop: float = 0.003
    flux_lag: float = 0.012  # differencing interval
    peak_spacing: float = 0.085  # separate attacks
    peak_percentile: float = 66  # minimum flux
    loud_percentile: float = 96  # reference flux among peaks
    attack_lead: float = 0.036  # preceding level measurement
    attack_db: float = 7.0  # required rise for weaker impacts
    transient: float = 0.045  # search radius for raw onset
    envelope: float = 0.001  # raw waveform energy smoothing
    onset_fraction: float = 0.12  # local peak amplitude above floor
    bands: tuple = (70, 270, 800, 1700, 3500, 9000)  # Hz
    impact_centroid: tuple = (570, 3400)  # Hz
    min_bandwidth: float = 550.0  # Hz, exclude pure tones
    hit_strength: float = 0.46  # fraction of loud peak flux
    bounce_strength: float = 0.048  # minimum fraction of loud peak flux
    bounce_centroid: float = 1800.0  # Hz upper bound for dull impacts
    bounce_tilt: float = 9.0  # low band over treble, dB
    floor_percentile: float = 25  # background levels
    chirp_db: float = 10.0  # treble over background
    chirp_tilt: float = -6.0  # treble vs vocal bands
    chirp_centroid: float = 2100.0  # Hz
    chirp_gap: float = 0.095  # group neighbouring chirps
    chirp_duration: float = 0.024  # minimum chirp
    grunt_window: tuple = (-0.30, 0.43)  # around contact
    grunt_db: float = 12.0  # vocal band lift
    tonal: float = 0.16  # fraction of vocal power at dominant bin
    grunt_gap: float = 0.075  # bridge voice interruptions
    grunt_duration: float = 0.065  # minimum exertion length
    ringdown: float = 0.05  # ignore impact tail
    crowd_window: float = 0.24  # sustained noise filter
    crowd_db: float = 7.0  # broadband lift over floor
    crowd_floor: float = 20.0  # temporal percentile within window
    crowd_flatness: float = 0.16  # high-band spectral flatness
    crowd_duration: float = 0.32  # minimum broadband swell
    crowd_gap: float = 0.12  # bridge brief applause dips
    speech_gap: float = 0.39  # group adjacent syllables
    speech_duration: float = 0.24  # minimum grouped speech
    asr_rate: int = 16000  # Whisper sample rate
    asr_language: str = "en"  # language of local model
    asr_beam: int = 3  # Whisper beam width
    asr_logprob: float = -1.0  # reject unreliable transcript
    reaction_lead: float = 1.0  # maximum backtrack from broadband onset
    asr_margin: float = 0.36  # refine Whisper boundaries to nearby voice activity
    speech_bass: float = 18.0  # dB above low-band floor for voiced speech onset
    murmur_db: float = 5.0  # vocal band lift for crowd build-up
    murmur_duration: float = 0.85  # sustained crowd voice longer than one exertion
    murmur_window: float = 0.09  # smooth brief dips and spikes
    murmur_gap: float = 0.04  # bridge small gaps in crowd bed
    strong_voice: float = 18.0  # dB above background for a voice over crowd
    # Fusion: image-plane speeds normalized with local court pixels/metre.
    contact_before: float = 0.18  # search before sound (propagation/edit offset)
    contact_after: float = 0.075  # search after sound
    velocity_dt: float = 0.08  # secant either side of a possible contact
    hit_gap: float = 0.36  # minimum interval for distinct swings
    reach: float = 2.05  # distance from nominal strike point
    strike_z: float = 1.05  # nominal racket height
    overhead_z: float = 2.05  # overhead contact threshold
    serve_z: float = 2.68  # fallback contact height
    min_z: float = 0.2  # minimum racket clearance
    max_z: float = 3.25  # maximum contact height
    toss_rise: float = 0.55  # metres above contact
    toss_window: float = 2.0  # maximum pre-serve lookback
    timing_weight: float = 0.35  # soft penalty per search radius
    proximity_weight: float = 0.45  # penalty per metre
    turn_scale: float = 3.0  # m/s, robust scale for direction change
    turn_min: float = 0.55  # minimum change m/s
    reversal_bonus: float = 0.55  # prefer sign change in image y velocity
    silent_turn: tuple = (
        4.0,
        1.5,
    )  # near/far m/s for visual-only hits, foreshortened at far end
    silent_departure: float = (
        2.5  # near hit must leave faster than typical rebound, m/s
    )
    side_uncertainty: float = 0.2  # low confidence if centred within this many metres
    silent_reach: float = 1.55  # metres
    bounce_turn: float = 1.7  # m/s change in image vertical speed
    bounce_down: float = 0.55  # minimum downward speed before bounce
    bounce_up: float = 0.5  # maximum downward speed immediately after
    bounce_gap: float = 0.28  # minimum time between ground contacts
    bounce_guard: float = 0.18  # exclude swings
    bounce_clearance: float = 1.0  # minimum distance from player's feet
    bounce_side: float = 1.0  # allow landing this far on wrong side of net
    middle: float = 1.05  # central lane half-width
    cross_shift: float = 1.6  # minimum lateral shift from central position
    right_handed: tuple = (True, True)  # near, far
    sound_guard: float = 0.045  # mask isolated impact-related chirps
    voice_lead: float = 0.09  # sustained voice can start before a swing
    # Reconstruction
    key_dt: float = 0.09  # maximum spacing of flight keyframes
    gravity: float = 9.81  # m/s^2
    track_mix: float = 0.36  # weight of height-corrected observations
    projection_limit: float = 2.5  # reject outliers further from anchor chord (m)
    max_run_speed: float = 18.0  # lateral continuity bound on final bounces, m/s
    run_time: float = 0.48  # max unanchored tail before rest
    chapter_lead: float = 0.4  # include preparation before the stroke
    phase_hits: int = 4  # hits per rally chapter
    zone_width: float = 0.85  # near-line text margin
    position_precision: int = 3  # decimal places, metres

    @classmethod
    def fast(cls, **overrides):
        """--fast profile. See README for measured accuracy impact."""
        import os, json
        settings = json.loads(os.environ.get("TENNIS_FAST", "{}")) or dict(
            court_period=1.8, ball_width=960, detect_dt=0.25
        )
        settings.update(overrides)
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in settings.items()})
