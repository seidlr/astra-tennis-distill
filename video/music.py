"""Synthesize a mallet score with chapter cues and a faster race rhythm."""
import wave

import numpy as np


def compose(path, durations, intro_length):
    rate = 48000
    rng = np.random.default_rng(12)
    out = np.zeros(rate*sum(durations))
    opening, label, distill, optimise, build, closing = np.cumsum([0, *durations[:-1]])

    def hit(start, midi, volume, length, damp, noise=0):
        offset = int(start*rate)
        dst = out[offset:offset+int(rate*length)]
        t = np.arange(len(dst))/rate
        phase = 2*np.pi*t*440*2**((midi-69)/12)
        tone = np.sin(phase)+.26*np.sin(2.01*phase)*np.exp(-8*t)+.15*np.sin(3*phase)
        tap = rng.normal(size=t.shape)*np.exp(-150*t)
        envelope = np.exp(-damp*t)*np.minimum(1, 340*t)*np.minimum(1, 60*(length-t))
        dst += volume*(tone+noise*tap)*envelope

    chords = [(38, 57, 64, 66, 69), (33, 57, 61, 64, 71),
              (35, 54, 62, 66, 69), (31, 55, 59, 62, 69)]
    patterns = [[3, 4, 2, 1], [2, 3, 4, 2], [1, 3, 2, 4], [2, 4, 3, 2]]
    for bar, start in enumerate(range(opening, closing, 2)):
        chord = chords[bar % 4]
        hit(start, chord[0], .19, 2, 1.9)
        if bar % 4 != 3:
            hit(start+1.5, chord[0]+12, .08, .48, 6)
        racing = optimise <= start < build
        for i, k in enumerate(patterns[bar % 4]):
            at = start+[0, .75, 1, 1.5][i]
            if racing or bar % 4 != 3 or i < 2:
                hit(at, chord[k]+(12 if i == 1 else 0), .095, 1.4, 4, .18)
                hit(at+.375, chord[k], .024, 1.2, 4)
        if distill <= start < build:
            for j in range(4):
                hit(start+j*.5, 35 if j % 2 == 0 else 51, .087, .27, 19, 1 if j % 2 else .3)
                if racing:
                    hit(start+j*.5+.25, 78, .023, .14, 24, 1.4)
        if start in (label, distill, optimise, build):
            for j, note in enumerate(chord[1:]):
                hit(start+j*.125, note+12, .061, 2, 2.8)
    # Pick out the four words as they appear over the rally.
    for i, note in enumerate(chords[(intro_length//2) % 4][1:]):
        hit(intro_length+i*.5, note+12, .085, 1.5, 4, .12)
    for i, chord in enumerate([2, 3, 1, 3, 0]):
        for j, note in enumerate(chords[chord]):
            hit(closing+2*i+j*.13, note, .12 if not j else .065, 4, 1.1, .09)
    out *= np.minimum(1, np.arange(len(out))/rate*3)*np.minimum(1, np.arange(len(out))[::-1]/rate/2)
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, rate, 0, "NONE", ""))
        audio.writeframes((out*22000).clip(-32767, 32767).astype("<i2").tobytes())
