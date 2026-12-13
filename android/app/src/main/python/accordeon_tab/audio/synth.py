"""Audio synthetique (numpy) a partir d'une melodie connue : verite terrain des tests et du banc d'essai synthetique (tools/eval_audio.py --synthetique).

Chaque note = sinus + 2 harmoniques, attaque nette, decroissance douce ; un « tom » grave a chaque temps stabilise la battue.
`degrade_notes` simule les defauts d'une detection reelle (notes perdues, octaves faux, parasites, accompagnement) AVANT la synthese.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

Note = Tuple[int, float, float]          # (midi, debut en temps, duree en temps)


def synth(notes, bpm: float, path: Path, sr: int = 22050, beat_click: bool = True, tail: float = 1.0, lead: float = 0.5) -> Path:
    """notes : liste (midi, debut_en_temps, duree_en_temps). Ecrit un WAV mono 16 bits et le retourne."""
    from scipy.io import wavfile
    spb = 60.0 / bpm
    total = lead + (max(s + d for _, s, d in notes)) * spb + tail
    y = np.zeros(int(total * sr), dtype=np.float64)
    for midi, start, dur in notes:
        a = int((lead + start * spb) * sr)
        n = int(max(dur * spb * 0.95, 0.06) * sr)
        t = np.arange(n) / sr
        f = 440.0 * 2 ** ((midi - 69) / 12.0)
        w = np.sin(2 * np.pi * f * t) + 0.5 * np.sin(4 * np.pi * f * t) + 0.25 * np.sin(6 * np.pi * f * t)
        env = np.minimum(1.0, t / 0.004) * np.exp(-t / (dur * spb * 3.0 + 0.2))
        env[-int(0.01 * sr):] *= np.linspace(1, 0, min(int(0.01 * sr), n))
        y[a:a + n] += 0.5 * w * env
    if beat_click:
        last_beat = int(max(s + d for _, s, d in notes))
        for k in range(last_beat + 1):
            a = int((lead + k * spb) * sr)
            n = int(0.08 * sr)
            t = np.arange(n) / sr
            if a + n < len(y):
                y[a:a + n] += 0.3 * np.sin(2 * np.pi * 70 * t) * np.exp(-t / 0.03)
    y = y / (np.max(np.abs(y)) or 1.0) * 0.8
    wavfile.write(str(path), sr, (y * 32767).astype(np.int16))
    return Path(path)


def degrade_notes(notes: List[Note], rnd: random.Random, drop: float = 0.0, octave: float = 0.0, extra: float = 0.0,
                  chords_every: Optional[float] = None, chord_midis=(55, 59, 62)) -> List[Note]:
    """Notes jouees « imparfaitement » : `drop` = part de notes absentes, `octave` = part jouee une octave plus haut, `extra` = parasites
    (notes brèves en trop), `chords_every` = accord d'accompagnement tenu toutes les N pulsations (rend le choix de la melodie plus dur)."""
    out: List[Note] = []
    scale = sorted({m % 12 for m, _, _ in notes})
    for m, s, d in notes:
        if rnd.random() < drop:
            continue
        out.append((m + (12 if rnd.random() < octave else 0), s, d))
        if rnd.random() < extra:
            out.append((60 + rnd.choice(scale) + 12 * rnd.choice([0, 1]), s + d / 2, min(0.25, d / 2)))
    if chords_every:
        end = max(s + d for _, s, d in notes)
        t = 0.0
        while t < end:
            out += [(c, t, chords_every * 0.9) for c in chord_midis]
            t += chords_every
    return out


VOICE_SR = 22050


def voice_synth(notes, spb=0.6, lead=0.5, seed=0, vib_cents=45, vib_hz=5.5, glide=0.05, fundamental_weak=True):
    """notes (midi, debut en temps, duree en temps) -> signal de type voix chantee."""
    rnd = np.random.RandomState(seed)
    end = lead + max(s + d for _, s, d in notes) * spb + 1.0
    y = np.zeros(int(end * VOICE_SR), dtype=np.float32)
    prof = np.array([0.35, 0.8, 1.0, 0.9, 0.6, 0.4, 0.25, 0.15]) if fundamental_weak else np.array([1, .5, .33, .25, .2, .15, .1, .08])
    prev = None
    for m, s, d in notes:
        t0 = lead + s * spb; dur = d * spb * 0.97
        n = int(dur * VOICE_SR); t = np.arange(n) / VOICE_SR
        cents = vib_cents * np.sin(2 * np.pi * vib_hz * t + rnd.uniform(0, 6.28)) * np.minimum(1, t / 0.15)      # vibrato qui s'installe
        gl = np.where(t < glide, -100 * (1 - t / glide) * 0.5, 0.0) if prev is not None and prev != m else 0.0        # petit glisse d'attaque
        f = 440 * 2 ** ((m - 69 + (cents + gl) / 100) / 12)
        ph = 2 * np.pi * np.cumsum(f) / VOICE_SR
        w = sum(a * np.sin((k + 1) * ph) for k, a in enumerate(prof))
        env = np.minimum(1, t / 0.03) * np.minimum(1, (dur - t) / 0.04) * (0.8 + 0.2 * np.sin(2 * np.pi * 3 * t))
        cons = np.zeros(n); cn = int(0.025 * VOICE_SR); cons[:cn] = rnd.randn(cn) * 0.25 * np.hanning(cn)                 # consonne bruitee de 25 ms
        i0 = int(t0 * VOICE_SR); seg = (w * env * 0.12 + cons * 0.3).astype(np.float32); y[i0:i0 + n] += seg[: len(y) - i0]
        prev = m
    return y
