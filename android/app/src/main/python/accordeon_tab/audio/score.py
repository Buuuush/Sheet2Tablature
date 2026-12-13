"""Construction du MusicXML (music21) a partir des notes quantifiees."""
from __future__ import annotations

import math
from fractions import Fraction
from typing import List

from .rhythm import QNote


def _frac(x: float, d: int) -> Fraction:
    return Fraction(round(x * d), d)


def estimate_key(qnotes: List[QNote], qb: float):
    """Tonalite (Krumhansl-Schmuckler de music21) ; retourne (nombre d'alterations, 'Sol majeur'-like nom, mode)."""
    from music21 import note as m21note
    from music21 import stream
    st = stream.Stream()
    for q in qnotes:
        st.append(m21note.Note(q.midi, quarterLength=max(0.25, q.dur * qb)))
    k = st.analyze("key")
    scale = {p.pitchClass for p in k.pitches}
    if k.mode == "minor":
        scale.add((k.tonic.pitchClass + 11) % 12)                 # sensible de la gamme mineure harmonique
    tot = sum(q.dur for q in qnotes) or 1.0
    out = sum(q.dur for q in qnotes if q.midi % 12 not in scale) / tot
    return int(k.sharps), f"{k.tonic.name.replace('-', 'b')} {'majeur' if k.mode == 'major' else 'mineur'}", k.mode, float(out)


def _spell(midi: int, sharps: int):
    from music21 import pitch
    p = pitch.Pitch(midi)
    if sharps < 0 and p.accidental is not None and p.accidental.name == "sharp":
        p = p.getEnharmonic()
    return p


def build_score(qnotes: List[QNote], *, n_beats: int, phase: int, qb: float, ts: str, bpm_beat: float, d: int,
                title: str = "", artist: str = ""):
    """Retourne (score music21, infos). Positions en pulsations ; qb = noires par pulsation ; phase = pulsation du 1er temps."""
    from music21 import clef, duration, key, metadata, meter, note, stream, tempo
    qn = sorted(qnotes, key=lambda q: q.pos)
    p0 = qn[0].pos
    bar0 = math.floor((p0 - phase) / n_beats + 1e-9)
    o = p0 - (phase + bar0 * n_beats)
    pickup = 0.0 < o + 1e-9 and o >= n_beats - 1.5 - 1e-9 and o > 1e-9 and n_beats >= 2
    last_end = max(q.pos + q.dur for q in qn)
    bar_last = math.ceil((last_end - phase) / n_beats - 1e-9) - 1
    sharps, key_name, mode, off_scale = estimate_key(qn, qb)

    # decoupe en morceaux par mesure (liaisons au passage des barres)
    pieces = {}                                   # bar -> liste (offset en pulsations, duree, midi, tie)
    for q in qn:
        s, e = q.pos, q.pos + q.dur
        tied = False
        while s < e - 1e-9:
            b = math.floor((s - phase) / n_beats + 1e-9)
            bar_end = phase + (b + 1) * n_beats
            seg_end = min(e, bar_end)
            last = seg_end >= e - 1e-9
            tie = None if (not tied and last) else ("start" if not tied else ("stop" if last else "continue"))
            pieces.setdefault(b, []).append((s - (phase + b * n_beats), seg_end - s, q.midi, tie))
            tied = True
            s = seg_end

    part = stream.Part()
    part.insert(0, clef.TrebleClef())
    first = True
    first_bar = bar0
    for b in range(first_bar, bar_last + 1):
        m = stream.Measure(number=(b - first_bar) if pickup else (b - first_bar + 1))
        if first:
            m.insert(0, key.KeySignature(sharps))
            m.insert(0, meter.TimeSignature(ts))
            # tempo ecrit sur la pulsation reelle : noire = N, ou noire pointee = N en mesure composee (6/8, 9/8, 12/8)
            m.insert(0, tempo.MetronomeMark(number=round(bpm_beat), referent=duration.Duration(qb)))
        evs = sorted(pieces.get(b, []), key=lambda x: x[0])
        lead = o if (pickup and b == first_bar) else 0.0
        if lead:
            m.paddingLeft = float(lead * qb)
        cur = lead
        items = []
        for off, dur, midi, tie in evs:
            if off > cur + 1e-9:
                items.append(("rest", cur, off - cur, None, None))
            items.append(("note", off, dur, midi, tie))
            cur = off + dur
        end_of_bar = float(n_beats)
        if cur < end_of_bar - 1e-9:                                          # mesure completee par un silence
            items.append(("rest", cur, end_of_bar - cur, None, None))
        pos_ql = lead * qb
        for kind, _off, dur, midi, tie in items:
            ql = _frac(dur * qb, d * 2)
            if kind == "rest":
                n_ = note.Rest(quarterLength=ql)
                comps = n_.splitAtDurations()
            else:
                n_ = note.Note(_spell(midi, sharps), quarterLength=ql)
                comps = n_.splitAtDurations()
            for k_, c in enumerate(comps):
                if kind == "note":
                    from music21 import tie as m21tie
                    want = tie
                    if len(comps) > 1:
                        want = "start" if (k_ == 0 and tie in (None, "start")) else (
                            "stop" if (k_ == len(comps) - 1 and tie in (None, "stop")) else "continue")
                    if want:
                        c.tie = m21tie.Tie(want)
                m.insert(float(pos_ql - lead * qb), c)
                pos_ql += float(c.duration.quarterLength)
        part.append(m)
        first = False
    score = stream.Score()
    score.insert(0, metadata.Metadata())
    if title:
        score.metadata.title = title
    if artist:
        score.metadata.composer = ""
    score.insert(0, part)
    info = {"sharps": sharps, "tonalite": key_name, "mode": mode, "hors_gamme": off_scale, "mesures": bar_last - first_bar + 1, "anacrouse": pickup}
    return score, info
