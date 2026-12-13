"""Battue, mesure et quantification rythmique a partir de l'audio."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .io import AudioError
from .melody import NoteEv

HOP = 512


@dataclass
class QNote:
    pos: float            # position en temps (pulsations) depuis le debut de la grille
    dur: float            # duree en pulsations
    midi: int
    amp: float
    t: float              # instant reel de l'attaque (secondes)
    conf: float = 1.0     # confiance (1 = confirmee par un 2e detecteur ou plusieurs passes ; < 1 = douteuse)


def parse_meter(ts: str) -> Tuple[int, float, str]:
    """'6/8' -> (2 pulsations par mesure, 1,5 noire par pulsation, '6/8') ; '2/2' -> (4, 1.0, '2/2') ; '3/4' -> (3, 1.0, '3/4')."""
    m = re.match(r"\s*(\d+)\s*/\s*(\d+)\s*$", ts or "")
    if not m:
        raise AudioError(f"mesure illisible : '{ts}' (attendu 3/4, 4/4, 6/8...)")
    n, d = int(m.group(1)), int(m.group(2))
    if d == 8 and n >= 6 and n % 3 == 0:
        return n // 3, 1.5, f"{n}/{d}"
    if d == 8:
        return n, 0.5, f"{n}/{d}"
    if d == 2:
        return n * 2, 1.0, f"{n}/{d}"
    if d == 4:
        return n, 1.0, f"{n}/{d}"
    raise AudioError(f"mesure non geree pour l'audio : {ts}")


def onset_envelopes(y, sr: int):
    import librosa
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
    low = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP, fmax=300.0, n_mels=24)       # grosse caisse / basses
    return env, low


def melody_envelope(notes: List[NoteEv], n_frames: int, sr: int):
    """Train d'attaques de la melodie (pondere par l'intensite), lisse : beaucoup plus net que l'enveloppe audio quand la melodie est bien lue."""
    import numpy as np
    from scipy.ndimage import gaussian_filter1d
    m = np.zeros(n_frames)
    for n in notes:
        f = int(round(n.start * sr / HOP))
        if 0 <= f < n_frames:
            m[f] += n.amp
    m = gaussian_filter1d(m, 1.0)
    return m / (m.max() or 1.0)


def track_beats(env, sr: int, bpm_hint: Optional[float] = None):
    """Battue (librosa) ; corrige les erreurs de double/demi-tempo. Retourne (instants des temps, bpm median)."""
    import librosa
    import numpy as np
    start = bpm_hint or 110.0
    tempo, frames = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=HOP, start_bpm=start,
                                            tightness=400 if bpm_hint else 100, trim=False)
    beats = librosa.frames_to_time(frames, sr=sr, hop_length=HOP)
    if len(beats) < 8:
        raise AudioError("battue introuvable (moins de 8 temps detectes) : utilisez --tempo pour donner la pulsation.")

    def strength(ts):
        fr = np.clip((np.asarray(ts) * sr / HOP).astype(int), 0, len(env) - 1)
        return env[fr]
    if not bpm_hint:
        for _ in range(2):
            p = float(np.median(np.diff(beats)))
            if p < 0.36:                                      # trop rapide : un temps sur deux (phase la plus forte)
                a, b = beats[0::2], beats[1::2]
                beats = a if strength(a).sum() >= strength(b).sum() else b
            elif p > 0.85:                                    # trop lent : on ajoute les milieux
                mid = (beats[:-1] + beats[1:]) / 2
                beats = np.sort(np.concatenate([beats, mid]))
    p = float(np.median(np.diff(beats)))
    return beats, 60.0 / p


def beat_regularity(beats) -> float:
    """Dispersion relative des intervalles entre temps (MAD / mediane) : 0 = metronome ; > 0,12 = tempo instable."""
    import numpy as np
    d = np.diff(beats)
    med = float(np.median(d))
    return float(np.median(np.abs(d - med)) / med) if med > 0 else 1.0


def repetition_scores(beats, notes: List[NoteEv]) -> dict:
    """Pour 2, 3 et 4 pulsations par mesure : a quel point la melodie se repete a des multiples de la mesure (2, 4, 8 mesures) ?
    Les airs de danse se repetent par phrases de 4 ou 8 mesures : le bon decoupage fait revenir les memes notes aux memes endroits."""
    import numpy as np
    st = np.array([n.start for n in notes])
    en = np.array([n.end for n in notes])
    mi = np.array([n.midi for n in notes])
    q = []
    for b in beats:
        j = np.where((st <= b + 0.06) & (en > b))[0]
        q.append(mi[j[-1]] if len(j) else -1)
    q = np.array(q)

    def sim(L):
        if L >= len(q) - 8:
            return 0.0
        a, b = q[:-L], q[L:]
        ok = (a >= 0) & (b >= 0)
        return float(np.mean(a[ok] == b[ok])) if ok.sum() > 20 else 0.0
    return {n: max(sim(n * m) for m in (2, 4, 8)) for n in (2, 3, 4)}


def detect_meter(beats, env, env_low, sr: int, forced: Optional[str] = None, rep: Optional[dict] = None):
    """Pulsations par mesure (2, 3 ou 4) et phase du premier temps. 3 temps si la melodie se repete nettement par multiples de 3 temps ;
    sinon 2 ou 4 d'apres les accents (energie + basses) aux temps. `rep` : resultat de repetition_scores.
    Retourne (pulsations par mesure, phase, contraste d'accent)."""
    import numpy as np
    if forced:
        cand = [parse_meter(forced)[0]]
    elif rep and rep[3] > 0.12 and rep[3] >= 1.3 * max(rep[2], rep[4]):
        cand = [3]
    else:
        cand = [2, 4]

    def at(e):
        fr = np.clip((beats * sr / HOP).astype(int), 2, len(e) - 3)
        return np.array([e[f - 2:f + 3].max() for f in fr])
    z = lambda v: (v - v.mean()) / (v.std() or 1.0)           # noqa: E731
    comb = z(at(env)) + z(at(env_low))

    best = {}                                                  # n -> (contraste, phase)
    for n in cand:
        for ph in range(n):
            sel = comb[ph::n]
            others = np.delete(comb, np.arange(ph, len(comb), n))
            c = float(sel.mean() - others.mean())
            if n not in best or c > best[n][0]:
                best[n] = (c, ph)
    n = max(best, key=lambda k: best[k][0])
    # 2 et 4 temps sont indiscernables quand les accents tombent un temps sur deux (une mesure a 4 temps = deux mesures a 2 temps) :
    # a egalite on retient 4 (usage courant pour reels, scottishs, gavottes), sauf tempo tres rapide (polka)
    if not forced and 2 in best and 4 in best and n == 2:
        bpm = 60.0 / float(np.median(np.diff(beats)))
        if bpm < 140 and best[4][0] >= 0.85 * best[2][0]:
            n = 4
    return n, best[n][1], best[n][0]


class Timeline:
    """Correspondance secondes <-> temps (numero de pulsation fractionnaire), tempo variable (interpolation entre les temps battus)."""

    def __init__(self, beats):
        import numpy as np
        b = np.asarray(beats, dtype=float)
        K = len(b)
        p0 = float(np.median(np.diff(b[:5])))
        p1 = float(np.median(np.diff(b[-5:])))
        pre = b[0] - p0 * np.arange(16, 0, -1)
        post = b[-1] + p1 * np.arange(1, 17)
        self.times = np.concatenate([pre, b, post])
        self.idx = np.arange(-16, K + 16, dtype=float)
        self.K = K

    def pos(self, t):
        import numpy as np
        return np.interp(t, self.times, self.idx)

    def time(self, pos):
        import numpy as np
        return np.interp(pos, self.idx, self.times)


def choose_grid(positions, quantize: str = "auto") -> Tuple[int, float, dict]:
    """Subdivision de la pulsation : 4 (double-croche) ou 3 (triolet / mesure composee). Decision par la « force circulaire » des positions des
    attaques dans la pulsation a 3 et a 4 divisions (1 = toutes les attaques sur la grille) : ternaire si elle depasse nettement celle de 4
    (calibre : musique jouee a la main = ternaire +0,1 a +0,25 ; audio binaire synthetique = -0,2 a -0,3). Erreur normalisee de la grille
    retenue (0 = parfait, 0,25 = au hasard) retournee pour le jugement de fiabilite."""
    import numpy as np
    pos = np.asarray(positions, dtype=float)
    frac = pos - np.floor(pos)
    errs = {d: float(np.mean(np.abs(frac * d - np.round(frac * d)))) for d in (2, 4, 3, 6, 8)}
    s = {k: float(abs(np.mean(np.exp(2j * np.pi * k * frac)))) for k in (3, 4)}
    errs["s3"], errs["s4"] = s[3], s[4]
    if quantize == "binaire":
        d = 4
    elif quantize == "ternaire":
        d = 3
    elif s[3] - s[4] >= 0.10 and errs[3] <= 0.20:
        d = 3
    else:
        d = 4                               # jeu humain : la double-croche reste la grille la plus lisible
    return d, errs[d], errs


def quantize_notes(notes: List[NoteEv], tl: Timeline, d: int, rest_gap: float = 0.4) -> Tuple[List[QNote], int]:
    """Place chaque note sur la grille. Retourne (notes quantifiees, nombre de notes d'ornement ecartees : meme case que la precedente)."""
    out, ornaments, _n_sub, _d_eff = quantize_notes_ex(notes, tl, d, rest_gap, subdivide=False)
    return out, ornaments


def quantize_notes_ex(notes: List[NoteEv], tl: Timeline, d: int, rest_gap: float = 0.4, subdivide: bool = False, fine: bool = False):
    """Comme `quantize_notes`, avec `subdivide` : quand une case contient plusieurs notes de HAUTEURS DIFFERENTES (ornement chante, notes de passage
    de 80-120 ms plus courtes que la case), ces notes passent a la demi-case au lieu d'etre ecrasees en une seule.
    `fine` : TOUTES les notes sont placees a la demi-case (decalage a la grille divise par deux, tablature en notes plus courtes).
    Retourne (notes, ornements ecartes, nombre de notes subdivisees, resolution effective : d, ou 2*d si au moins une case a ete subdivisee)."""
    import numpy as np
    notes = sorted(notes, key=lambda n: n.start)
    cells: dict = {}
    for i, nt in enumerate(notes):
        cells.setdefault(int(np.round(tl.pos(nt.start) * d)), []).append(i)
    fine_set = set(range(len(notes))) if fine else set()
    if subdivide and not fine:
        for idx in cells.values():
            if len({notes[i].midi for i in idx}) > 1:
                fine_set.update(idx)
    res = 2 * d if fine_set else d
    raw = []
    for i, nt in enumerate(notes):
        rr = 2 * d if i in fine_set else d
        raw.append((float(np.round(tl.pos(nt.start) * rr) / rr), nt))
    kept: List[Tuple[float, NoteEv]] = []
    ornaments = 0
    for pos, nt in raw:
        if kept and pos <= kept[-1][0] + 1e-9:
            ornaments += 1                                   # deux attaques dans la meme case : la plus longue / forte reste
            if (nt.end - nt.start) * nt.amp > (kept[-1][1].end - kept[-1][1].start) * kept[-1][1].amp:
                kept[-1] = (pos, nt)
            continue
        kept.append((pos, nt))
    out: List[QNote] = []
    for i, (pos, nt) in enumerate(kept):
        pe = float(tl.pos(nt.end))
        if i + 1 < len(kept):
            nxt = kept[i + 1][0]
            gap = float(tl.pos(kept[i + 1][1].start)) - pe
            end = nxt if gap <= rest_gap else max(pos + 1.0 / res, float(np.round(pe * res) / res))
        else:
            end = max(pos + 1.0 / res, float(np.round(pe * res) / res))
        out.append(QNote(pos, max(1.0 / res, end - pos), nt.midi, nt.amp, nt.start, nt.conf))
    return out, ornaments, len(fine_set), res
