"""Diagnostics : piano-roll, controle d'ecoute (original / transcription), jugement de fiabilite."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

from .melody import NoteEv
from .rhythm import QNote, Timeline


def assess(*, beat_cv: float, quant_err: float, coverage: float, contrast: float, n_notes: int, duration: float,
           ornaments: int, forced_meter: bool, off_scale: float = 0.0, key: str = "") -> Tuple[str, List[str]]:
    """(message « peu fiable » ou '', remarques). Les seuils sont provisoires (a regler sur un corpus avec verite terrain)."""
    notes: List[str] = []
    bad: List[str] = []
    if beat_cv > 0.12:
        bad.append(f"tempo irregulier (dispersion des temps {beat_cv:.0%})")
    if quant_err > 0.22:
        bad.append(f"rythme mal aligne sur la grille (erreur {quant_err:.0%} d'une case)")
    if coverage < 0.35:
        bad.append(f"melodie presente seulement {coverage:.0%} du temps")
    if off_scale > 0.15:
        bad.append(f"{off_scale:.0%} de la duree jouee est hors de la gamme de {key} (notes parasites de l'accompagnement ?)")
    rate = n_notes / max(duration, 1.0)
    if rate < 0.3 or rate > 9:
        bad.append(f"densite de notes anormale ({rate:.1f} notes/s)")
    if not forced_meter and contrast < 0.25:
        notes.append("Mesure deduite avec peu de certitude (accents faibles) : forcer avec --mesure N/D si les barres semblent decalees.")
    if ornaments > 0.15 * max(1, n_notes):
        notes.append(f"{ornaments} notes tres rapides (ornements / hesitations) ecartees : la melodie est simplifiee.")
    msg = ""
    if bad:
        msg = ("TRANSCRIPTION AUDIO PEU FIABLE : " + " ; ".join(bad) + ". Ecoutez le controle (--ecoute), essayez --tempo / --mesure, "
               "--debut / --fin pour un extrait propre, ou un enregistrement ou la melodie est au premier plan.")
    return msg, notes


def piano_roll(path: Path, raw: List[NoteEv], melody: List[NoteEv], beats, bar_times: List[float], t0: float, t1: float,
               px_per_s: float = 12.0) -> Optional[Path]:
    """PNG : notes detectees (gris), melodie retenue (rouge), temps (bleu clair) et barres de mesure (bleu)."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None
    lo, hi = 48, 100
    W = int((t1 - t0) * px_per_s) + 20
    H = (hi - lo) * 5 + 20
    im = Image.new("RGB", (max(W, 40), H), (255, 255, 255))
    d = ImageDraw.Draw(im)

    def X(t):
        return int((t - t0) * px_per_s) + 10

    def Y(m):
        return H - 10 - int((m - lo) * 5)
    for b in beats:
        if t0 <= b <= t1:
            d.line([X(b), 0, X(b), H], fill=(225, 235, 250))
    for b in bar_times:
        if t0 <= b <= t1:
            d.line([X(b), 0, X(b), H], fill=(120, 150, 220), width=2)
    for m in range(lo, hi, 12):
        d.line([0, Y(m), W, Y(m)], fill=(235, 235, 235))
    for n in raw:
        if n.end >= t0 and n.start <= t1 and lo <= n.midi < hi:
            d.rectangle([X(n.start), Y(n.midi) - 2, max(X(n.end), X(n.start) + 1), Y(n.midi) + 2], fill=(190, 190, 190))
    for n in melody:
        if n.end >= t0 and n.start <= t1 and lo <= n.midi < hi:
            d.rectangle([X(n.start), Y(n.midi) - 3, max(X(n.end), X(n.start) + 2), Y(n.midi) + 3], fill=(210, 40, 40))
    im.save(path)
    return path


def listening_mix(path: Path, y, sr: int, qnotes: List[QNote], tl: Timeline, beats, t0: float = 0.0) -> Optional[Path]:
    """Stereo : original a gauche, melodie transcrite (synthese simple) + clic des temps a droite -> comparaison a l'oreille.
    Ecrit un MP3 si ffmpeg est present, sinon un WAV."""
    import numpy as np
    from scipy.io import wavfile
    n = len(y)
    syn = np.zeros(n, dtype=np.float32)
    for q in qnotes:
        a = float(tl.time(q.pos)) - t0
        b = float(tl.time(q.pos + q.dur)) - t0
        i0, i1 = int(max(0, a) * sr), min(n, int(max(a, b - 0.02) * sr))
        if i1 - i0 < 8:
            continue
        f = 440.0 * 2 ** ((q.midi - 69) / 12.0)
        t = np.arange(i1 - i0) / sr
        w = np.sin(2 * np.pi * f * t) + 0.4 * np.sin(4 * np.pi * f * t) + 0.2 * np.sin(6 * np.pi * f * t)
        env = np.minimum(1.0, t / 0.01) * np.minimum(1.0, (t[-1] - t) / 0.02 + 0.0)
        syn[i0:i1] += (0.18 * w * env).astype(np.float32)
    for b in beats:                                              # petit clic a chaque temps
        i = int((b - t0) * sr)
        if 0 <= i < n - 200:
            syn[i:i + 200] += 0.25 * np.hanning(200).astype(np.float32) * np.sin(np.arange(200) * 0.35)
    peak = float(np.max(np.abs(syn))) or 1.0
    st = np.stack([y, syn / peak * 0.8], axis=1)
    wav = path.with_suffix(".wav")
    wavfile.write(str(wav), sr, (np.clip(st, -1, 1) * 32767).astype(np.int16))
    ff = shutil.which("ffmpeg")
    if ff:
        mp3 = path.with_suffix(".mp3")
        try:
            r = subprocess.run([ff, "-v", "error", "-y", "-i", str(wav), "-b:a", "128k", str(mp3)], capture_output=True, timeout=600)
        except subprocess.TimeoutExpired:
            r = None                                          # le WAV (deja ecrit) est rendu a la place du MP3
        if r is not None and r.returncode == 0 and mp3.exists():
            wav.unlink(missing_ok=True)
            return mp3
    return wav


def listening_mix_real(path: Path, y, sr: int, notes, t0: float = 0.0) -> Optional[Path]:
    """Comme `listening_mix`, mais les notes sont jouees a leurs instants REELS detectes (debut et fin), sans grille ni liaison : on entend la
    DETECTION telle quelle. Permet de separer une erreur de detection (note absente, fusionnee) d'une erreur de quantification (decalage)."""
    import numpy as np
    from scipy.io import wavfile
    n = len(y)
    syn = np.zeros(n, dtype=np.float32)
    for nt in notes:
        i0 = int(max(0.0, nt.start - t0) * sr)
        i1 = min(n, int(max(nt.start - t0, nt.end - t0 - 0.01) * sr))
        if i1 - i0 < 8:
            continue
        f = 440.0 * 2 ** ((nt.midi - 69) / 12.0)
        t = np.arange(i1 - i0) / sr
        w = np.sin(2 * np.pi * f * t) + 0.4 * np.sin(4 * np.pi * f * t) + 0.2 * np.sin(6 * np.pi * f * t)
        env = np.minimum(1.0, t / 0.005) * np.minimum(1.0, (t[-1] - t) / 0.01 + 0.0)          # attaques courtes : les separations restent audibles
        syn[i0:i1] += (0.18 * w * env).astype(np.float32)
    peak = float(np.max(np.abs(syn))) or 1.0
    st = np.stack([y, syn / peak * 0.8], axis=1)
    wav = path.with_suffix(".wav")
    wavfile.write(str(wav), sr, (np.clip(st, -1, 1) * 32767).astype(np.int16))
    ff = shutil.which("ffmpeg")
    if ff:
        mp3 = path.with_suffix(".mp3")
        try:
            rr = subprocess.run([ff, "-v", "error", "-y", "-i", str(wav), "-b:a", "128k", str(mp3)], capture_output=True, timeout=600)
        except subprocess.TimeoutExpired:
            rr = None
        if rr is not None and rr.returncode == 0 and mp3.exists():
            wav.unlink(missing_ok=True)
            return mp3
    return wav


def weak_sections(qnotes: List[QNote], tl: Timeline, n_beats: int, phase: int, win_bars: int = 8):
    """Fenetres de `win_bars` mesures ou la lecture est douteuse. Retourne [(mesure_debut, mesure_fin, t_debut, t_fin, raisons)].
    Indices : densite de notes tres differente de la mediane, part du temps couverte par des notes tenues (> 1,5 pulsation), registre eloigne
    du registre habituel (doublure a l'octave, autre voix). Une fenetre est douteuse si l'indice de notes tenues est fort, ou si deux indices se cumulent."""
    import math

    import numpy as np
    if not qnotes:
        return []
    last = max(q.pos + q.dur for q in qnotes)
    n_bars = int(math.ceil((last - phase) / n_beats))
    if n_bars < win_bars:
        return []
    med_pitch = float(np.median([q.midi for q in qnotes]))
    counts, sust, pitch = [], [], []
    wins = list(range(0, n_bars, win_bars))
    for w in wins:
        lo, hi = phase + w * n_beats, phase + min(n_bars, w + win_bars) * n_beats
        ns = [q for q in qnotes if lo <= q.pos < hi]
        counts.append(len(ns) / max(1.0, (hi - lo)))
        covered = sum(min(q.pos + q.dur, hi) - max(q.pos, lo) for q in ns if q.dur > 1.5)
        sust.append(covered / (hi - lo))
        pitch.append(float(np.median([q.midi for q in ns])) if ns else med_pitch)
    med_density = float(np.median([c for c in counts if c > 0] or [1.0]))
    out = []
    for i, w in enumerate(wins):
        reasons = []
        if counts[i] < 0.5 * med_density:
            reasons.append("notes rares")
        elif counts[i] > 1.8 * med_density:
            reasons.append("notes tres nombreuses")
        if sust[i] > 0.45:
            reasons.append("notes tenues")
        if abs(pitch[i] - med_pitch) >= 6:
            reasons.append("registre different")
        if "notes tenues" in reasons or len(reasons) >= 2:
            b1 = min(n_bars, w + win_bars)
            out.append((w + 1, b1, float(tl.time(phase + w * n_beats)), float(tl.time(phase + b1 * n_beats)), reasons))
    return out


def trim_held_tail(qnotes: List[QNote], n_beats: int, phase: int) -> Tuple[List[QNote], int]:
    """Fin de morceau tenue (fondu, accord tenu, applaudissements) : les mesures finales presque entierement couvertes par des notes tenues sont
    raccourcies (on garde la premiere note, ramenee a une mesure). Retourne (notes, mesures retirees)."""
    import math
    if len(qnotes) < 8:
        return qnotes, 0
    last = max(q.pos + q.dur for q in qnotes)
    n_bars = int(math.ceil((last - phase) / n_beats))

    def static(b: int) -> bool:
        """Mesure « tenue » : une seule note (prolongee ou reattaquee, eventuellement a l octave), au plus 3 attaques, couverte en grande partie."""
        lo, hi = phase + b * n_beats, phase + (b + 1) * n_beats
        inside = [q for q in qnotes if q.pos < hi and q.pos + q.dur > lo]
        starts = [q for q in inside if lo <= q.pos < hi]
        cover = sum(min(q.pos + q.dur, hi) - max(q.pos, lo) for q in inside)
        return bool(inside) and len({q.midi % 12 for q in inside}) == 1 and len(starts) <= 3 and cover >= 0.6 * (hi - lo)
    b = n_bars - 1
    if not static(b):                                    # derniere mesure souvent irreguliere (derniere attaque, silence) : on la tolere
        b -= 1
    run = 0
    while b >= 0 and static(b):
        run += 1
        b -= 1
    if run < 3:
        return qnotes, 0
    cut = phase + (n_bars - run) * n_beats              # debut de la serie de mesures statiques
    keep = [q for q in qnotes if q.pos < cut]
    first = [q for q in qnotes if q.pos >= cut][:1]
    for q in first:                                       # derniere note : une mesure au plus
        keep.append(QNote(q.pos, min(q.dur, float(n_beats)), q.midi, q.amp, q.t))
    return keep, run - 1
