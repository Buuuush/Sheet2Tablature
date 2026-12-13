"""Hauteurs et melodie : notes detectees (Basic Pitch ONNX ou pYIN) puis choix d'UNE voix melodique parmi les notes simultanees."""
from __future__ import annotations

import contextlib
import io as _io
import logging
import os
import tempfile
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .io import AudioError

# etendue de la main droite d'un accordeon diatonique Sol/Do (Sol3 .. Do#7) : on ne cherche pas la melodie en dehors
FMIN_HZ = 196.0
FMAX_HZ = 2300.0
_MODEL = None


@dataclass
class NoteEv:
    start: float
    end: float
    midi: int
    amp: float            # 0..1, confiance / intensite relative (selon le moteur)
    conf: float = 1.0     # confirmation par un 2e detecteur (1 = confirmee ou non verifiee ; < 1 = non confirmee)


@contextlib.contextmanager
def _quiet():
    """basic-pitch ecrit des avertissements (TensorFlow/CoreML absents, sans importance) et « Predicting MIDI... » : on les masque."""
    prev = logging.root.manager.disable
    logging.disable(logging.WARNING)
    try:
        with contextlib.redirect_stdout(_io.StringIO()):
            yield
    finally:
        logging.disable(prev)


def available_engines() -> dict:
    from importlib.util import find_spec
    return {"basic-pitch": all(find_spec(m) is not None for m in ("onnxruntime", "basic_pitch")),
            "pyin": find_spec("librosa") is not None}


def _basic_pitch_model():
    global _MODEL
    if _MODEL is None:
        with _quiet():
            from basic_pitch import ICASSP_2022_MODEL_PATH
            from basic_pitch.inference import Model
            _MODEL = Model(ICASSP_2022_MODEL_PATH)
    return _MODEL


def basic_pitch_events(y, sr: int, *, min_len_ms: float = 50.0, onset_thr: float = 0.5, frame_thr: float = 0.3) -> List[NoteEv]:
    """Notes polyphoniques de Basic Pitch (modele ONNX embarque dans le paquet, aucune dependance a TensorFlow)."""
    import numpy as np
    from scipy.io import wavfile
    try:
        model = _basic_pitch_model()
        with _quiet():
            from basic_pitch.inference import predict
    except Exception as e:
        raise AudioError(f"Basic Pitch indisponible ({e}). Installez-le avec accordeon-tab --installer-audio "
                         f"(pip install basic-pitch --no-deps, onnxruntime, resampy, pretty_midi, mir_eval).") from e
    fd, tmp = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        wavfile.write(tmp, sr, (np.clip(y, -1, 1) * 32767).astype(np.int16))
        with _quiet():
            _, _, events = predict(tmp, model, onset_threshold=onset_thr, frame_threshold=frame_thr,
                                   minimum_note_length=min_len_ms, minimum_frequency=FMIN_HZ, maximum_frequency=FMAX_HZ,
                                   melodia_trick=True)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    return [NoteEv(float(s), float(e), int(p), float(a)) for s, e, p, a, *_ in events]


def pyin_events(y, sr: int, *, min_len: float = 0.06) -> List[NoteEv]:
    """Repli leger (monophonique) : pYIN de librosa, segmente en notes au demi-ton."""
    import numpy as np
    try:
        import librosa  # noqa: F401
        from scipy.ndimage import median_filter
    except ImportError as e:
        raise AudioError(f"librosa est necessaire pour pYIN : {e}") from e
    hop = 256
    f0, voiced, prob = librosa.pyin(y, fmin=FMIN_HZ, fmax=FMAX_HZ, sr=sr, frame_length=2048, hop_length=hop)
    midi = np.where(voiced & ~np.isnan(f0), librosa.hz_to_midi(np.nan_to_num(f0, nan=60.0)), np.nan)
    m = np.round(median_filter(np.nan_to_num(midi, nan=-1.0), size=5)).astype(int)
    m[~voiced | np.isnan(f0)] = -1
    ev: List[NoteEv] = []
    i, n = 0, len(m)
    while i < n:
        if m[i] < 0:
            i += 1
            continue
        j = i
        while j < n and m[j] == m[i]:
            j += 1
        s, e = i * hop / sr, j * hop / sr
        if e - s >= min_len:
            ev.append(NoteEv(s, e, int(m[i]), float(np.nanmean(prob[i:j]))))
        i = j
    return ev


def remove_spikes(notes: List[NoteEv], max_dur: float = 0.22, jump: int = 7) -> Tuple[List[NoteEv], int]:
    """Ecarte les notes brèves isolees, tres eloignees de leurs deux voisines du MEME cote (attaques de basse, harmoniques, parasites) :
    une melodie ne saute pas a 7 demi-tons ou plus pour une fraction de seconde puis revient."""
    keep: List[NoteEv] = []
    removed = 0
    for i, n in enumerate(notes):
        if 0 < i < len(notes) - 1 and n.end - n.start < max_dur:
            a, b = notes[i - 1].midi - n.midi, notes[i + 1].midi - n.midi
            if (a >= jump and b >= jump) or (a <= -jump and b <= -jump):
                removed += 1
                continue
        keep.append(n)
    return keep, removed


def select_melody(events: List[NoteEv], *, dt: float = 0.01, min_amp: Optional[float] = None, sky: float = 0.15,
                  center: float = 78.0, reg_w: float = 0.5, reg_sigma: float = 11.0) -> Tuple[List[NoteEv], dict]:
    """Choisit une seule note a la fois (la melodie) parmi les notes simultanees : programmation dynamique (Viterbi) sur une grille de 10 ms.
    Favorise les notes intenses, plutot aigues (la melodie est le plus souvent la voix du haut), et la continuite (peu de sauts, peu de
    changements de note). Retourne (notes melodiques, statistiques)."""
    import numpy as np
    if not events:
        return [], {"couverture": 0.0, "evenements": 0}
    amps = np.array([e.amp for e in events])
    if min_amp is None:
        min_amp = 0.5 * float(np.median(amps))                  # ecarte le bruit de fond (notes bien plus faibles que la mediane)
    evs = [e for e in events if e.amp >= min_amp]
    if not evs:
        return [], {"couverture": 0.0, "evenements": len(events)}
    T = max(e.end for e in evs)
    n = int(T / dt) + 2
    cands: List[List[int]] = [[] for _ in range(n)]
    for i, e in enumerate(evs):
        for f in range(int(e.start / dt), min(n, int(e.end / dt) + 1)):
            cands[f].append(i)
    midi = np.array([e.midi for e in evs], dtype=float)
    amp = np.array([e.amp for e in evs])
    reg = reg_w * np.exp(-((midi - center) / reg_sigma) ** 2)            # registre habituel de la melodie (Fa#5 environ)
    score = amp + reg
    # une attaque nouvelle doit pouvoir l'emporter sur la note qui se prolonge (sinon une note courte, jouee pendant qu'une autre
    # sonne encore, est perdue) : bonus de debut de note sur ses ~50 premieres millisecondes
    onset_frames = {i: int(e.start / dt) for i, e in enumerate(evs)}
    sil = float(np.percentile(score, 25)) * 0.7                  # valeur du « silence » : une note faible ne l'emporte pas
    SW, INT, SILC, ONSET = 0.10, 0.02, 0.08, 0.30                            # cout de changement de note / par demi-ton / entree-sortie de silence

    prev_states = np.array([-1])
    prev_score = np.array([0.0])
    back: List[np.ndarray] = []
    state_hist: List[np.ndarray] = []
    for f in range(n):
        cur = np.array([-1] + cands[f])
        cur_sc = np.where(cur < 0, sil, score[np.clip(cur, 0, None)])
        if len(cur) > 1:
            bonus = np.array([ONSET if (c >= 0 and f - onset_frames[c] < 5) else 0.0 for c in cur])
            if sky > 0 and len(cur) > 2:
                # « voix du dessus » : parmi les notes de force comparable a la plus forte, la plus aigue recoit un bonus
                real = cur[1:]
                strong = real[amp[real] >= 0.6 * amp[real].max()]
                top = strong[np.argmax(midi[strong])]
                bonus = bonus + np.where(cur == top, sky, 0.0)
            cur_sc = cur_sc + bonus
        same = prev_states[:, None] == cur[None, :]
        pm = np.where(prev_states < 0, 0.0, midi[np.clip(prev_states, 0, None)])[:, None]
        cm = np.where(cur < 0, 0.0, midi[np.clip(cur, 0, None)])[None, :]
        semi = np.minimum(np.abs(pm - cm), 12.0)
        cost = np.where(same, 0.0, SW + INT * semi)
        sil_involved = (prev_states[:, None] < 0) ^ (cur[None, :] < 0)
        cost = np.where(sil_involved, SILC, cost)
        tot = prev_score[:, None] - cost + cur_sc[None, :]
        bp = np.argmax(tot, axis=0)
        prev_score = tot[bp, np.arange(len(cur))]
        back.append(bp)
        state_hist.append(cur)
        prev_states = cur
    k = int(np.argmax(prev_score))
    labels = np.empty(n, dtype=int)
    for f in range(n - 1, -1, -1):
        labels[f] = state_hist[f][k]
        k = int(back[f][k])

    notes: List[NoteEv] = []
    f = 0
    while f < n:
        if labels[f] < 0:
            f += 1
            continue
        g = f
        while g < n and labels[g] == labels[f]:
            g += 1
        e = evs[labels[f]]
        s = e.start if abs(f * dt - e.start) < 2 * dt else f * dt
        notes.append(NoteEv(max(s, 0.0), min(g * dt, e.end), e.midi, e.amp))
        f = g
    # meme hauteur, trou minuscule : une seule note
    merged: List[NoteEv] = []
    for nt in notes:
        if merged and merged[-1].midi == nt.midi and nt.start - merged[-1].end < 0.04:
            merged[-1] = NoteEv(merged[-1].start, nt.end, nt.midi, max(merged[-1].amp, nt.amp))
        else:
            merged.append(nt)
    voiced = sum(1 for lb in labels if lb >= 0)
    return merged, {"couverture": voiced / max(1, n), "evenements": len(events), "retenus": len(evs)}


def fix_octave_outliers(notes: List[NoteEv], jump: int = 10, tol: int = 7) -> Tuple[List[NoteEv], int]:
    """Continuite de registre : une note ISOLEE a `jump` demi-tons ou plus de ses deux voisines (qui sont proches l'une de l'autre) est ramenee
    a l'octave de ses voisines si elle s'y rattache a `tol` demi-tons. Les doublures a l'octave et les harmoniques sont la cause usuelle.
    Retourne (notes, nombre de notes corrigees). La gamme de l'accordeon n'est PAS utilisee ici : la transposition est choisie plus tard."""
    out = list(notes)
    fixed = 0
    for i in range(1, len(out) - 1):
        p, n, q = out[i - 1].midi, out[i].midi, out[i + 1].midi
        if abs(p - q) > tol or abs(n - p) < jump or abs(n - q) < jump:
            continue
        # vraiment ISOLEE : le contexte plus large reste stable de part et d'autre (sinon c'est un motif qui alterne d'octave, a respecter)
        if (i >= 2 and abs(out[i - 2].midi - p) > tol) or (i + 2 < len(out) and abs(out[i + 2].midi - q) > tol):
            continue
        for sh in (-12, 12, -24, 24):
            m = n + sh
            if abs(m - p) <= tol and abs(m - q) <= tol:
                out[i] = NoteEv(out[i].start, out[i].end, m, out[i].amp, out[i].conf)
                fixed += 1
                break
    return out, fixed


def confirm_with_pyin(notes: List[NoteEv], pyin: List[NoteEv], overlap: float = 0.5, unconfirmed: float = 0.6) -> Tuple[List[NoteEv], int]:
    """Deuxieme detecteur : une note de la melodie est « confirmee » si pYIN trouve la meme hauteur sur au moins `overlap` de sa duree ;
    sinon sa confiance tombe a `unconfirmed` (elle pese moins dans le vote des boucles). Retourne (notes, nombre non confirmees)."""
    out: List[NoteEv] = []
    n_un = 0
    ps = sorted(pyin, key=lambda e: e.start)
    for n in notes:
        dur = max(n.end - n.start, 1e-6)
        cov = 0.0
        for e in ps:
            if e.start > n.end:
                break
            if e.end > n.start and e.midi == n.midi:
                cov += min(e.end, n.end) - max(e.start, n.start)
        if cov >= overlap * dur:
            out.append(n)
        else:
            out.append(NoteEv(n.start, n.end, n.midi, n.amp, unconfirmed))
            n_un += 1
    return out, n_un


def acoustic_attacks(y, sr: int, hop: int = 128, delta: float = 0.1, wait_s: float = 0.06, rise_window: float = 0.08, dip_db: float = 4.0):
    """Attaques acoustiques ramenees au DEBUT de la montee d'energie. Retourne (instants, montee d'energie en dB dans les `rise_window` s qui suivent).
    La montee en dB ne depend pas du niveau d'enregistrement (contrairement a la force du flux spectral) : une re-articulation creuse puis relance
    le son (plusieurs dB) ; le vibrato module la hauteur sans toucher a l'energie."""
    import numpy as np
    try:
        import librosa
    except ImportError as e:
        raise AudioError(f"librosa est necessaire pour les attaques : {e}") from e
    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, aggregate=np.median)
    frames = librosa.onset.onset_detect(onset_envelope=oenv, sr=sr, hop_length=hop, backtrack=False, delta=delta, wait=max(1, int(wait_s * sr / hop)))
    rms = librosa.feature.rms(y=y, frame_length=256, hop_length=hop)[0]            # fenetre courte : le debut de la montee n'y est pas anticipe
    n = min(len(rms), len(oenv))
    frames = frames[frames < n]
    db = 20.0 * np.log10(rms[:n] + 1e-5)
    w = max(1, int(rise_window * sr / hop))
    wb = max(1, int(0.08 * sr / hop))
    back = []
    for f in frames:                                       # recul jusqu'au VRAI creux d'energie des 80 ms precedentes (pas un micro-minimum du palier)
        lo = max(0, int(f) - wb)
        seg = db[lo:int(f) + 1]
        b = lo + int(np.argmin(seg))
        while b < int(f) and db[b + 1] < db[b] + 6.0:       # fin du creux : derniere trame encore proche du minimum
            b += 1
        back.append(b)
    back = np.array(back, dtype=int)
    # + CREUX d'energie : une re-articulation (meme hauteur rechantee) creuse le son entre deux notes sans toujours faire un pic de flux spectral.
    # Un creux compte s'il est profond d'au moins `dip_db` par rapport au son qui le precede ET qui le suit (le vibrato ne creuse jamais l'energie).
    from scipy.signal import argrelextrema
    sm = np.convolve(db, np.ones(3) / 3.0, mode="same")
    dips = []
    for mi in argrelextrema(sm, np.less, order=3)[0]:
        left = db[max(0, mi - w):mi]
        right = db[mi:mi + w + 1]
        if len(left) and db[mi] + dip_db <= left.max() and db[mi] + dip_db <= right.max():
            dips.append(int(mi))
    allb = sorted(set(back.tolist()))
    for dpos in dips:
        if all(abs(dpos - b) * hop / sr > 0.05 for b in allb):          # pas de doublon avec une attaque deja trouvee
            allb.append(dpos)
    back = np.array(sorted(allb), dtype=int)
    rise = np.array([float(np.max(db[b:b + w + 1]) - db[b]) for b in back])
    return librosa.frames_to_time(back, sr=sr, hop_length=hop), rise


def refine_with_attacks(notes: List[NoteEv], y, sr: int, *, min_part: float = 0.09, split_db: float = 4.0,
                        snap_window: float = 0.07, snap_db: float = 2.0) -> Tuple[List[NoteEv], int, int]:
    """Mode voix : (1) COUPE une note longue a chaque attaque qu'elle contient et dont l'energie remonte d'au moins `split_db` dB (meme hauteur
    rechantee : « ta ta ta » sans silence, que pYIN fond en une seule note) ; (2) RECALE le debut de chaque note sur l'attaque acoustique voisine
    (montee d'au moins `snap_db` dB), car pYIN, dont la fenetre dure 93 ms, place les debuts ~35 ms trop tot.
    Chaque morceau garde `min_part` secondes au moins. Retourne (notes, nombre de coupures, nombre de debuts recales)."""
    import numpy as np
    times, rise = acoustic_attacks(y, sr)
    if len(times) == 0:
        return notes, 0, 0
    order = np.argsort(times)
    times, rise = times[order], rise[order]
    out: List[NoteEv] = []
    n_split = n_snap = 0
    prev_end = 0.0
    for n in sorted(notes, key=lambda x: x.start):
        s, e = n.start, n.end
        k = int(np.searchsorted(times, s))
        best = None
        for j in (k - 1, k):
            if 0 <= j < len(times) and rise[j] >= snap_db and abs(times[j] - s) <= snap_window:
                if best is None or abs(times[j] - s) < abs(times[best] - s):
                    best = j
        if best is not None:
            ns = float(times[best])
            if ns >= prev_end - 1e-9 and e - ns >= 0.06 and abs(ns - s) > 1e-3:
                s = ns
                n_snap += 1
        bounds = [s]
        for j in np.nonzero((times > s + min_part) & (times < e - min_part) & (rise >= split_db))[0]:
            if times[j] - bounds[-1] >= min_part:
                bounds.append(float(times[j]))
        bounds.append(e)
        for a, b in zip(bounds[:-1], bounds[1:]):
            out.append(NoteEv(a, b, n.midi, n.amp, n.conf))
        n_split += len(bounds) - 2
        prev_end = e
    return out, n_split, n_snap
