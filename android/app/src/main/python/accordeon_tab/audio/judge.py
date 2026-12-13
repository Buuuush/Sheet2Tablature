"""Juge SANS reference : ecoute l'audio d'origine et note une transcription, pour mesurer l'effet d'un reglage au lieu de le deviner.

Principe : l'audio est analyse INDEPENDAMMENT des detecteurs qui ont produit la transcription (CQT + somme harmonique, pas pYIN ni Basic Pitch) ;
a chaque instant on sait quelle hauteur le spectre soutient le mieux, si le son est « pitche », et ou sont les attaques. On compare ensuite la transcription a ces
observations :
  * hauteur_juste     : part des instants transcrits ou la note est la hauteur la mieux soutenue (ou soutenue a >= 80 % de la meilleure) ;
                        sinon l'erreur est classee : demi_ton, octave, autre ;
  * couverture        : part des instants clairement « pitches » (voix, instrument) qui ont une note ;
  * parasites         : part des instants transcrits ou l'audio n'a pas de son pitche ;
  * attaques          : part des attaques nettes sur du son pitche qui demarrent une note ; debuts_soutenus = part des debuts de note justifies par une attaque
                        ou un changement de hauteur ;
  * instabilite       : notes qui oscillent d'un demi-ton (A B A) = vibrato mal segmente ; fragmentation = notes de moins de 100 ms.
La note globale (0-100) est une moyenne ponderee de ces composantes : son CLASSEMENT est fiable (valide sur audio synthetique, voir tests), pas sa valeur absolue.
LIMITES : le juge est lui-meme un detecteur de hauteur ; sur du chant tres vibre, a plusieurs voix, ou avec un accompagnement dominant, il peut se tromper.
Il ne remplace pas une partition de reference ni l'oreille.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

HOP = 256
MIDI_LO, MIDI_HI = 40, 82                 # candidats E2 .. A#5
HARM_W = (1.0, 0.7, 0.5, 0.35)            # poids des harmoniques 1..4
HARM_OFF = tuple(12.0 * np.log2(h) for h in (1, 2, 3, 4))
PLAUSIBLE_MIN = 0.45                      # hauteur « plausible » : vrai pic du spectre soutenu a >= 45 % du meilleur candidat (polyphonie : voix + bourdon)
PEAKINESS_MIN = 2.5                       # hauteur « nette » : meilleur candidat >= 2,5 x la mediane des candidats
GATE_DB = 40.0                            # silence : plus de 40 dB sous les passages forts
WEIGHTS = {"hauteur": 0.33, "couverture": 0.20, "parasites": 0.10, "attaques": 0.09, "debuts": 0.18, "stabilite": 0.10}


@dataclass
class Evidence:
    sr: int
    n: int
    best: np.ndarray          # hauteur la mieux soutenue par trame (midi entier)
    hbest: np.ndarray         # son soutien
    H: np.ndarray             # (candidats, trames)
    pitched: np.ndarray       # bool : son pitche net
    peak: np.ndarray          # nettete de la hauteur (meilleur candidat / mediane des candidats)
    loud: np.ndarray          # bool : au-dessus du seuil de silence
    att_t: np.ndarray         # instants des attaques
    att_rise: np.ndarray      # montee d'energie (dB)

    @property
    def duration(self) -> float:
        return self.n * HOP / self.sr


def analyze_audio(y, sr: int) -> Evidence:
    import librosa

    from .melody import acoustic_attacks
    C = np.abs(librosa.cqt(y, sr=sr, hop_length=HOP, fmin=librosa.midi_to_hz(36), n_bins=168, bins_per_octave=24))
    Mx = np.maximum(np.maximum(C[:-2], C[1:-1]), C[2:])                 # tolerance au vibrato : +-1 case (+-50 cents) ; Mx[k] regarde la case k+1
    cands = np.arange(MIDI_LO, MIDI_HI + 1)
    H = np.zeros((len(cands), C.shape[1]), dtype=np.float32)
    for i, p in enumerate(cands):
        for w, off in zip(HARM_W, HARM_OFF):
            b = int(round(2 * (p + off - 36)))
            if 1 <= b <= C.shape[0] - 2:
                H[i] += w * Mx[b - 1]
    best_i = H.argmax(axis=0)
    hbest = H[best_i, np.arange(H.shape[1])]
    med = np.median(H, axis=0) + 1e-9
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=HOP)[0]
    n = min(len(rms), H.shape[1])
    db = 20 * np.log10(rms[:n] + 1e-6)
    loud = db > (np.percentile(db, 95) - GATE_DB)
    peak = (hbest[:n] / med[:n]).astype(np.float32)
    pitched = loud & (peak > PEAKINESS_MIN)
    at, ar = acoustic_attacks(y, sr)
    return Evidence(sr, n, cands[best_i[:n]], hbest[:n], H[:, :n], pitched, peak, loud, at, ar)


def frames_of(notes, n: int, sr: int) -> np.ndarray:
    """notes [(debut s, fin s, midi)] -> hauteur par trame (-1 = rien)."""
    tm = -np.ones(n, dtype=int)
    for s, e, m in sorted(notes):
        a, b = int(s * sr / HOP), int(e * sr / HOP)
        tm[max(0, a):max(0, min(n, b))] = int(m)
    return tm


@dataclass
class Window:
    t0: float
    t1: float
    score: float
    metrics: Dict[str, float]


@dataclass
class JudgeResult:
    name: str
    score: float
    metrics: Dict[str, float]
    errors: Dict[str, float]
    windows: List[Window] = field(default_factory=list)
    n_notes: int = 0
    warnings: List[str] = field(default_factory=list)
    short: Dict[str, float] = field(default_factory=dict)       # plausibilite des notes courtes (< 120 ms) vs longues

    def text(self, top: int = 6) -> str:
        m, e = self.metrics, self.errors
        lines = [f"[{self.name}] NOTE {self.score:.0f}/100  ({self.n_notes} notes)",
                 f"   hauteur juste {m['hauteur']:.0%} (erreurs : demi-ton {e['demi_ton']:.0%}, octave {e['octave']:.0%}, autre {e['autre']:.0%}) | "
                 f"couverture {m['couverture']:.0%} | parasites {1 - m['parasites']:.0%} | attaques retrouvees {m['attaques']:.0%}",
                 f"   notes qui oscillent d'un demi-ton {m['oscillation']:.1%} | notes < 100 ms {m['fragmentation']:.0%} | debuts justifies {m['debuts_soutenus']:.0%}"]
        if self.short:
            lines.append(f"   notes < 120 ms : {self.short['part']:.0%} des notes, plausibles a {self.short['plausible_courtes']:.0%} contre {self.short['plausible_longues']:.0%} pour les notes plus longues")
        for w_ in self.warnings:
            lines.append("   /!\\ " + w_)
        if self.windows:
            ws = sorted(self.windows, key=lambda w: w.score)[:top]
            lines.append("   fenetres les plus faibles : " + " ; ".join(f"{int(w.t0 // 60)}:{int(w.t0 % 60):02d}-{int(w.t1 // 60)}:{int(w.t1 % 60):02d} -> {w.score:.0f}" for w in ws))
        return "\n".join(lines)


def _metrics(ev: Evidence, notes, lo: int, hi: int, tm: np.ndarray, starts: np.ndarray, exact_all: np.ndarray) -> Tuple[Dict[str, float], Dict[str, float]]:
    sl = slice(lo, hi)
    tm_w, best, pit, loud = tm[sl], ev.best[sl], ev.pitched[sl], ev.loud[sl]
    on = tm_w >= 0
    both = on & pit
    n_on, n_both, n_pit = int(on.sum()), int(both.sum()), int(pit.sum())
    exact = exact_all[sl] & both
    good = float(exact.sum() / n_both) if n_both else 0.0
    diff = (tm_w - best)
    wrong = both & ~exact
    demi = float((wrong & (np.abs(diff) == 1)).sum() / n_both) if n_both else 0.0
    octv = float((wrong & (diff % 12 == 0)).sum() / n_both) if n_both else 0.0
    autre = max(0.0, 1.0 - good - demi - octv) if n_both else 0.0
    coverage = float(both.sum() / n_pit) if n_pit else 1.0
    soundless = ~(loud[:len(tm_w)] & (ev.peak[sl] > 1.8))                                      # ni son, ni son un tant soit peu pitche
    spurious_frames = float((on & soundless).sum() / n_on) if n_on else 0.0                  # part des instants transcrits sans son pitche
    # attaques : instants (en trames absolues) dans la fenetre
    t_lo, t_hi = lo * HOP / ev.sr, hi * HOP / ev.sr
    sel = (ev.att_t >= t_lo) & (ev.att_t < t_hi) & (ev.att_rise >= 4.0)
    att_ok = att_n = 0
    for t in ev.att_t[sel]:
        f = int(t * ev.sr / HOP)
        if not (0 <= f < ev.n) or not ev.pitched[max(0, f - 3):f + 8].any():
            continue
        att_n += 1
        if starts.size and np.min(np.abs(starts - t)) <= 0.08:
            att_ok += 1
    att_rec = att_ok / att_n if att_n else 1.0
    ws = [s for s in starts if t_lo <= s < t_hi]
    sup = 0
    for s in ws:
        f = int(s * ev.sr / HOP)
        near_att = ev.att_t.size and np.min(np.abs(ev.att_t - s)) <= 0.08
        a, b = max(0, f - 6), min(ev.n - 1, f + 6)
        changed = ev.pitched[a] and ev.pitched[b] and abs(int(ev.best[b]) - int(ev.best[a])) >= 1
        sup += bool(near_att or changed)
    sup_frac = sup / len(ws) if ws else 1.0
    nn = [(s, e, m) for s, e, m in notes if t_lo <= s < t_hi]
    osc = 0
    for a, b, c in zip(nn, nn[1:], nn[2:]):
        if abs(b[2] - a[2]) == 1 and c[2] == a[2] and (c[1] - a[0]) < 0.6:
            osc += 1
    osc_rate = osc / len(nn) if nn else 0.0
    frag = sum(1 for s, e, m in nn if e - s < 0.10) / len(nn) if nn else 0.0
    nosound_all = ~(ev.loud & (ev.peak > 1.8))
    ghost = 0                                                                              # notes posees (surtout) sur du silence ou du son non pitche
    for s_, e_, _m in nn:
        a_, b_ = int(s_ * ev.sr / HOP), max(int(s_ * ev.sr / HOP) + 1, int(e_ * ev.sr / HOP))
        if nosound_all[a_:b_].mean() > 0.6:
            ghost += 1
    spurious = ghost / len(nn) if nn else 0.0
    stability = max(0.0, 1.0 - 4.0 * osc_rate - 0.5 * max(0.0, frag - 0.15))
    # justesse PAR NOTE : une note est juste si au moins la moitie de ses instants pitches portent la bonne hauteur (compte les notes breves fausses)
    note_ok = note_n = 0
    for s_, e_, _m in nn:
        a_, b_ = int(s_ * ev.sr / HOP), max(int(s_ * ev.sr / HOP) + 1, int(e_ * ev.sr / HOP))
        pit_ = ev.pitched[a_:b_]
        if pit_.sum() >= 2:
            note_n += 1
            note_ok += bool(exact_all[a_:b_][pit_].mean() >= 0.5)
    note_good = note_ok / note_n if note_n else good
    comp = {"hauteur": 0.5 * good + 0.5 * note_good, "couverture": coverage, "parasites": 1.0 - spurious, "attaques": att_rec, "debuts": sup_frac, "stabilite": stability}
    metrics = {**comp, "hauteur_instants": good, "hauteur_notes": note_good, "oscillation": osc_rate, "fragmentation": frag, "debuts_soutenus": sup_frac, "couverture_brute": coverage, "instants_sans_son": spurious_frames, "n_pitched": float(n_pit), "n_both": float(n_both)}
    return metrics, {"demi_ton": demi, "octave": octv, "autre": autre}


def score_of(comp: Dict[str, float]) -> float:
    return 100.0 * sum(WEIGHTS[k] * comp[k] for k in WEIGHTS)


def judge(ev: Evidence, notes: List[Tuple[float, float, int]], name: str = "", window: float = 10.0) -> JudgeResult:
    """`notes` : [(debut s, fin s, midi)] en temps reels."""
    notes = sorted((float(s), float(e), int(m)) for s, e, m in notes)
    tm = frames_of(notes, ev.n, ev.sr)
    starts = np.array([s for s, _, _ in notes])
    valid = (tm >= MIDI_LO) & (tm <= MIDI_HI)
    sup = np.zeros(ev.n, dtype=np.float32)
    idx = np.nonzero(valid)[0]
    sup[idx] = ev.H[tm[idx] - MIDI_LO, idx]
    strict_all = valid & ((tm == ev.best) | (sup >= 0.8 * ev.hbest))
    lo_n = np.zeros(ev.n, dtype=np.float32)                              # voisins +-1 demi-ton : la note doit etre un VRAI pic (pas le flanc d'un autre)
    hi_n = np.zeros(ev.n, dtype=np.float32)
    lo_n[idx] = ev.H[np.maximum(tm[idx] - 1 - MIDI_LO, 0), idx]
    hi_n[idx] = ev.H[np.minimum(tm[idx] + 1 - MIDI_LO, ev.H.shape[0] - 1), idx]
    is_peak = (sup >= lo_n) & (sup >= hi_n)
    exact_all = strict_all | (valid & is_peak & (sup >= PLAUSIBLE_MIN * ev.hbest))
    m, e = _metrics(ev, notes, 0, ev.n, tm, starts, exact_all)
    nb = int((ev.pitched & (tm >= 0)).sum())
    m['hauteur_stricte'] = float((strict_all & ev.pitched).sum() / nb) if nb else 0.0
    res = JudgeResult(name, score_of(m), m, e, n_notes=len(notes))
    # bourdon / accompagnement dominant : une meme hauteur qui tient plusieurs secondes d'affilee (une melodie, elle, change toutes les ~0,5 s)
    share = _held_share(ev)
    res.metrics["part_hauteur_tenue"] = share
    if share > 0.50:
        res.warnings.append(f"une meme hauteur domine l'audio en tenant plus de 1,5 s d'affilee sur {share:.0%} du temps (bourdon, instrument grave ou accompagnement fort) : "
                            f"la justesse des hauteurs est SOUS-ESTIMEE, seul le classement entre versions est utilisable")
    # notes courtes : sont-elles plausibles autant que les autres ?
    sh_ok = sh_n = lg_ok = lg_n = 0
    for s_, e_, _m in notes:
        a_, b_ = int(s_ * ev.sr / HOP), max(int(s_ * ev.sr / HOP) + 1, int(e_ * ev.sr / HOP))
        pit_ = ev.pitched[a_:b_]
        if pit_.sum() < 2:
            continue
        ok_ = bool(exact_all[a_:b_][pit_].mean() >= 0.5)
        if e_ - s_ < 0.12:
            sh_n += 1
            sh_ok += ok_
        else:
            lg_n += 1
            lg_ok += ok_
    if sh_n and lg_n:
        res.short = {"part": sh_n / (sh_n + lg_n), "plausible_courtes": sh_ok / sh_n, "plausible_longues": lg_ok / lg_n}
    step = int(window * ev.sr / HOP)
    for lo in range(0, ev.n - step // 2, step):
        hi = min(ev.n, lo + step)
        wm, _ = _metrics(ev, notes, lo, hi, tm, starts, exact_all)
        if wm["n_pitched"] >= 0.15 * (hi - lo):                  # fenetre avec assez de son pitche pour juger
            res.windows.append(Window(lo * HOP / ev.sr, hi * HOP / ev.sr, score_of(wm), wm))
    return res


def _held_share(ev: Evidence, min_len: float = 1.5, gap: int = 4) -> float:
    """Part des instants pitches qui appartiennent a une suite de >= `min_len` s dominee par la MEME classe de hauteur (tolere de courts trous)."""
    pc = np.where(ev.pitched, ev.best % 12, -1)
    n = len(pc)
    held = np.zeros(n, dtype=bool)
    i = 0
    need = int(min_len * ev.sr / HOP)
    while i < n:
        if pc[i] < 0:
            i += 1
            continue
        j, last, miss = i, i, 0
        while j < n and miss <= gap:
            if pc[j] == pc[i]:
                last, miss = j, 0
            else:
                miss += 1
            j += 1
        if last - i + 1 >= need:
            held[i:last + 1] = True
        i = max(i + 1, last + 1)
    return float((held & ev.pitched).sum() / max(1, ev.pitched.sum()))


def notes_from_events(path: Path, which: str = "tablature") -> List[Tuple[float, float, int]]:
    """`melodie` : detection (instants reels) ; `tablature` : notes quantifiees telles qu'on les entend dans _ecoute (instants de la grille)."""
    d = json.loads(Path(path).read_text(encoding="utf8"))
    if which == "melodie":
        return [(a, b, c) for a, b, c, _ in d["melody"]]
    if "quant_real" not in d:
        raise ValueError(f"{path} : pas de « quant_real » (relancer la conversion avec la version actuelle) ; utilisez --quoi melodie")
    return [(a, b, c) for a, b, c in d["quant_real"]]
