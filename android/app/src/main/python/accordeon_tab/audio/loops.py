"""Consensus sur les boucles (TODO_AUDIO M1).

La musique de danse est faite de phrases jouees plusieurs fois. Une note ratee dans une passe est souvent presente dans les autres :
en alignant les passes et en votant note par note, le bruit s'annule et les notes manquantes sont recuperees. Le resultat est un
« squelette » du theme (et non le jeu exact du musicien) : les mesures ou les passes divergent (variations) sont SIGNALEES, jamais effacees en silence.

Les notes sont deja quantifiees (`QNote.pos` en pulsations) : on travaille sur des cases (mesure, position dans la mesure en 1/d de pulsation).
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Set, Tuple

from .rhythm import QNote

MIN_NOTES = 16
MIN_SIMILARITY = 0.25          # similarite de la meilleure periode (Jaccard moyen entre mesures a une periode d'ecart)
MIN_CONTRAST = 0.15            # ... et ecart minimal a la mediane des autres periodes (sinon : hasard)
MAX_PERIOD = 32                # en mesures
MIN_PASSES = 3                 # passes minimales pour preferer un multiple de la plus petite periode
UPGRADE_TOLERANCE = 0.03       # ecart de similarite tolere entre une periode et son multiple (bruit d'echantillonnage)


@dataclass
class LoopInfo:
    applied: bool = False
    reason: str = ""                       # pourquoi rien n'a ete fait (si applied est False)
    period: int = 0                        # en mesures
    passes: int = 0
    similarity: float = 0.0
    contrast: float = 0.0
    before: int = 0                        # notes avant / apres
    after: int = 0
    recovered: int = 0                     # notes ajoutees (absentes de la passe, presentes dans les autres)
    dropped: int = 0                       # notes retirees (minoritaires)
    octave_fixed: int = 0                  # notes dont l'octave a ete corrigee par le vote
    variations: List[int] = field(default_factory=list)     # numeros de mesure (1 = premiere mesure apres la phase) ou les passes divergent
    agreement: Dict[int, float] = field(default_factory=dict)   # mesure -> similarite de cette passe au consensus (0..1)

    def summary(self) -> str:
        if not self.applied:
            return f"Consensus des boucles non applique ({self.reason})."
        s = (f"Consensus des boucles : phrase de {self.period} mesures lue {self.passes} fois (similarite {self.similarity:.0%}) ; "
             f"{self.recovered} note(s) recuperee(s), {self.dropped} ecartee(s), {self.octave_fixed} octave(s) corrigee(s) par vote.")
        if self.variations:
            shown = ", ".join(str(m) for m in self.variations[:12])
            s += f" Mesures ou les passes DIVERGENT (variation du musicien, ou lecture douteuse) : {shown}{' ...' if len(self.variations) > 12 else ''}."
        return s


def _measure_of(pos: float, phase: float, n_beats: int) -> int:
    return int(math.floor((pos - phase) / n_beats + 1e-9))


def signatures(qnotes: List[QNote], n_beats: int, phase: float, d: int) -> Dict[int, Set[Tuple[int, int]]]:
    """mesure -> { (case, classe de hauteur) } ; la classe de hauteur rend la comparaison insensible aux erreurs d'octave."""
    sig: Dict[int, Set[Tuple[int, int]]] = {}
    for q in qnotes:
        m = _measure_of(q.pos, phase, n_beats)
        g = int(round((q.pos - phase - m * n_beats) * d))
        sig.setdefault(m, set()).add((g, q.midi % 12))
    return sig


def detect_period(sig: Dict[int, Set[Tuple[int, int]]], m_lo: int, m_hi: int,
                  max_period: int = MAX_PERIOD) -> Tuple[int, float, float]:
    """Plus petite periode (en mesures) dont la similarite est proche du maximum. Retourne (periode, similarite, contraste) ; periode 0 si aucune."""
    n = m_hi - m_lo + 1
    scores: Dict[int, float] = {}
    for L in range(2, min(max_period, n // 2) + 1):
        sims = []
        for m in range(m_lo, m_hi + 1 - L):
            a, b = sig.get(m), sig.get(m + L)
            if a and b:
                sims.append(len(a & b) / len(a | b))
        if len(sims) >= max(2, L // 2):
            scores[L] = sum(sims) / len(sims)
    if not scores:
        return 0, 0.0, 0.0
    best = max(scores.values())
    ordered = sorted(scores.values())
    median = ordered[len(ordered) // 2]
    if best < MIN_SIMILARITY or best - median < MIN_CONTRAST:
        return 0, best, best - median
    period = min(L for L, v in scores.items() if v >= 0.9 * best)
    # Une petite periode peut n'etre que la moitie d'une vraie phrase dont les deux moities different par un detail (fin de la 1re / 2e passe) :
    # la retenir effacerait ce detail au vote. On prend donc le plus grand MULTIPLE qui explique aussi bien les donnees (a la tolerance du bruit
    # pres), pourvu qu'il reste au moins MIN_PASSES passes pour voter.
    for mult in range(2, n // (MIN_PASSES * period) + 1 if n >= MIN_PASSES * period else 1):
        cand = period * mult
        if cand in scores and scores[cand] >= scores[period] - UPGRADE_TOLERANCE:
            period = cand
    return period, scores[period], scores[period] - median


def apply_consensus(qnotes: List[QNote], n_beats: int, phase: float, d: int, time_of: Callable[[float], float],
                    mode: str = "auto", min_share: float = 0.5) -> Tuple[List[QNote], LoopInfo]:
    """Remplace la suite de notes par le theme consensuel repete sur la meme duree. `mode` : « auto » ou « non ».

    Une note est gardee si elle est presente dans au moins `min_share` des passes qui couvrent sa mesure (ex-aequo gardes : une note ratee
    dans une seule passe est ainsi recuperee). Hauteur : vote sur la classe de hauteur puis sur l'octave.
    """
    info = LoopInfo(before=len(qnotes), after=len(qnotes))
    if mode == "non":
        info.reason = "desactive (--boucles non)"
        return qnotes, info
    if len(qnotes) < MIN_NOTES:
        info.reason = "trop peu de notes"
        return qnotes, info
    notes = sorted(qnotes, key=lambda q: q.pos)
    sig = signatures(notes, n_beats, phase, d)
    m_lo, m_hi = min(sig), max(sig)
    period, sim, contrast = detect_period(sig, m_lo, m_hi)
    info.similarity, info.contrast = sim, contrast
    if period == 0:
        info.reason = f"aucune repetition nette (similarite {sim:.0%})"
        return qnotes, info
    P = period

    # cases : (mesure dans la boucle, case) -> [(passe, note)]
    cells: Dict[Tuple[int, int], List[Tuple[int, QNote]]] = {}
    for q in notes:
        m = _measure_of(q.pos, phase, n_beats)
        g = int(round((q.pos - phase - m * n_beats) * d))
        cells.setdefault((m % P, g), []).append((m // P, q))
    covered: Dict[int, Set[int]] = {s_: set() for s_ in range(P)}
    for m in range(m_lo, m_hi + 1):
        covered[m % P].add(m // P)
    info.passes = max(len(v) for v in covered.values())
    if info.passes < 2:
        info.reason = "moins de deux passes"
        return qnotes, info

    median_midi = sorted(q.midi for q in notes)[len(notes) // 2]
    chosen: Dict[int, List[Tuple[int, QNote, float, Set[int]]]] = {s_: [] for s_ in range(P)}   # slot -> [(case, note, partage, passes)]
    octave_fixed = 0
    for (slot, g), items in sorted(cells.items()):
        K = len(covered[slot])
        passes_here = {c for c, _ in items}
        share = len(passes_here) / K
        if share + 1e-9 < min_share:
            continue
        w: Dict[int, float] = {}
        for _, q in items:
            w[q.midi % 12] = w.get(q.midi % 12, 0.0) + max(q.amp, 1e-3) * max(q.conf, 0.05)
        pc = max(w, key=lambda k: (w[k], -k))
        same = [q for _, q in items if q.midi % 12 == pc]
        counts = Counter(q.midi for q in same)
        midi = max(counts, key=lambda mi: (counts[mi], -abs(mi - median_midi)))
        octave_fixed += sum(1 for q in same if q.midi != midi)
        durs = sorted(q.dur for q in same)
        rep = QNote(0.0, durs[len(durs) // 2], midi, sum(q.amp for q in same) / len(same), 0.0, min(1.0, share + 0.25))
        chosen[slot].append((g, rep, share, passes_here))

    # fusion des quasi-doublons (meme classe de hauteur, cases voisines) puis monophonie
    for slot, lst in chosen.items():
        lst.sort(key=lambda t: t[0])
        merged: List[Tuple[int, QNote, float, Set[int]]] = []
        for g, rep, share, ps in lst:
            if merged and abs(g - merged[-1][0]) <= 1 and rep.midi % 12 == merged[-1][1].midi % 12:
                if share > merged[-1][2]:
                    merged[-1] = (g, rep, share, ps)
                continue
            merged.append((g, rep, share, ps))
        chosen[slot] = merged

    out: List[QNote] = []
    recovered = 0
    first_pos, last_pos = notes[0].pos, notes[-1].pos              # on n'invente rien avant la levee ni apres la derniere note observee
    orig_by_pass: Dict[Tuple[int, int, int], int] = {}          # (passe, slot, case) -> present
    for (slot, g), items in cells.items():
        for c, _ in items:
            orig_by_pass[(c, slot, g)] = 1
    emitted_keys: Set[Tuple[int, int, int]] = set()
    for c in range(m_lo // P, m_hi // P + 1):
        for slot in range(P):
            m = c * P + slot
            if not (m_lo <= m <= m_hi):
                continue
            lst = chosen[slot]
            for k, (g, rep, _share, _ps) in enumerate(lst):
                pos = phase + m * n_beats + g / d
                if pos < first_pos - 1e-9 or pos > last_pos + 1e-9:
                    continue
                nxt = phase + m * n_beats + lst[k + 1][0] / d if k + 1 < len(lst) else None
                dur = rep.dur if nxt is None else min(rep.dur, max(1.0 / d, nxt - pos))
                out.append(QNote(pos, dur, rep.midi, rep.amp, float(time_of(pos)), rep.conf))
                emitted_keys.add((c, slot, g))
                if (c, slot, g) not in orig_by_pass:
                    recovered += 1
    dropped_orig = sum(1 for k in orig_by_pass if k not in emitted_keys)

    # mesures « variation » : pour chaque emplacement de la boucle, similarite (Jaccard) de chaque passe au consensus ; une passe est signalee
    # si elle s'ecarte nettement des AUTRES passes du meme emplacement (une lecture uniformement bruitee n'est donc pas signalee partout)
    per_pass: Dict[Tuple[int, int], Set[Tuple[int, int]]] = {}
    for (slot, g), items in cells.items():
        for c, q in items:
            per_pass.setdefault((c, slot), set()).add((g, q.midi % 12))
    for slot in range(P):
        K = len(covered[slot])
        cons = {(g, rep.midi % 12) for g, rep, _sh, _ps in chosen[slot]}
        if K < 2 or not cons:
            continue
        jac = {c: len(per_pass.get((c, slot), set()) & cons) / len(per_pass.get((c, slot), set()) | cons) for c in covered[slot]}
        typical = sorted(jac.values())[len(jac) // 2]
        info_slot = sum(jac.values()) / K
        for c, j in jac.items():
            info.agreement[c * P + slot + 1] = j          # mesure 1 = celle qui commence a `phase` (la levee porte le numero 0)
            if j < typical - 0.25 and j < 0.6 or info_slot < 0.4:
                info.variations.append(c * P + slot + 1)
    info.variations = sorted(set(info.variations))
    out.sort(key=lambda q: q.pos)
    info.applied, info.period, info.after = True, P, len(out)
    info.recovered, info.dropped, info.octave_fixed = recovered, dropped_orig, octave_fixed
    return out, info

