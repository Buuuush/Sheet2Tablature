"""Coherence d'octave de la melodie (erreur de cle, de « 8 » sous la cle ou de lecture OMR).

Octaves usuelles : 4, 5, 6 (midi 60-95). Trois controles, du plus global au plus local :
  1. decalage global : mediane < 60 ou >= 84 -> on decale d'une octave si cela met plus de notes dans 4-6 ;
  2. note isolee : les deux sauts voisins depassent 9 demi-tons, du meme cote, et un decalage d'octave les ramene sous 5
     (seulement si ces cas sont tres rares : s'ils se repetent, ce sont des sauts voulus) ;
  3. avertissement pour les notes restant en octave 3 ou plus grave, ou tres aigues.
"""
from __future__ import annotations

from statistics import median
from typing import List

from .model import Piece

LOW, HIGH = 60, 96                  # octaves 4, 5, 6


def _notes(piece: Piece):
    return [it for it in piece.items if it.kind == "note" and not it.grace and it.midis]


def _usual(items, shift: int = 0) -> int:
    return sum(1 for it in items for m in it.midis if LOW <= m + shift < HIGH)


def _systems(piece: Piece):
    """Notes regroupees par systeme (retour a la ligne lu dans le MusicXML) ; liste vide si l'information manque."""
    if not any(m.new_system for m in piece.measures[1:]):
        return []
    sys_of, cur = {}, 0
    for k, m in enumerate(piece.measures):
        if k and m.new_system:
            cur += 1
        sys_of[m.index] = cur
    groups = [[] for _ in range(cur + 1)]
    for it in _notes(piece):
        groups[sys_of.get(it.measure, 0)].append(it)
    return [g for g in groups if g]


def _check_systems(piece: Piece) -> List[str]:
    """Mediane par systeme : un systeme dont la mediane s'ecarte d'environ une octave de celle des AUTRES systemes, et
    qui entre dans les octaves 4-6 une fois decale, est ramene a l'octave des autres (au moins 4 systemes et 24 notes)."""
    groups = _systems(piece)
    if len(groups) < 4 or sum(len(g) for g in groups) < 24:      # trop peu de matiere pour conclure (lecture partielle)
        return []
    msgs: List[str] = []
    for g in groups:
        others = [m for o in groups if o is not g for it in o for m in it.midis]
        mine = [m for it in g for m in it.midis]
        if len(mine) < 6 or len(others) < 20:
            continue
        diff = median(mine) - median(others)
        if abs(diff) < 10:
            continue
        sh = -12 if diff > 0 else 12
        if abs(median(mine) + sh - median(others)) < abs(diff) - 6 and _usual(g, sh) >= _usual(g):
            for it in g:
                it.midis = [m + sh for m in it.midis]
            msgs.append(f"Un systeme (mesure {g[0].measure + 1} et suivantes) decale de {sh // 12:+d} octave(s) : sa mediane "
                        f"s'ecartait d'une octave de celle des autres systemes (cle mal lue ?) - a verifier.")
    return msgs


def check_octaves(piece: Piece) -> List[str]:
    msgs: List[str] = []
    items = _notes(piece)
    if not items:
        return msgs
    if piece.rh_octave_change:
        # clef avec « 8 » : l'octave est voulue, on garde les hauteurs sonnantes (choix de l'utilisateur)
        lo = min(m for it in items for m in it.midis)
        msgs.append(f"Clef avec « 8 » : hauteurs sonnantes conservees (note la plus grave : midi {lo}) ; aucune correction d'octave.")
        return msgs
    # 1. decalage global
    med = median(m for it in items for m in it.midis)
    for shift in ((12,) if med < LOW else (-12,) if med >= 84 else ()):
        if _usual(items, shift) > _usual(items):
            for it in piece.items:
                it.midis = [m + shift for m in it.midis]
            msgs.append(f"Melodie decalee de {shift // 12:+d} octave(s) : la plupart des notes etaient hors des octaves 4 a 6 "
                        f"(cle avec « 8 » ? erreur de lecture ?) - a verifier.")
            break
    # 1 bis. systeme entier a une autre octave que les autres (cle mal lue sur une seule ligne de la partition)
    msgs += _check_systems(piece)
    # 2. note isolee (candidates collectees d'abord : un motif voulu se repete, une erreur de lecture est rare)
    fixed = 0
    singles = _notes(piece)
    cands = []
    for i in range(1, len(singles) - 1):
        it, prev, nxt = singles[i], singles[i - 1], singles[i + 1]
        if len(it.midis) != 1 or not prev.midis or not nxt.midis:
            continue
        m, p, n = it.midis[0], prev.midis[-1], nxt.midis[0]
        d1, d2 = m - p, m - n
        if abs(d1) > 9 and abs(d2) > 9 and d1 * d2 > 0:
            for sh in (-12, 12):
                if abs(d1 + sh) < 5 and abs(d2 + sh) < 5:
                    cands.append((it, m, sh))
                    break
    if len(cands) <= max(2, int(0.03 * len(singles))):
        for it, m, sh in cands:
            it.midis = [m + sh]
            it.fixes.append(f"octave {sh // 12:+d} (note isolee)")
            fixed += 1
    if fixed:
        msgs.append(f"{fixed} note(s) isolee(s) a plus d'une octave de leurs voisines ramenee(s) a l'octave voisine "
                    f"(erreur de lecture probable) - a verifier.")
    # 3. notes restant hors des octaves usuelles
    items = _notes(piece)
    low = sum(1 for it in items for m in it.midis if m < LOW)
    high = sum(1 for it in items for m in it.midis if m >= HIGH)
    if low:
        msgs.append(f"{low} note(s) en octave 3 ou plus grave : a verifier (normal, ou erreur de cle / de lecture).")
    if high:
        msgs.append(f"{high} note(s) tres aigue(s) (octave 7 ou plus) : a verifier.")
    return msgs
