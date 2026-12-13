"""Harmonisation automatique (utilisee uniquement si la partition n'a ni main gauche ni symboles d'accords).

Un seul calcul du score « accord <-> melodie » (`chord_fit`) et des accords forts d'une tonalite (`strong_chords`) sert
a `auto_harmonize` (Viterbi sur toute la piece) et a `fill_harmony_gaps` (mesures sans accord). Les poids des notes sont
calcules en UN passage sur les notes (`_note_weights`), et non plus un passage par mesure.
"""
from __future__ import annotations

from fractions import Fraction
from typing import Dict, List, Optional, Tuple

from .keyboard import Keyboard
from .model import Harmony, Piece

_LILY_PC = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}

# Mesures que l'on coupe en deux demi-mesures (un changement d'accord possible a mi-mesure) : 4/4, 2/2 et les mesures
# composees binaires (6/8, 12/8, ou l'accord change a la pulsation pointee). Les autres (3/4, 9/8, 2/4...) gardent un accord par mesure.
SPLITTABLE = {"4/4", "2/2", "6/8", "12/8"}
MID_MEASURE_CHANGE = -5.0        # surcout d un changement d accord a mi-mesure : il faut une amelioration TRES nette (sinon l harmonisation fragmente)


def tonic_pc(key_lily: str) -> int:
    """Classe de hauteur de la tonique d'une tonalite LilyPond (« g \\major », « ees \\major », « es \\major »...)."""
    name = key_lily.split()[0]
    pc = _LILY_PC[name[0]]
    flats = 1 if name in ("es", "as") else name.count("es")        # « es » = mi bemol, « as » = la bemol (graphies neerlandaises)
    return (pc + name.count("is") - flats) % 12


def _candidates(kb: Keyboard) -> List[Tuple[int, str]]:
    seen: List[Tuple[int, str]] = []
    for b in kb.lh:
        if b.kind == "accord" and (b.root_pc, b.quality) not in seen:
            seen.append((b.root_pc, b.quality))
    return seen


def strong_chords(tonic: int, minor: bool, relative: bool = True) -> Dict[int, float]:
    """Bonus des accords « forts » de la tonalite : I, IV, V (et, si `relative`, vi en majeur / III en mineur)."""
    strong = {tonic: 0.6, (tonic + 5) % 12: 0.4, (tonic + 7) % 12: 0.5}
    if relative:
        strong[(tonic + (3 if minor else 9)) % 12] = 0.2
    return strong


def chord_fit(weights: Dict[int, Fraction], root: int, quality: str) -> float:
    """Adequation duree-ponderee d'un accord avec des notes (plus grand = mieux)."""
    total = sum(weights.values()) or Fraction(1)
    third = 3 if quality == "min" else 4
    tones = {root: 2.0, (root + third) % 12: 1.5, (root + 7) % 12: 1.5}
    return sum(float(d / total) * tones.get(pc, -1.2) * 4 for pc, d in weights.items())


def _note_weights(piece: Piece) -> Dict[int, List[Tuple[Fraction, int, Fraction]]]:
    """index de mesure -> [(debut, classe de hauteur, duree)] ; un seul parcours des notes de la piece."""
    out: Dict[int, List[Tuple[Fraction, int, Fraction]]] = {}
    for it in piece.items:
        if it.kind != "note" or it.grace:
            continue
        lst = out.setdefault(it.measure, [])
        for mid in it.midis:
            lst.append((it.start, mid % 12, it.sounding))
    return out


def _sum_weights(notes: List[Tuple[Fraction, int, Fraction]], lo: Optional[Fraction] = None,
                 hi: Optional[Fraction] = None) -> Dict[int, Fraction]:
    w: Dict[int, Fraction] = {}
    for start, pc, dur in notes:
        if (lo is None or start >= lo) and (hi is None or start < hi):
            w[pc] = w.get(pc, Fraction(0)) + dur
    return w


def _measure_weights(piece: Piece, mi: int) -> Dict[int, Fraction]:
    """Poids des classes de hauteur d'UNE mesure (conserve pour compatibilite ; preferer _note_weights pour tout un morceau)."""
    return _sum_weights(_note_weights(piece).get(mi, []))


def auto_harmonize(piece: Piece, kb: Keyboard, split_measures: bool = True) -> List[Harmony]:
    """Accords choisis par Viterbi (adequation a la melodie + lissage + role tonal), un par mesure, et deux en 4/4 ou 6/8
    quand la melodie y gagne nettement (`split_measures`)."""
    cands = _candidates(kb)
    if not cands or not piece.measures:
        return []
    tonic = tonic_pc(piece.key_lily)
    minor = "minor" in piece.key_lily
    strong = strong_chords(tonic, minor, relative=True)
    notes = _note_weights(piece)

    # segments : (mesure, debut absolu, premier segment de la mesure ?)
    segs: List[Tuple[int, Fraction, bool, Dict[int, Fraction]]] = []
    for m in piece.measures:
        nm = notes.get(m.index, [])
        if split_measures and not m.pickup and m.time_sig in SPLITTABLE and m.length >= m.nominal:
            mid = m.start + m.length / 2
            segs.append((m.index, m.start, True, _sum_weights(nm, None, mid)))
            segs.append((m.index, mid, False, _sum_weights(nm, mid, None)))
        else:
            segs.append((m.index, m.start, True, _sum_weights(nm)))

    scores: List[List[float]] = []
    for _, _, _, w in segs:
        row = []
        for root, q in cands:
            s = chord_fit(w, root, q) + strong.get(root, 0.0)
            if (q == "min") == minor and root == tonic:
                s += 0.3
            row.append(s)
        scores.append(row)

    def trans(a: int, b: int, same_measure: bool) -> float:
        if a == b:
            return 0.0
        base = -0.3 if (cands[a][0] - cands[b][0]) % 12 == 7 else -0.6     # quinte descendante (V->I...) un peu moins chere
        return base + (MID_MEASURE_CHANGE if same_measure else 0.0)

    n_c = len(cands)
    best: List[List[Tuple[float, int]]] = [[(scores[0][c], -1) for c in range(n_c)]]
    for i in range(1, len(segs)):
        same = segs[i][0] == segs[i - 1][0]
        cur = []
        for c in range(n_c):
            bp, bs = max(((p, best[-1][p][0] + trans(p, c, same)) for p in range(n_c)), key=lambda x: x[1])
            cur.append((bs + scores[i][c], bp))
        best.append(cur)
    c = max(range(n_c), key=lambda k: best[-1][k][0])
    path = [c]
    for i in range(len(segs) - 1, 0, -1):
        c = best[i][c][1]
        path.append(c)
    path.reverse()

    harm: List[Harmony] = []
    prev: Optional[int] = None
    for (_, start, first, _), ci in zip(segs, path):
        if first or ci != prev:                    # un accord par mesure, plus un a mi-mesure seulement s'il change
            root, q = cands[ci]
            harm.append(Harmony(start, root, q, "auto"))
        prev = ci
    return harm


# ---------------------------------------------------------------------------
def fill_harmony_gaps(piece: Piece, kb: Keyboard, margin: float = 1.2) -> int:
    """Complete les mesures sans symbole d'accord (lecture OCR incomplete).

    Pour chaque mesure sans accord a son debut : on garde l'accord precedent s'il convient a la melodie,
    sinon on prend le meilleur accord du clavier. Retourne le nombre d'accords ajoutes.
    """
    cands = _candidates(kb)
    tonic = tonic_pc(piece.key_lily)
    strong = strong_chords(tonic, "minor" in piece.key_lily, relative=False)
    notes = _note_weights(piece)
    hs = sorted(piece.harmonies, key=lambda h: h.start)
    added: List[Harmony] = []
    for m in piece.measures:
        if m.pickup:
            continue
        if any(m.start - Fraction(1, 64) <= h.start < m.start + Fraction(1, 64) for h in hs + added):
            continue
        if any(m.start < h.start < m.start + m.length for h in hs):
            continue                      # un accord arrive plus tard dans la mesure : on ne touche pas
        prev_l = [h for h in hs + added if h.start < m.start]
        prev = max(prev_l, key=lambda h: h.start) if prev_l else None
        w = _sum_weights(notes.get(m.index, []))
        if not w:
            continue
        best = max(cands, key=lambda c: chord_fit(w, c[0], c[1]) + strong.get(c[0], 0.0))
        best_score = chord_fit(w, best[0], best[1]) + strong.get(best[0], 0.0)
        if prev is not None:
            prev_score = chord_fit(w, prev.root_pc, prev.quality or "maj") + strong.get(prev.root_pc, 0.0)
            if best_score < prev_score + margin:
                continue                  # l'accord precedent convient : on le laisse se poursuivre
        added.append(Harmony(m.start, best[0], best[1], "auto-gap"))
    piece.harmonies = sorted(hs + added, key=lambda h: h.start)
    return len(added)
