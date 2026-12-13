"""Reparation de rythmes mal lus par l'OMR.

Principe : les durees d'une mesure doivent faire la longueur de la mesure. Quand ce n'est pas le cas, on
cherche, par programmation dynamique, la combinaison de corrections la plus plausible :
  * peu de changements (doubler / diviser par deux / ajouter ou retirer un point) ;
  * des figures qui tombent la ou on les attend (noires sur les temps, pas a cheval entre deux temps).
On s'en sert aussi pour choisir la signature rythmique quand l'OMR l'a mal lue (9/8 lu 6/8...).
"""
from __future__ import annotations

from fractions import Fraction
from typing import Dict, List, Optional, Tuple

from .model import is_simple

_HALF, _ONE = Fraction(1, 2), Fraction(1)


def meter_info(time_sig: str) -> Tuple[Fraction, Fraction, bool]:
    """(longueur de mesure, longueur d'un temps, compose ?) en noires."""
    num, den = (int(x) for x in time_sig.split("/"))
    nominal = Fraction(num * 4, den)
    compound = den >= 8 and num >= 6 and num % 3 == 0
    beat = Fraction(3, 2) if compound else Fraction(4, den)
    return nominal, beat, compound


def _grid_penalty(onset: Fraction, dur: Fraction, beat: Fraction, compound: bool) -> float:
    """Penalite si la figure ne tombe pas la ou on l'attend."""
    on_beat = (onset % beat) == 0
    p = 0.0
    if compound:
        if dur >= _ONE and not on_beat:               # noire, noire pointee... doivent partir d'un temps
            p += 2.0
        if dur > beat and not on_beat:
            p += 1.0
    else:
        if dur >= _ONE and onset.denominator != 1:   # noire ou plus : sur un temps entier
            p += 2.0
        elif dur >= Fraction(2) and onset % 1 != 0:
            p += 1.0
    return p


def _candidates(d: Fraction) -> List[Tuple[Fraction, float]]:
    out = [(d, 0.0)]
    for nd, c in ((d / 2, 1.0), (d * 2, 1.2), (d * Fraction(3, 2), 1.4), (d * Fraction(2, 3), 1.4)):
        if is_simple(nd):
            out.append((nd, c))
    return out


def repair_durations(durs: List[Fraction], nominal: Fraction, beat: Fraction, compound: bool,
                     max_cost: float = 7.0) -> Optional[Tuple[List[Fraction], float]]:
    """Cherche les durees corrigees dont la somme vaut `nominal`. None si pas de solution raisonnable."""
    n = len(durs)
    if n == 0 or n > 24:
        return None
    # etats : instant -> (cout, choix)
    states: Dict[Fraction, Tuple[float, tuple]] = {Fraction(0): (0.0, ())}
    for _i, d in enumerate(durs):
        new: Dict[Fraction, Tuple[float, tuple]] = {}
        for t, (cost, path) in states.items():
            for nd, c in _candidates(d):
                nt = t + nd
                if nt > nominal:
                    continue
                total = cost + c + _grid_penalty(t, nd, beat, compound)
                if total > max_cost:
                    continue
                if nt not in new or total < new[nt][0]:
                    new[nt] = (total, path + (nd,))
        states = new
        if not states:
            return None
    if nominal not in states:
        return None
    cost, path = states[nominal]
    return list(path), cost


def measure_cost(durs: List[Fraction], nominal: Fraction, beat: Fraction, compound: bool) -> float:
    """Cout de reparation d'une mesure (0 si deja correcte et bien placee)."""
    if sum(durs) == nominal:
        # somme juste : penalite d'alignement seulement
        t, p = Fraction(0), 0.0
        for d in durs:
            p += _grid_penalty(t, d, beat, compound)
            t += d
        return p * 0.5
    res = repair_durations(durs, nominal, beat, compound)
    return res[1] + 1.0 if res else 12.0


_CANDIDATE_METERS = ["2/4", "3/4", "4/4", "5/4", "6/4", "8/4", "3/8", "6/8", "9/8", "12/8", "2/2", "3/2"]


_BY_SUM = {Fraction(3, 2): ["3/8"], Fraction(2): ["2/4", "4/8", "1/2"], Fraction(3): ["3/4", "6/8"],
           Fraction(4): ["4/4", "2/2"], Fraction(9, 2): ["9/8"], Fraction(5): ["5/4"],
           Fraction(6): ["6/4", "12/8", "3/2"], Fraction(7): ["7/4"], Fraction(8): ["8/4", "4/2"],
           Fraction(7, 2): ["7/8"], Fraction(5, 2): ["5/8"]}


def meter_from_sums(measure_durs: List[List[Fraction]], read_ts: Optional[str]) -> Optional[str]:
    """Signature deduite de la plus grande somme de mesure qui revient souvent (>= 25 % des mesures).

    Les erreurs de l'OMR font surtout *perdre* des notes (mesures trop courtes) ; une somme longue qui se
    repete est donc fiable. A longueur egale (3/4 ou 6/8, 4/4 ou 2/2) la signature lue est conservee.
    """
    body = measure_durs[1:-1] if len(measure_durs) > 4 else measure_durs
    counts: Dict[Fraction, int] = {}
    for d in body:
        if d:
            counts[sum(d)] = counts.get(sum(d), 0) + 1
    need = max(2, int(0.25 * len(body) + 0.999))
    frequent = [q for q, c in counts.items() if c >= need and q in _BY_SUM or (c >= need and q.denominator in (1, 2))]
    if not frequent:
        return None
    q = max(frequent)
    options = _BY_SUM.get(q)
    if options is None:
        options = [f"{int(q)}/4"] if q.denominator == 1 else [f"{int(q * 2)}/8"]
    if read_ts in options:
        return read_ts
    return options[0]


def choose_meter(measure_durs: List[List[Fraction]], read_ts: Optional[str]) -> Tuple[str, Dict[str, float]]:
    """Choisit la signature qui explique le mieux les mesures (cout total minimal).

    `read_ts` (lue par l'OMR) est favorisee a egalite ; elle n'est remplacee que si une autre
    signature explique nettement mieux les mesures.
    """
    by_sum = meter_from_sums(measure_durs, read_ts)
    if by_sum:
        return by_sum, {by_sum: 0.0}
    body = [d for d in measure_durs[1:-1]] or measure_durs        # 1re/derniere mesures peuvent etre partielles
    scores: Dict[str, float] = {}
    cands = list(_CANDIDATE_METERS)
    if read_ts and read_ts not in cands:
        cands.append(read_ts)
    for ts in cands:
        nominal, beat, compound = meter_info(ts)
        total = sum(measure_cost(d, nominal, beat, compound) for d in body if d)
        # prior : la signature lue gagne a egalite
        scores[ts] = total / max(len(body), 1) - (0.4 if ts == read_ts else 0.0)
    best = min(scores, key=lambda k: scores[k])
    return best, scores
