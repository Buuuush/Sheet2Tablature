"""Liste de lecture : segments de mesures dans l'ordre ou on les joue, deduits des reprises et des voltas.

Le fichier TablEdit d'origine (« Scottish... », format ancien) la stocke ainsi : une suite de couples (mesure de debut,
mesure de fin), chaque passage etant un couple a part. Ex. deux reprises de 8 mesures : [(1,8), (1,8), (9,16), (9,16)].
Les mesures sont numerotees a partir de 1 (anacrouse comprise). Les renvois (D.C., D.S.) ne sont pas depliés.
"""
from __future__ import annotations

from typing import List, Tuple


def _bracket_group(measures, i: int) -> Tuple[int, int]:
    """Indices (debut, fin) du groupe de voltas qui contient la mesure i (mesures consecutives sous une volta)."""
    a = i
    while a > 0 and measures[a - 1].volta_numbers:
        a -= 1
    b = i
    while b + 1 < len(measures) and measures[b + 1].volta_numbers:
        b += 1
    return a, b


def _passes(measures, i: int) -> int:
    """Nombre de passages d'une reprise dont la mesure i (sous volta ou non) porte la barre de fin :
    le plus grand entre le nombre ecrit (x2, x3...) et le plus grand numero de volta du groupe (1.3. / 2.4. -> 4)."""
    m = measures[i]
    n = int(m.repeat_end) if m.repeat_end else 1
    if m.volta_numbers:
        a, b = _bracket_group(measures, i)
        n = max([n] + [v for k in range(a, b + 1) for v in (measures[k].volta_numbers or [])])
    return n


def play_order(measures) -> List[Tuple[int, bool]]:
    """(indice 0-based, fin de passage ?) des mesures dans l'ordre de jeu ; fin de passage = barre de reprise de fin."""
    n = len(measures)
    seq: List[Tuple[int, bool]] = []
    i, start, current = 0, 0, 1                    # `current` = numero du passage dans la reprise en cours
    volta_played = False                           # la derniere mesure jouee etait-elle sous une volta ?
    guard = 0
    while i < n and guard < 10 * n + 50:
        guard += 1
        m = measures[i]
        if m.volta_numbers and current not in m.volta_numbers:
            i += 1                                  # mesure de volta qui ne se joue pas a ce passage
            continue
        if volta_played and not m.volta_numbers:
            current, start = 1, i                   # on sort des voltas vers l'avant : nouvelle section
        volta_played = bool(m.volta_numbers)
        if m.repeat_start and current == 1:
            start = i
        # derniere mesure d'un groupe de voltas sans barre de reprise ecrite (2.4.) : on reboucle quand meme
        # tant que le plus grand numero de volta n'est pas atteint
        implied = bool(m.volta_numbers) and not m.repeat_end and i + 1 < n and not measures[i + 1].volta_numbers \
            and current < _passes(measures, i)
        seq.append((i, bool(m.repeat_end) or implied))
        if m.repeat_end or implied:
            if current < _passes(measures, i):
                current += 1
                i = start
                volta_played = False                # un saut en arriere n'est pas une sortie de volta
                continue
            current, start = 1, i + 1
        i += 1
    return seq


def playlist(measures) -> List[Tuple[int, int]]:
    """Segments (debut, fin) 1-based : suites de mesures consecutives, un segment par passage."""
    out: List[Tuple[int, int]] = []
    closed = True                                   # le segment precedent est-il ferme (fin de passage) ?
    for idx, end_of_pass in play_order(measures):
        if out and not closed and idx + 1 == out[-1][1] + 1:
            out[-1] = (out[-1][0], idx + 1)
        else:
            out.append((idx + 1, idx + 1))
        closed = end_of_pass
    return out


def has_loops(measures) -> bool:
    return any(m.repeat_end or m.repeat_start for m in measures)
