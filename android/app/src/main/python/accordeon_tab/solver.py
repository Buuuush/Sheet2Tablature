"""Choix des boutons (main droite), du sens du soufflet et des basses/accords (main gauche).

Principe : une programmation dynamique (Viterbi) parcourt tous les instants ou quelque chose
commence (note de la main droite OU temps de la main gauche). L'etat est (sens, dernier bouton).
Le cout combine :
  * la place de la note (rangs 1 et 2 privilegies, rang 3 = dernier recours) ;
  * les deplacements de la main droite ;
  * les changements de sens du soufflet (on garde le sens precedent s'il n'y a pas de raison de changer) ;
  * la coherence avec la main gauche : l'accord/la basse voulus doivent exister dans le sens choisi,
    sinon on le remplace par un accord voisin (ex. C en tire -> G) avec une penalite ;
  * une note tenue (ou liee) interdit tout changement de sens pendant sa duree.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import product
from typing import Dict, List, Optional, Tuple

from .harmonize import auto_harmonize
from .keyboard import Button, Keyboard, LHButton, load_extended_chords, load_keyboard, load_motif_candidates, load_motifs, union_lily
from .model import Harmony, Item, Piece, ql_from_lily, split_duration

_EPS = Fraction(1, 64)


# ---------------------------------------------------------------------------
@dataclass
class Costs:
    reversal: float = 1.0
    move: float = 0.12
    row: float = 0.15
    rank2: float = 0.02
    rank3: float = 8.0
    lh: float = 1.0
    start_pull: float = 0.01
    mid_slot_reversal: float = 0.6   # inversion du soufflet hors d'un temps de main gauche
    extreme: float = 2.0             # boutons rares aux extremites : 10, 11, 10', 11'
    # --- vitesse : inverser le soufflet entre deux doubles-croches est bien plus penible qu'entre deux noires.
    # Le cout d'une inversion est multiplie par un facteur qui depend du temps (en secondes, donc du tempo) separant
    # les attaques : 1 pour `ref_note_s` (une noire a 100), plus pour un passage rapide, un peu moins pour une note longue.
    speed_weight: float = 0.5        # 0 = ancien comportement (cout fixe)
    ref_note_s: float = 0.6
    speed_cap: float = 5.0
    speed_floor: float = 0.6
    # --- capacite du soufflet : au-dela de `bellows_limit_s` secondes dans le meme sens, on paie `bellows_rate` par seconde
    bellows_limit_s: float = 12.0    # ~ une phrase de 5 mesures a 100 noires/min ; au-dela, le soufflet se vide
    bellows_rate: float = 0.2        # 5 s de trop = le prix d'une inversion
    bellows_bucket_s: float = 1.5    # finesse du suivi de la duree de la phrase (regroupe les etats voisins)


@dataclass
class Options:
    clavier: str = "auto"            # auto | 2 | 3 | cle JSON
    lh_mode: str = "motif"           # motif | explicit | none
    motif: Optional[int] = None
    auto_harmony: bool = True
    keyboards_file: Optional[str] = None
    costs: Costs = field(default_factory=Costs)


@dataclass
class Slot:
    """Un temps de main gauche (basse ou accord) a attribuer a un bouton."""
    measure: int
    start: Fraction
    dur: Fraction
    kind: str                         # 'basse' | 'accord'
    desired: Optional[Harmony]
    cost: Dict[str, Tuple[float, Optional[LHButton]]] = field(default_factory=dict)
    sens: str = ""
    label: str = ""
    substituted: bool = False


@dataclass
class LHElement:
    """Element du motif de main gauche d'une mesure : B (basse), a (accord) ou r (silence)."""
    letter: str
    dur: Fraction
    slot: Optional[Slot] = None


@dataclass
class MeasureLH:
    elements: List[LHElement]
    motif: bool                       # True si la mesure suit exactement le motif de la signature


@dataclass
class Solution:
    keyboard: Keyboard
    piece: Piece
    measure_lh: Dict[int, MeasureLH] = field(default_factory=dict)
    motif_number: Optional[int] = None
    stats: Dict[str, int] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Choix / adaptation du clavier
# ---------------------------------------------------------------------------
def _count_unplayable(piece: Piece, kb: Keyboard, shift: int = 0) -> int:
    return sum(1 for it in piece.items if it.kind == "note" and not it.grace
               for m in it.midis if not kb.can_play(m + shift))


def best_octave_shift(piece: Piece, kb: Keyboard) -> int:
    best, best_n = 0, _count_unplayable(piece, kb, 0)
    for sh in (-12, 12, -24, 24):
        n = _count_unplayable(piece, kb, sh)
        if n < best_n:
            best, best_n = sh, n
    return best


def select_keyboard(piece: Piece, requested: str = "auto", path: Optional[str] = None) -> Tuple[Keyboard, List[str]]:
    """Choisit le clavier. 'auto' : 2 rangs/8 basses si tout y est jouable, sinon 3 rangs/12 basses."""
    notes: List[str] = []
    if requested in ("2", "2_rangs", "2_rangs_8_basses"):
        return load_keyboard("2_rangs_8_basses", path), notes
    if requested in ("3", "3_rangs", "3_rangs_12_basses"):
        return load_keyboard("3_rangs_12_basses", path), notes
    if requested != "auto":
        return load_keyboard(requested, path), notes

    kb2, kb3 = load_keyboard("2_rangs_8_basses", path), load_keyboard("3_rangs_12_basses", path)
    shift2 = best_octave_shift(piece, kb2)
    bad2 = _count_unplayable(piece, kb2, shift2)
    roots2 = {b.root_pc for b in kb2.lh}
    roots3 = {b.root_pc for b in kb3.lh}
    missing_lh = sorted({h.root_pc for h in piece.harmonies if h.root_pc not in roots2 and h.root_pc in roots3})
    if bad2 == 0 and not missing_lh:
        return kb2, notes
    why = []
    if bad2:
        why.append(f"{bad2} note(s) non jouable(s) sur 2 rangs (alterations)")
    if missing_lh:
        names = ["Do", "Do#", "Re", "Mib", "Mi", "Fa", "Fa#", "Sol", "Sol#", "La", "Sib", "Si"]
        why.append("basses/accords absents du 8 basses : " + ", ".join(names[p] for p in missing_lh))
    notes.append("Clavier 3 rangs / 12 basses choisi automatiquement : " + " ; ".join(why) + ".")
    return kb3, notes


def fit_notes(piece: Piece, kb: Keyboard) -> List[str]:
    """Rend toutes les notes jouables : decalage d'octave global, puis par note, puis demi-ton voisin."""
    msgs: List[str] = []
    shift = best_octave_shift(piece, kb)
    if shift:
        for it in piece.items:
            it.midis = [m + shift for m in it.midis]
        msgs.append(f"Partition decalee de {shift // 12:+d} octave(s) pour entrer dans l'etendue du clavier.")
    cache: Dict[int, Tuple[int, str]] = {}
    for it in piece.items:
        if it.kind != "note":
            continue
        new = []
        for m in it.midis:
            if kb.can_play(m):
                new.append(m)
                continue
            if m not in cache:
                fixed = None
                for d in (12, -12, 24, -24):
                    if kb.can_play(m + d):
                        fixed = (m + d, f"octave {d // 12:+d}")
                        break
                if fixed is None:
                    for d in (-1, 1, -2, 2):
                        if kb.can_play(m + d):
                            fixed = (m + d, f"demi-ton {d:+d}")
                            break
                cache[m] = fixed or (m, "injouable")
            new.append(cache[m][0])
            it.fixes.append(cache[m][1])
        # supprime les doublons eventuels (accord ramene a une seule note)
        it.midis = sorted(set(new))
    kinds: Dict[str, int] = {}
    for it in piece.items:
        for f in it.fixes:
            kinds[f] = kinds.get(f, 0) + 1
    for k, n in kinds.items():
        if k == "injouable":
            msgs.append(f"{n} note(s) injouable(s) sur ce clavier (conservees telles quelles).")
        elif k.startswith("octave"):
            msgs.append(f"{n} note(s) hors etendue ramenee(s) a l'octave jouable ({k}).")
        else:
            msgs.append(f"{n} note(s) absente(s) du clavier remplacee(s) par la note voisine ({k}).")
    return msgs


# ---------------------------------------------------------------------------
# Main gauche : motifs et temps
# ---------------------------------------------------------------------------
def beat_length(time_sig: str) -> Fraction:
    num, den = (int(x) for x in time_sig.split("/"))
    if den == 8 and num >= 6 and num % 3 == 0:
        return Fraction(3, 2)
    return Fraction(4, den)


_COMPACT = {"0": "r", "1": "Bra", "2": "Brar", "3": "Brarar", "4": "B", "5": "a"}


def motif_elements(time_sig: str, number: int) -> Optional[List[Tuple[str, Fraction]]]:
    """Elements (lettre, duree) du motif, ou None si le motif ne convient pas a la mesure."""
    from .tab2ly import Motif, TabSyntaxError
    try:
        m = Motif(time_sig, number)
    except TabSyntaxError:
        return None
    return [(c, ql_from_lily(m.beat)) for c in m.compact]


def _pattern_elements(name: str, time_sig: str) -> List[Tuple[str, Fraction]]:
    """'3-3-2' -> B a a B a a B a (un element par temps ; B en tete de chaque groupe).
    Un groupe precede de « r » ('2-r2' -> B a r a) a sa basse absente : silence a la place de la basse, accord conserve."""
    beat = beat_length(time_sig)
    out: List[Tuple[str, Fraction]] = []
    for g in name.split("-"):
        first, n = ("r", int(g[1:])) if g.startswith("r") else ("B", int(g))
        out += [(first, beat)] + [("a", beat)] * (n - 1)
    return out


def _pattern_label(name: str) -> str:
    return " ".join(("(B)" if g.startswith("r") else "B") + "a" * (int(g.lstrip("r")) - 1) for g in name.split("-"))


def choose_patterns(piece: Piece, harmonies: List[Harmony], cands: Dict[str, list]) -> Dict[str, Tuple[str, List[Tuple[str, Fraction]]]]:
    """Pour chaque signature qui a des motifs candidats : motif caracteristique, sauf si un autre aligne bien mieux les
    changements d'accord (et, a egalite, les notes longues de la melodie) sur ses attaques. Le binaire n'est qu'un dernier recours."""
    out: Dict[str, Tuple[str, List[Tuple[str, Fraction]]]] = {}
    for ts, names in cands.items():
        ms = [m for m in piece.measures if m.time_sig == ts and not m.pickup and not m.is_partial]
        if not ms:
            continue
        scored = []
        for rank, name in enumerate(names):
            els = _pattern_elements(name, ts)
            if sum(d for _, d in els) != ms[0].nominal:
                continue
            attacks, t = set(), Fraction(0)
            for letter, d in els:
                if letter != "r":
                    attacks.add(t)
                t += d
            miss = good = longs = 0
            for m in ms:
                for h in harmonies:
                    off = h.start - m.start
                    if _EPS < off < m.nominal - _EPS:                      # changement d'accord en cours de mesure
                        if any(abs(off - a) < _EPS for a in attacks):
                            good += 1
                        else:
                            miss += 1
                for it in piece.items:
                    if it.measure == m.index and it.kind == "note" and not it.grace and not it.tie_prev and it.dur >= 2:
                        longs += any(abs((it.start - m.start) - a) < _EPS for a in attacks)
            scored.append((rank, name, els, miss, good, longs))
        if not scored:
            continue
        best_miss = min(s[3] for s in scored)
        ok = [s for s in scored if s[3] == best_miss]
        pick = max(ok, key=lambda s: (s[4], s[5], -s[0]))
        if scored[0][3] == best_miss and pick[4] == scored[0][4] and pick[5] <= scored[0][5] + 2:
            pick = scored[0]                                               # le motif caracteristique reste prioritaire
        out[ts] = (pick[1], pick[2])
    return out


def _generic_elements(nominal: Fraction, time_sig: str) -> List[Tuple[str, Fraction]]:
    beat = beat_length(time_sig)
    n = int(nominal / beat) if beat else 1
    n = max(n, 1)
    out = [("B", beat)] + [("a", beat)] * (n - 1)
    rest = nominal - beat * n
    if rest > 0:
        out.append(("r", rest))
    return out


def _harmony_lookup(harmonies: List[Harmony]):
    hs = sorted(harmonies, key=lambda h: h.start)
    starts = [h.start for h in hs]

    def at(t: Fraction) -> Optional[Harmony]:
        if not hs:
            return None
        i = bisect.bisect_right(starts, t + _EPS) - 1
        return hs[max(i, 0)]
    return at


def _is_relative_major(btn: LHButton, h: Harmony) -> bool:
    """Accord mineur (Em) joue avec l'accord majeur relatif (G) : meme basse, 2 notes communes sur 3."""
    return btn is not None and btn.kind == "accord" and h.quality == "min" and btn.quality == "maj" \
        and (btn.root_pc - h.root_pc) % 12 == 3


def _match_cost(btn: LHButton, kind: str, h: Harmony) -> float:
    q = h.quality
    third = 3 if q == "min" else 4
    want = {h.root_pc, (h.root_pc + third) % 12, (h.root_pc + 7) % 12}
    fifths = min((btn.root_pc - h.root_pc) % 12, (h.root_pc - btn.root_pc) % 12)
    if kind == "basse":
        if btn.root_pc == h.root_pc:
            return 0.0
        if btn.root_pc == (h.root_pc + 7) % 12:
            return 3.0           # basse sur la quinte : remplacement acceptable
        if btn.root_pc in want:
            return 4.5           # basse sur la tierce (Eb sous B7) : sonne faux, a eviter autant que possible
        return 6.0 + 0.2 * fifths
    if btn.root_pc == h.root_pc:
        return 0.0 if (q == "" or btn.quality == q) else 1.5
    if _is_relative_major(btn, h):
        return 0.2               # Em sans bouton mineur : accord de Sol majeur (usage habituel, cf. Em7 -> E + g)
    interval = (btn.root_pc - h.root_pc) % 12
    if interval == 7:            # dominante : remplacement le plus naturel (C -> G)
        return 2.9
    if interval == 5:            # sous-dominante
        return 3.2
    shared = len(btn.pcs & want)
    if shared >= 2:
        return 3.5 + 0.1 * fifths
    if shared == 1:
        return 5.0 + 0.1 * fifths
    return 7.0


def _extended_target(slot: Slot, cands: List[LHButton], d: str, rules) -> Optional[LHButton]:
    """Table des accords etendus (Dm7 -> D + f...) : bouton exact (ou bouton double) pour ce sens, sinon None."""
    h = slot.desired
    rule = rules.get((h.root_pc, h.ext)) if rules and h is not None and h.ext else None
    if not rule:
        return None
    if slot.kind == "basse":
        return next((b for b in cands if b.label == rule["basse"]), None)
    found = [next((b for b in cands if b.label == lab), None) for lab in rule["accords"]]
    parts = [b for b in found if b is not None]
    if not parts or len(parts) != len(found):
        return None
    if len(parts) == 1:
        return parts[0]
    return LHButton("+".join(rule["accords"]), "accord", d, parts[0].root_pc, parts[0].quality,
                    union_lily([p.lily for p in parts]))


BASS_REST_COST = 3.5     # une basse sur la tierce (cout 4,5) sonne faux : mieux vaut ne pas jouer de basse (silence, cout 3,5)


def _fill_slot_costs(slot: Slot, kb: Keyboard, rules=None) -> None:
    for d in ("p", "t"):
        cands = [b for b in kb.lh if b.kind == slot.kind and b.sens == d]
        exact = _extended_target(slot, cands, d, rules) if cands else None
        if exact is not None:
            slot.cost[d] = (0.0, exact)
            continue
        if slot.desired is None or not cands:
            slot.cost[d] = (0.0, cands[0] if cands else None)
            continue
        want = slot.desired
        if slot.kind == "basse" and want.bass_pc is not None and any(b.root_pc == want.bass_pc for b in cands):
            # accord a renversement (F/G) : la basse ecrite est jouee si ce bouton existe dans ce sens ; sinon fondamentale
            want = Harmony(want.start, want.bass_pc, want.quality, want.source)
        best = min(cands, key=lambda b: (_match_cost(b, slot.kind, want), b.label))
        c = _match_cost(best, slot.kind, want)
        if slot.kind == "basse" and c > BASS_REST_COST:
            slot.cost[d] = (BASS_REST_COST, None)          # ni racine ni quinte dans ce sens : pas de basse
        else:
            slot.cost[d] = (c, best)


def build_lh_plan(piece: Piece, kb: Keyboard, harmonies: List[Harmony], opts: Options,
                  motifs: Dict[str, str]) -> Tuple[Dict[int, MeasureLH], List[Slot], Optional[int], List[str]]:
    notes: List[str] = []
    at = _harmony_lookup(harmonies)
    plans: Dict[int, MeasureLH] = {}
    slots: List[Slot] = []
    first_motif: Optional[int] = None
    use_events = opts.lh_mode == "explicit" and piece.lh_events
    chosen = {} if opts.motif is not None else choose_patterns(piece, harmonies, load_motif_candidates(opts.keyboards_file))
    for ts, (name, _) in chosen.items():
        notes.append(f"Motif de basses {_pattern_label(name)} choisi pour la mesure {ts}.")

    for m in piece.measures:
        elements: List[LHElement] = []

        def mk(letter: str, start: Fraction, dur: Fraction, h: Optional[Harmony] = None) -> LHElement:
            if letter == "r":
                return LHElement("r", dur)
            s = Slot(m.index, start, dur, "basse" if letter == "B" else "accord", h if h else at(start))  # noqa: B023 - mk() est appelee dans le tour de boucle meme
            slots.append(s)
            return LHElement(letter, dur, s)

        if m.pickup:
            for d in split_duration(m.length):
                elements.append(LHElement("r", d))
            plans[m.index] = MeasureLH(elements, False)
            continue

        if m.is_partial:                    # derniere mesure raccourcie : une basse puis silence
            first = min(beat_length(m.time_sig), m.length)
            parts = split_duration(first)
            elements.append(mk("B", m.start, parts[0]))
            left = m.length - parts[0]
            for d in split_duration(left):
                elements.append(LHElement("r", d))
            plans[m.index] = MeasureLH(elements, False)
            continue

        if use_events:
            end = m.start + m.length
            evs = [e for e in piece.lh_events if m.start - _EPS <= e.start < end - _EPS]
            cursor = m.start
            for e in evs:
                if e.start > cursor + _EPS:
                    for d in split_duration(e.start - cursor):
                        elements.append(LHElement("r", d))
                dur = min(e.dur, end - e.start)
                parts = split_duration(dur) or [Fraction(1, 8)]
                elements.append(mk("B" if e.kind == "basse" else "a", e.start, parts[0], e.harmony))
                for d in parts[1:]:
                    elements.append(LHElement("r", d))
                cursor = e.start + sum(parts)
            if cursor < end - _EPS:
                for d in split_duration(end - cursor):
                    elements.append(LHElement("r", d))
            if not evs:
                elements = [LHElement("r", d) for d in split_duration(m.length)]
            plans[m.index] = MeasureLH(elements, False)
            continue

        if m.time_sig in chosen and m.length == m.nominal:
            t = m.start
            for letter, dur in chosen[m.time_sig][1]:
                elements.append(mk(letter, t, dur))
                t += dur
            plans[m.index] = MeasureLH(elements, False)
            continue
        number = opts.motif if opts.motif is not None else (
            int(motifs[m.time_sig]) if m.time_sig in motifs else None)
        els = motif_elements(m.time_sig, number) if number is not None else None
        is_motif = els is not None
        if els is None:
            if number is not None:
                notes.append(f"Motif {number} incompatible avec la mesure {m.time_sig} : motif generique utilise.")
            elif m.time_sig not in motifs:
                notes.append(f"Pas de motif de basses defini pour {m.time_sig} : motif generique B a a... utilise.")
            els = _generic_elements(m.nominal, m.time_sig)
        elif first_motif is None:
            first_motif = number
        t = m.start
        for letter, dur in els:
            elements.append(mk(letter, t, dur))
            t += dur
        plans[m.index] = MeasureLH(elements, is_motif)

    return plans, slots, first_motif, notes


# ---------------------------------------------------------------------------
# Programmation dynamique
# ---------------------------------------------------------------------------
@dataclass
class Cand:
    sens: str
    buttons: Tuple[Button, ...]
    cost: float
    x: float
    rank: float


@dataclass
class Chain:
    id: int
    items: List[Item]
    start: Fraction
    end: Fraction
    cands: List[Cand] = field(default_factory=list)


def _make_cands(chain: Chain, kb: Keyboard, c: Costs) -> None:
    midis = chain.items[0].midis
    for d in ("p", "t"):
        opts_per = [kb.buttons_for(mi, d) for mi in midis]
        if any(not o for o in opts_per):
            continue
        combos = list(product(*opts_per))
        scored = []
        for combo in combos:
            cost = sum(c.rank3 if b.rank == 3 else (c.rank2 if b.rank == 2 else 0.0) for b in combo)
            cost += sum(c.extreme for b in combo if b.rank < 3 and b.num >= 10)
            if len(combo) > 1:
                cost += 0.1 * (max(b.x for b in combo) - min(b.x for b in combo))
            scored.append(Cand(d, tuple(combo), cost,
                               sum(b.x for b in combo) / len(combo), sum(b.rank for b in combo) / len(combo)))
        scored.sort(key=lambda k: k.cost)
        chain.cands.extend(scored[:8])
    if not chain.cands and len(midis) > 1:
        # accord injouable dans un seul sens : on ne garde que la note la plus aigue (melodie)
        for it in chain.items:
            it.midis = [max(it.midis)]
        _make_cands(chain, kb, c)


def quarter_bpm(tempo: str) -> float:
    """'4=100' -> 100 ; '8=160' -> 80 ; '4.=60' -> 90 (noires par minute). 100 si le tempo est illisible."""
    import re
    m = re.match(r"^\s*(\d+)(\.?)\s*=\s*(\d+(?:\.\d+)?)", tempo or "")
    if not m or int(m.group(1)) == 0:
        return 100.0
    q = float(m.group(3)) * (4.0 / int(m.group(1))) * (1.5 if m.group(2) else 1.0)
    return min(300.0, max(30.0, q))


def reversal_cost(c: Costs, gap_s: float) -> float:
    """Cout d'une inversion du soufflet quand `gap_s` secondes separent les deux attaques (plus c'est rapide, plus c'est cher)."""
    if not c.speed_weight:
        return c.reversal
    f = 1.0 + c.speed_weight * (c.ref_note_s / max(gap_s, 0.05) - 1.0)
    return c.reversal * min(c.speed_cap, max(c.speed_floor, f))


def _trans(prev_dir: Optional[str], cand: Cand, last_cand: Optional[Cand], c: Costs, rev: float) -> float:
    cost = 0.0
    if prev_dir is not None and prev_dir != cand.sens:
        cost += rev
    if last_cand is not None:
        cost += c.move * abs(cand.x - last_cand.x) + c.row * abs(cand.rank - last_cand.rank)
    return cost


def solve(piece: Piece, opts: Optional[Options] = None) -> Solution:
    opts = opts or Options()
    cst = opts.costs
    motifs = load_motifs(opts.keyboards_file)
    from .octaves import check_octaves
    notes = check_octaves(piece)
    kb, kb_notes = select_keyboard(piece, opts.clavier, opts.keyboards_file)
    notes += kb_notes
    notes += fit_notes(piece, kb)

    # ---- harmonies ----
    harmonies = list(piece.harmonies)
    if opts.lh_mode != "none" and not harmonies and opts.auto_harmony:
        harmonies = auto_harmonize(piece, kb)
        piece.harmonies = harmonies
        piece.lh_source = "harmonisation automatique"
        notes.append("Aucune main gauche ni symbole d'accord dans la partition : harmonisation automatique "
                     "(un accord par mesure) - a verifier.")
    if opts.lh_mode != "none" and harmonies and opts.auto_harmony and not piece.chords_reliable and \
            all(h.source == "chord-symbol" for h in harmonies):
        from .harmonize import fill_harmony_gaps
        n_added = fill_harmony_gaps(piece, kb)
        if n_added:
            harmonies = list(piece.harmonies)
            notes.append(f"{n_added} mesure(s) sans symbole d'accord (lecture incomplete ?) : accord choisi "
                         f"d'apres la melodie - a verifier.")
    sol = Solution(kb, piece)
    sol.notes = notes

    slots: List[Slot] = []
    ext_rules: Dict[tuple, dict] = {}
    if opts.lh_mode != "none" and harmonies:
        sol.measure_lh, slots, sol.motif_number, more = build_lh_plan(piece, kb, harmonies, opts, motifs)
        sol.notes += list(dict.fromkeys(more))
        ext_rules = load_extended_chords(opts.keyboards_file)
        for s in slots:
            _fill_slot_costs(s, kb, ext_rules)

    # ---- chaines de notes ----
    chains: Dict[int, Chain] = {}
    for it in piece.items:
        if it.kind != "note" or it.grace:
            continue
        ch = chains.get(it.chain)
        if ch is None:
            chains[it.chain] = Chain(it.chain, [it], it.start, it.end)
        else:
            ch.items.append(it)
            ch.end = max(ch.end, it.end)
    chain_list = sorted(chains.values(), key=lambda k: k.start)
    for ch in chain_list:
        ch.items.sort(key=lambda i: i.start)
        _make_cands(ch, kb, cst)

    chain_at = {ch.start: ch for ch in chain_list}
    slot_at: Dict[Fraction, Slot] = {s.start: s for s in slots}
    times = sorted(set(chain_at) | set(slot_at))

    # Etat : (sens, derniere chaine de notes, tranche de debut de phrase). La « phrase » est la suite de notes dans un meme
    # sens ; sa duree (en secondes, donc liee au tempo) est penalisee au-dela de la capacite du soufflet. Une phrase deja
    # trop longue est ramenee a la tranche -1 : sa date de debut n'a plus d'influence sur le cout restant.
    State = Tuple[Optional[str], Optional[Tuple[int, int]], int]
    qbpm = quarter_bpm(piece.tempo)
    to_s = lambda q: float(q) * 60.0 / qbpm                                        # noqa: E731 - quarts de ronde -> secondes
    lim, rate, bk = cst.bellows_limit_s, cst.bellows_rate, cst.bellows_bucket_s
    prev: Dict[State, Tuple[float, Optional[State], Optional[float]]] = {(None, None, -1): (0.0, None, None)}
    hist: List[Dict[State, Tuple[float, Optional[State], Optional[float]]]] = []
    cand_of: Dict[Tuple[int, int], Cand] = {}
    chain_by_id: Dict[int, Chain] = {ch.id: ch for ch in chain_list}
    last_chain: Optional[Chain] = None
    t_prev_s = to_s(times[0]) if times else 0.0

    def run_pen(tr: Optional[float], t0: float, t1: float) -> float:
        """Surcout de capacite du soufflet sur [t0, t1] pour une phrase commencee a `tr` (None = deja au-dela de la limite)."""
        if tr is None:
            return rate * (t1 - t0)
        return rate * (max(0.0, t1 - tr - lim) - max(0.0, t0 - tr - lim))

    def canon(tr: Optional[float], t1: float) -> Optional[float]:
        return None if tr is None or t1 - tr > lim else tr

    def bucket(tr: Optional[float]) -> int:
        return -1 if tr is None else int(tr // bk)

    def lh_cost(slot: Optional[Slot], d: str) -> float:
        return slot.cost[d][0] * cst.lh if slot is not None and d in slot.cost else 0.0

    def put(new, d, ref, tr, cost, back):
        key: State = (d, ref, bucket(tr))
        if key not in new or cost < new[key][0]:
            new[key] = (cost, back, tr)

    for t in times:
        slot = slot_at.get(t)
        ch = chain_at.get(t)
        t_s = to_s(t)
        new: Dict[State, Tuple[float, Optional[State], Optional[float]]] = {}
        if ch is not None:
            for ci, cand in enumerate(ch.cands):
                cand_of[(ch.id, ci)] = cand
                own = cand.cost + lh_cost(slot, cand.sens) + (cst.start_pull if cand.sens == "t" else 0.0)
                for ps, (pc, _, ptr) in prev.items():
                    d0, ref0 = ps[0], ps[1]
                    last = cand_of.get(ref0) if ref0 else None
                    reverses = d0 is not None and d0 != cand.sens
                    gap = t_s - to_s(chain_by_id[ref0[0]].start) if ref0 else 99.0
                    c = pc + own + _trans(d0, cand, last, cst, reversal_cost(cst, gap))
                    if d0 is not None:
                        c += run_pen(ptr, t_prev_s, t_s)
                    if slots and slot is None and reverses:
                        c += cst.mid_slot_reversal
                    ntr = t_s if (d0 is None or reverses) else canon(ptr, t_s)
                    put(new, cand.sens, (ch.id, ci), ntr, c, ps)
            last_chain = ch
        elif last_chain is not None and last_chain.start < t < last_chain.end - _EPS:
            for ps, (pc, _, ptr) in prev.items():       # note tenue : sens impose
                d = ps[0]
                if d:
                    put(new, d, ps[1], canon(ptr, t_s), pc + lh_cost(slot, d) + run_pen(ptr, t_prev_s, t_s), ps)
                else:
                    put(new, d, ps[1], None, pc, ps)
        else:                                       # silence ou main gauche seule : sens libre
            for ps, (pc, _, ptr) in prev.items():
                gap = t_s - to_s(last_chain.start) if last_chain is not None else 99.0
                for d in ("p", "t"):
                    reverses = ps[0] not in (None, d)
                    c = pc + lh_cost(slot, d) + (reversal_cost(cst, gap) if reverses else 0.0)
                    if ps[0] is not None:
                        c += run_pen(ptr, t_prev_s, t_s)
                    ntr = t_s if (ps[0] is None or reverses) else canon(ptr, t_s)
                    put(new, d, ps[1], ntr, c, ps)
        if not new:                                  # securite
            new = {s_: (v[0], s_, v[2]) for s_, v in prev.items()}
        hist.append(new)
        prev = new
        t_prev_s = t_s

    # ---- retour arriere ----
    chosen: List[State] = []
    if hist:
        state = min(prev, key=lambda s_: prev[s_][0])
        for k in range(len(hist) - 1, -1, -1):
            chosen.append(state)
            state = hist[k][state][1]
        chosen.reverse()

    dir_changes = 0
    last_d = None
    run_start: Optional[float] = None
    runs: List[float] = []                                 # duree (s) de chaque phrase dans un meme sens
    for t, st in zip(times, chosen):
        d, ref = st[0], st[1]
        if d and d != last_d:
            if run_start is not None:
                runs.append(to_s(t) - run_start)
            run_start = to_s(t)
        if t in chain_at and ref is not None and ref[0] == chain_at[t].id:
            ch = chain_at[t]
            cand = ch.cands[ref[1]]
            for it in ch.items:
                it.buttons = list(cand.buttons)
        if t in slot_at and d:
            s = slot_at[t]
            cost, btn = s.cost[d]
            s.sens, s.label, s.substituted = d, (btn.label if btn else ""), cost > 0
        if d and last_d and d != last_d:
            dir_changes += 1
        last_d = d or last_d

    if run_start is not None and chain_list:
        runs.append(max(0.0, to_s(max(c_.end for c_ in chain_list)) - run_start))
    _assign_graces(piece, kb)

    # ---- statistiques / remarques ----
    rank3 = sum(1 for it in piece.items if it.buttons and any(b.rank == 3 for b in it.buttons))
    subs = [s for s in slots if s.substituted and s.sens and s.cost[s.sens][0] >= 2.5]
    qual = [s for s in slots if s.substituted and s.sens and 0 < s.cost[s.sens][0] < 2.5
            and not _is_relative_major(s.cost[s.sens][1], s.desired)]
    relmaj = [s for s in slots if s.substituted and s.sens and _is_relative_major(s.cost[s.sens][1], s.desired)]
    sol.stats = {
        "notes": sum(1 for it in piece.items if it.kind == "note" and not it.grace),
        "mesures": len(piece.measures),
        "changements_de_soufflet": dir_changes,
        "phrase_max_soufflet_s": round(max(runs), 1) if runs else 0.0,
        "phrases_soufflet_trop_longues": sum(1 for r in runs if r > lim),
        "boutons_3e_rangee": rank3,
        "temps_main_gauche": len(slots),
        "temps_main_gauche_remplaces": len(subs),
        "temps_main_gauche_qualite_differente": len(qual),
    }
    if subs:
        ex = []
        names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]
        for s in (x for x in subs[:4] if x.desired is not None):
            ex.append(f"mesure {piece.measures[s.measure].number}: {names[s.desired.root_pc]} -> {s.label or '(pas de basse)'}")
        sol.notes.append(f"{len(subs)} temps de main gauche remplaces par un accord voisin pour rester dans le sens "
                         f"du soufflet de la melodie (ex. {'; '.join(ex)}).")
    if qual:
        names = ["Do", "Do#", "Re", "Mib", "Mi", "Fa", "Fa#", "Sol", "Sol#", "La", "Sib", "Si"]
        kinds = sorted({f"{names[s.desired.root_pc]}{'m' if s.desired.quality == 'min' else ''} -> {s.label}"
                        for s in qual if s.desired is not None})
        sol.notes.append(f"{len(qual)} temps de main gauche dont la qualite (majeur/mineur) differe de celle du bouton "
                         f"du clavier ({', '.join(kinds[:4])}) : verifiez ces accords.")
    if relmaj:
        names = ["Do", "Do#", "Re", "Mib", "Mi", "Fa", "Fa#", "Sol", "Sol#", "La", "Sib", "Si"]
        kinds = sorted({f"{names[s.desired.root_pc]}m -> {s.label}" for s in relmaj if s.desired is not None})
        sol.notes.append(f"{len(relmaj)} temps de main gauche : accord mineur sans bouton mineur joue avec l'accord majeur "
                         f"relatif ({', '.join(kinds[:4])}), comme pour les accords de 7e (Em7 : basse E + accord g).")
    # extensions d'accord (7e, maj7, sus...) abandonnees : hors de la table, ou bouton absent dans le sens choisi
    dropped = []
    for s_ in slots:
        h_ = s_.desired
        if s_.kind != "accord" or h_ is None or not h_.ext or not s_.sens:
            continue
        cands_ = [b for b in kb.lh if b.kind == "accord" and b.sens == s_.sens]
        if _extended_target(s_, cands_, s_.sens, ext_rules) is None:
            dropped.append(s_)
    sol.stats["extensions_abandonnees"] = len(dropped)
    if dropped:
        nm = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]
        seen: Dict[str, str] = {}
        for s_ in dropped:
            h_ = s_.desired
            assert h_ is not None                       # `dropped` ne contient que des temps avec accord voulu (filtre ci-dessus)
            why = "hors table" if (h_.root_pc, h_.ext) not in ext_rules else \
                f"bouton absent en {'pousse' if s_.sens == 'p' else 'tire'}"
            seen.setdefault(f"{nm[h_.root_pc]}{'m' if h_.quality == 'min' and not h_.ext.startswith('m') else ''}{h_.ext}",
                            f"{s_.label or 'sans accord'} ({why}, mesure {piece.measures[s_.measure].number})")
        sol.notes.append(f"{len(dropped)} temps de main gauche : extension d'accord non jouee, remplacee par l'accord simple "
                         f"({'; '.join(f'{k} -> {v}' for k, v in list(seen.items())[:5])}).")
    if sol.stats["phrases_soufflet_trop_longues"]:
        sol.notes.append(f"{sol.stats['phrases_soufflet_trop_longues']} phrase(s) de plus de {lim:.0f} s dans le meme sens du soufflet "
                         f"(la plus longue : {sol.stats['phrase_max_soufflet_s']:.0f} s a {qbpm:.0f} noires/min) : "
                         f"prevoir une respiration (changement de sens) ; la melodie impose parfois ce sens.")
    if rank3:
        sol.notes.append(f"{rank3} note(s) jouee(s) sur la 3e rangee (alterations).")
    rare = sum(1 for it in piece.items if it.buttons and any(b.rank < 3 and b.num >= 10 for b in it.buttons))
    if rare:
        sol.notes.append(f"{rare} note(s) sur un bouton d'extremite (10, 11, 10', 11') : evite quand une autre option existait.")
    return sol


def _assign_graces(piece: Piece, kb: Keyboard) -> None:
    items = piece.items
    for idx, g in enumerate(items):
        if not g.grace:
            continue
        main = next((x for x in items[idx + 1:] if not x.grace and x.kind == "note" and x.buttons), None)
        if main is None:
            g.buttons = None
            continue
        ref = main.buttons[0]
        pick: List[Button] = []
        for mi in g.midis[:1]:
            opts = kb.buttons_for(mi, ref.sens) or kb.buttons_for(mi)
            if opts:
                pick.append(min(opts, key=lambda b: (3.0 if b.rank == 3 else 0.0) + abs(b.x - ref.x) * 0.1))
        g.buttons = pick or None
