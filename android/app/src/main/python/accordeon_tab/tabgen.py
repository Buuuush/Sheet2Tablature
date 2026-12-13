"""Production de la syntaxe Tabliato (`p6:8 t8':4. ~ ... C`) et du fichier projet .dtb."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
from xml.sax.saxutils import escape, quoteattr

from .model import Item, MeasureInfo, Piece, lily_dur
from .solver import MeasureLH, Solution


# ---------------------------------------------------------------------------
# Main droite
# ---------------------------------------------------------------------------
def _note_token(it: Item) -> str:
    dur = lily_dur(it.dur)
    if it.kind == "rest" or not it.buttons:
        return f"r:{dur}"
    sens = it.buttons[0].sens
    if len(it.buttons) == 1:
        tok = f"{it.buttons[0].tab}:{dur}"
    else:
        tok = f"{sens}<{' '.join(b.id for b in it.buttons)}>:{dur}"
    if it.tie_next and not it.grace:
        tok += " ~"
    return tok


def _rh_tokens(items: List[Item]) -> List[str]:
    out: List[str] = []
    i = 0
    while i < len(items):
        it = items[i]
        if it.grace:
            kind = it.grace
            group = []
            while i < len(items) and items[i].grace == kind:
                group.append(items[i])
                i += 1
            toks = " ".join(_note_token(g) for g in group if g.buttons)
            if toks:
                if len(group) > 1 and kind == "appoggiatura":
                    kind = "grace"
                out.append(f"\\{kind} {{ {toks} }}")
            continue
        if it.tuplet:
            a, n = it.tuplet
            group = []
            while i < len(items) and items[i].tuplet == it.tuplet and not items[i].grace and len(group) < a:
                group.append(items[i])
                i += 1
            out.append(f"\\tuplet {a}/{n} {{ " + " ".join(_note_token(g) for g in group) + " }")
            continue
        out.append(_note_token(it))
        i += 1
    return out


# ---------------------------------------------------------------------------
# Main gauche
# ---------------------------------------------------------------------------
def _lh_token(plan: Optional[MeasureLH]) -> str:
    if plan is None:
        return ""
    els = plan.elements
    slots = [e.slot for e in els if e.slot is not None]
    if not slots or any(not s.label for s in slots):
        # que des silences (anacrouse...) ou bouton introuvable
        return "[" + " ".join(f"r:{lily_dur(e.dur)}" if e.slot is None or not e.slot.label
                               else f"{e.slot.label}:{lily_dur(e.dur)}" for e in els) + "]"
    if plan.motif:
        labels = [s.label for s in slots]
        if all(l.lower() == labels[0].lower() for l in labels):
            return labels[0][0].upper() + labels[0][1:]
        if all(len(l) == 1 for l in labels):
            return "[" + " ".join(l.upper() if s.kind == "basse" else l.lower()
                                  for l, s in zip(labels, slots)) + "]"
    parts = []
    for e in els:
        if e.slot is None:
            parts.append(f"r:{lily_dur(e.dur)}")
        else:
            parts.append(f"{e.slot.label}:{lily_dur(e.dur)}")
    return "[" + " ".join(parts) + "]"


# ---------------------------------------------------------------------------
# Structure (reprises, voltas)
# ---------------------------------------------------------------------------
def plan_regions(measures: List[MeasureInfo], warn) -> list:
    regions: list = []
    plain: List[int] = []
    body: Optional[List[int]] = None
    alts: Optional[List[List[int]]] = None
    alt_ids: List[Optional[int]] = []
    times = 2

    def close_alts():
        nonlocal body, alts, alt_ids, times
        regions.append(("repeat", body, alts, max(times, len(alts))))
        body, alts, alt_ids, times = None, None, [], 2

    for i, m in enumerate(measures):
        if alts is not None and not m.volta_numbers:
            close_alts()
        if m.repeat_start:
            if body is not None:
                warn("Reprises imbriquees ou non fermees : structure aplatie.")
                plain.extend(body)
                body = None
            if plain:
                regions.append(("plain", plain))
                plain = []
            body = []
        if m.volta_numbers:
            if body is None:
                body, plain = plain, []
            if alts is None:
                alts, alt_ids = [], []
            if not alts or alt_ids[-1] != m.volta_id:
                alts.append([])
                alt_ids.append(m.volta_id)
            alts[-1].append(i)
            if m.repeat_end:
                times = max(times, m.repeat_end)
            continue
        (body if body is not None else plain).append(i)
        if m.repeat_end:
            if body is None:
                body, plain = plain, []
            regions.append(("repeat", body, [], max(2, m.repeat_end)))
            body = None
    if alts is not None:
        close_alts()
    if body is not None:
        plain = body + plain
    if plain:
        regions.append(("plain", plain))
    return regions


# ---------------------------------------------------------------------------
@dataclass
class TabResult:
    text: str
    motif_number: int
    time_sig: str


def generate_tab(sol: Solution, bars_per_line: int = 4, with_bass: bool = True) -> TabResult:
    piece = sol.piece
    by_measure: dict = {}
    for it in piece.items:
        by_measure.setdefault(it.measure, []).append(it)

    def measure_text(mi: int) -> str:
        m = piece.measures[mi]
        toks: List[str] = []
        if m.pickup:
            n = int(m.length * 16)
            ds = lily_dur(m.length) if m.length in _simple_set() else f"16*{n}"
            toks.append(f"\\partial {ds}")
        toks += _rh_tokens(by_measure.get(mi, []))
        if with_bass:
            lh = _lh_token(sol.measure_lh.get(mi))
            if lh:
                toks.append(lh)
        return " ".join(toks)

    regions = plan_regions(piece.measures, piece.warn)
    lines: List[str] = []
    count = 0
    n = len(piece.measures)

    from .marks import MARKS

    def marks_at(mi: int, where: str):
        return [kw for m_i, kw in piece.marks if m_i == mi and MARKS[kw][1] == where]

    emitted_after_pending: set = set()

    def emit(mi: int, indent: str, allow_break: bool = True):
        nonlocal count
        before = marks_at(mi, "avant")
        carried = marks_at(mi - 1, "apres") if (mi - 1) in emitted_after_pending else []
        if before and carried:                              # meme barre : une seule marque combinee
            lines.append(f"{indent}%mark:" + "+".join(carried + before))
        elif before:
            lines.append(f"{indent}%mark:" + "+".join(before))
        elif carried:
            lines.append(f"{indent}%mark:" + "+".join(carried))
        emitted_after_pending.discard(mi - 1)
        lines.append(indent + measure_text(mi))
        if marks_at(mi, "apres"):
            emitted_after_pending.add(mi)
        count += 1
        if allow_break and bars_per_line and count % bars_per_line == 0 and mi != n - 1:
            lines.append("")
            lines.append(indent + "\\break")
            lines.append("")

    for region in regions:
        if region[0] == "plain":
            for k, mi in enumerate(region[1]):
                emit(mi, "", allow_break=(k < len(region[1]) - 1))
        else:
            _, body, alts, times = region
            lines.append(f"\\repeat volta {times}")
            lines.append("{")
            for k, mi in enumerate(body):
                emit(mi, "  ", allow_break=(k < len(body) - 1 or bool(alts) is False and False))
            if not alts:
                lines.append("}")
            else:
                lines.append("}")
                lines.append("\\alternative")
                lines.append("{")
                for grp in alts:
                    kw_list = marks_at(grp[0], "avant") + (marks_at(grp[0] - 1, "apres") if (grp[0] - 1) in emitted_after_pending else [])
                    emitted_after_pending.discard(grp[0] - 1)
                    pre = ("%mark:" + "+".join(kw_list) + " ") if kw_list else ""        # a l'interieur de l'accolade
                    lines.append("  { " + pre + " ".join(measure_text(mi) for mi in grp) + " }" if pre else
                                 "  {" + " ".join(measure_text(mi) for mi in grp) + "}")
                    if marks_at(grp[-1], "apres"):
                        emitted_after_pending.add(grp[-1])
                    count += len(grp)
                lines.append("}")
    for mi in sorted(emitted_after_pending):
        lines.append("%mark:" + "+".join(marks_at(mi, "apres")))
    lines.append("")
    lines.append('\\bar "|."')
    text = "\n".join(lines).strip() + "\n"
    return TabResult(text, sol.motif_number if sol.motif_number is not None else -1, piece.time_sig)


def _simple_set():
    from .model import _LILY_BY_QL
    return set(_LILY_BY_QL)


# ---------------------------------------------------------------------------
def build_dtb(tab: TabResult, piece: Piece, accordion_key: str, *, title="", subtitle="",
              composer="", poet="", tagline="\\tabliato") -> str:
    """Fichier projet Tabliato (.dtb, XML)."""
    attrs = {
        "system": "cadb", "title": title or piece.title, "accordion": accordion_key,
        "rythm": "B a a ", "tagline": tagline, "motif": str(tab.motif_number),
        "subtitle": subtitle, "composer": composer or piece.composer, "displayFingering": "auto",
        "poet": poet, "key": piece.key_lily, "tempo": piece.tempo, "instrument": "", "time": tab.time_sig,
    }
    props = " ".join(f"{k}={quoteattr(v)}" for k, v in attrs.items())
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<tabliato>\n'
            f"    <propertie {props}/>\n"
            f"    <tabulature>{escape(tab.text)}</tabulature>\n"
            "    <lyric></lyric>\n</tabliato>\n")
