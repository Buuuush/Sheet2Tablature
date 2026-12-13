"""Transpileur 'syntaxe Tabliato' -> code LilyPond.

LilyPond ne comprend pas la syntaxe de tablature de Tabliato (`p6:8 t8':4. C`, `[C c g]` ...) :
Tabliato est un logiciel C++/Qt qui la convertit en LilyPond avant compilation. Ce module reprend
la logique de ce convertisseur (processor.cpp / button.cpp / motif.cpp de Tabliato, GPL-3) pour
fonctionner sans l'interface graphique.

Sous-ensemble gere : boutons (p/t, rang ' et ''), accords <...>, silences, liaisons ~, basses
implicites (C), semi-explicites ([C c g]) et explicites ([C:4. r:4]), \\partial, \\repeat volta,
\\alternative, \\tuplet, \\break, \\bar, \\appoggiatura/\\acciaccatura/\\grace, commentaires %.
La saisie par noms de notes (g'4) de Tabliato n'est pas geree (inutile ici : on sort des boutons).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .keyboard import Keyboard

TEMPLATE = Path(__file__).parent / "templates" / "tabliato.ly"

# ---- expressions regulieres (reprises de syntaxanalyser.cpp) ----
BUTTON_RE = re.compile(r"\$?[ptPT]?(\d{1,2}'{0,2}){1}(:\d{0,2})?\.?((\\|-)\d)?~?")
REST_RE = re.compile(r"r(:?\d{1,2}\.?)?")
DIRECTION_RE = re.compile(r"[ptPT]")
IMPLICIT_BASS_RE = re.compile(r"^[a-gA-G]{1}[mb#]?(?:\+[a-gA-G]{1}[mb#]?)?$")
EXPLICIT_BASS_RE = re.compile(r"[a-gA-G]{1}[mb#]?(?:\+[a-gA-G]{1}[mb#]?)?:?\d{1,2}\.?~?")
OPEN_CHORD_RE = re.compile(r"[ptPT]?<")
CLOSE_CHORD_RE = re.compile(r">(:\d{1,2})?\.?~?")
COMMAND_RE = re.compile(r"\\\w+")


def _lily_mark(spec: str):
    from .marks import lily_mark
    return lily_mark(spec)
DURATION_RE = re.compile(r":(\d{1,2}\.?)")
NUM_BUTTON_RE = re.compile(r"[ptPT]?(\d{1,2}'{0,2})")
VALID_DURATIONS = {f"{n}{d}" for n in (1, 2, 4, 8, 16, 32) for d in ("", ".")}


class TabSyntaxError(ValueError):
    pass


def _duration_in_quarters(dur: str) -> float:
    dotted = dur.endswith(".")
    if dotted:
        dur = dur[:-1]
    v = 4.0 / float(dur)
    return v * 1.5 if dotted else v


# ---------------------------------------------------------------------------
class Motif:
    """Motif rythmique de la main gauche (cf. motif.cpp)."""
    _COMPACT = {"0": "r", "1": "Bra", "2": "Brar", "3": "Brarar", "4": "B", "5": "a"}

    def __init__(self, time_sig: str, number: int):
        self.compact = "".join(self._COMPACT[c] for c in str(number))
        num, den = (int(x) for x in time_sig.split("/"))
        n = len(self.compact)
        t = den / (num / n)
        if abs(t - 4) < 1e-6:
            self.beat = "4"
        elif abs(t - 8) < 1e-6:
            self.beat = "8"
        elif abs(t - 16) < 1e-6:
            self.beat = "16"
        elif abs(t - 16 / 3) < 1e-3:
            self.beat = "8."
        elif abs(t - 2) < 1e-6:
            self.beat = "2"
        else:
            raise TabSyntaxError(f"Le motif {number} ({self.compact}) est incompatible avec la mesure {time_sig}")
        self.elements = [f"{c}:{self.beat}" for c in self.compact]

    @classmethod
    def from_elements(cls, elements: List[str]) -> "Motif":
        m = cls.__new__(cls)
        m.compact = ""
        m.beat = ""
        m.elements = elements
        return m

    def decompact(self, text: str) -> List[str]:
        pattern = list(self.elements)
        tokens = text.split(" ")
        has_duration = ":" in text
        bass_only = text.upper() == text

        def up(s): return s[0].upper() + s[1:]

        if len(tokens) == 1:
            if EXPLICIT_BASS_RE.fullmatch(text) or REST_RE.fullmatch(text):
                return [text]
            out = []
            for el in pattern:
                letter, dur = el.split(":")
                if letter == "B":
                    out.append(up(text) + ":" + dur)
                elif letter == "a":
                    out.append(text.lower() + ":" + dur)
                else:
                    out.append(el)
            return out
        if not has_duration and not bass_only:          # semi-explicite : A a c
            out, j = [], 0
            for el in pattern:
                letter, dur = el.split(":")
                if letter == "r":
                    out.append(el)
                elif j < len(tokens):
                    out.append((up(tokens[j]) if letter == "B" else tokens[j].lower()) + ":" + dur)
                    j += 1
                else:
                    raise TabSyntaxError(f"[{text}] n'est pas conforme au motif rythmique")
            if j != len(tokens):
                raise TabSyntaxError(f"[{text}] n'est pas conforme au motif rythmique")
            return out
        if not has_duration and bass_only:               # semi-explicite : A C  (une basse par temps)
            out, j = [], -1
            for el in pattern:
                letter, dur = el.split(":")
                if letter == "r":
                    out.append(el)
                    continue
                if letter == "B":
                    j += 1
                if j < 0 or j >= len(tokens):
                    raise TabSyntaxError(f"[{text}] n'est pas conforme au motif rythmique")
                out.append((up(tokens[j]) if letter == "B" else tokens[j].lower()) + ":" + dur)
            return out
        # explicite : A:4 a:4 c:4
        for sym in tokens:
            if not DURATION_RE.search(sym):
                raise TabSyntaxError(f"Impossible de melanger termes explicites et implicites dans [{text}]")
        return tokens


# ---------------------------------------------------------------------------
@dataclass
class _Spanner:
    is_open: bool = False
    must_close: bool = False
    close: bool = False
    open: bool = False
    markup: bool = True

    def reset(self):
        self.close = self.open = False
        self.markup = True

    def update(self, duration: float, lhs: bool = False):
        if self.is_open and self.must_close:
            self.is_open = False
            self.must_close = False
            self.close = True
            if lhs:
                self.open = False
        elif self.is_open and not self.must_close:
            self.must_close = True
            if lhs:
                self.open = False
            else:
                self.markup = False
        else:
            self.must_close = True
            if lhs:
                self.open = False
        if duration > 1 and not self.is_open:
            self.is_open = True
            self.must_close = True
            self.open = True

    def tie(self) -> bool:
        if self.is_open:
            self.must_close = False
            return False
        self.is_open = True
        self.must_close = False
        return True

    def stop(self) -> bool:
        if self.is_open:
            self.must_close = False
            self.is_open = False
            self.close = True
            return True
        return False

    def insert(self, s: str) -> str:
        if self.close:
            s += " \\stopTextSpan"
        if self.open:
            s += " \\startTextSpan"
        return s


@dataclass
class Transpiled:
    melody: str = ""
    bass: str = ""
    has_bass: bool = False
    ranks: int = 2


def transpile(tab: str, kb: Keyboard, time_sig: str, motif_number: Optional[int]) -> Transpiled:
    """Convertit le texte de tablature en (melodie, basses) LilyPond."""
    rh_note: Dict[str, str] = {b.tab: b.lily for b in kb.buttons}
    lh_note: Dict[str, str] = {}
    for b in kb.lh:
        lh_note.setdefault(b.label, b.lily or "r")

    motif = Motif(time_sig, motif_number) if motif_number is not None and motif_number >= 0 else None

    # protections preliminaires (cf. processor.cpp)
    t = tab.replace("\t", " ").replace("~", " ~").replace("\n", " \n ")
    t = t.replace("<<", " \\doubelt ").replace(">>", " \\doubegt ")
    t = t.replace("<", "< ").replace(">", " >")
    for ch in "[]{}":
        t = t.replace(ch, f" {ch} ")
    t = t.replace('"', ' " ')
    t = re.sub(r" +", " ", t)
    symbols = t.split(" ")
    symbols.append("\n")

    melody: List[str] = []
    bass: List[str] = []
    rhs, lhs = _Spanner(), _Spanner()
    cur_dir, cur_dur = "", "4"
    nbass = 0
    scope: List[str] = []
    line = 1

    def rhs_button(sym: str, direction: str):
        """-> (note lily, bouton id, direction, duree)"""
        dur = cur_dur
        m = DURATION_RE.search(sym)
        if m:
            dur = m.group(1)
            if dur not in VALID_DURATIONS:
                raise TabSyntaxError(f"La duree {dur} n'est pas une duree valide")
        nb = NUM_BUTTON_RE.match(sym.lstrip("$"))
        if not nb:
            raise TabSyntaxError(f"Bouton illisible : {sym}")
        bid = nb.group(1)
        d = direction
        if sym[0] in "ptPT":
            d = sym[0].lower()
        if not d:
            raise TabSyntaxError(f"Sens du soufflet inconnu avant {sym} (ligne {line})")
        key = d + bid
        if key not in rh_note:
            raise TabSyntaxError(f"Le bouton {key} n'existe pas sur le clavier '{kb.key}' (ligne {line})")
        return rh_note[key], bid, d, dur

    def lh_print(sym: str) -> str:
        label, _, dur = sym.partition(":")
        dur = dur.rstrip("~")
        if label not in lh_note and "+" in label and all(p in lh_note for p in label.split("+")):
            from .keyboard import union_lily  # accord double (ex. 'a+f' : deux boutons joues ensemble)
            lh_note[label] = union_lily([lh_note[p] for p in label.split("+")])
        if label not in lh_note:
            raise TabSyntaxError(f"La basse/accord '{label}' n'existe pas sur le clavier '{kb.key}' (ligne {line})")
        if dur not in VALID_DURATIONS:
            raise TabSyntaxError(f"La duree {dur} n'est pas une duree valide")
        return f'{lh_note[label]}{dur}^"{label}"', dur

    i = 0
    try:
        while i < len(symbols):
            sym = symbols[i]
            parsed = sym
            to_melody = to_bass = True
            rhs.reset()
            lhs.reset()
            lhs.markup = True

            if sym == "":
                i += 1
                continue
            if sym == "~":
                to_bass = False
                if rhs.tie():
                    parsed = "\\startTextSpan ~"
            elif BUTTON_RE.fullmatch(sym):
                to_bass = False
                note, bid, cur_dir, cur_dur = rhs_button(sym, cur_dir)
                rhs.update(_duration_in_quarters(cur_dur))
                parsed = (f'\\{cur_dir} "{bid}" ' if rhs.markup else "") + note + cur_dur
                if sym.endswith("~"):
                    pass
                parsed = rhs.insert(parsed)
            elif DIRECTION_RE.fullmatch(sym):
                cur_dir = sym.lower()
                parsed = ""
            elif sym.startswith("%mark:") and _lily_mark(sym[6:]):
                parsed = _lily_mark(sym[6:])             # renvoi (D.C., segno...) affiche au-dessus de la portee
                to_bass = False
            elif sym.startswith("%"):
                while i < len(symbols) and symbols[i] != "\n":
                    i += 1
                continue
            elif REST_RE.fullmatch(sym):
                to_bass = False
                rhs.stop()
                parsed = rhs.insert(sym)
                m = DURATION_RE.search(sym)
                if m:
                    cur_dur = m.group(1)
                elif len(sym) > 1:
                    cur_dur = sym[1:]
            elif COMMAND_RE.fullmatch(sym):
                if sym == "\\break":
                    to_bass = False
                elif sym == "\\partial":
                    nxt = symbols[i + 1]
                    if BUTTON_RE.fullmatch(nxt) and "'" in nxt:
                        raise TabSyntaxError("Symbole incorrect apres \\partial : une duree est attendue")
                    parsed = sym + " " + nxt
                    i += 1
                elif sym == "\\motif":
                    to_bass = to_melody = False
                    while symbols[i] != "[":
                        i += 1
                    i += 1
                    tmp = []
                    while symbols[i] != "]":
                        tmp.append(symbols[i])
                        i += 1
                    motif = Motif.from_elements([e for e in " ".join(tmp).split(" ")])
                elif sym in ("\\repeat", "\\alternative", "\\tuplet"):
                    scope.append(sym)
                    while i < len(symbols) - 1 and symbols[i] != "{":
                        i += 1
                        parsed += " " + symbols[i]
                elif sym in ("\\appoggiatura", "\\acciaccatura", "\\grace"):
                    # ornement : uniquement dans la melodie
                    to_bass = False
                elif sym == "\\relative":
                    raise TabSyntaxError("\\relative n'est pas supporte")
            elif sym == "\n":
                line += 1
                i += 1
                continue
            elif OPEN_CHORD_RE.fullmatch(sym):
                to_bass = False
                direction = sym[0].lower() if sym[0] in "ptPT" else cur_dir
                btns: List[str] = []
                i += 1
                while not CLOSE_CHORD_RE.fullmatch(symbols[i]):
                    if symbols[i]:
                        btns.append(symbols[i])
                    i += 1
                close = symbols[i]
                dur = cur_dur
                m = DURATION_RE.search(close)
                if m:
                    dur = m.group(1)
                notes, marks = [], []
                for b in btns:
                    note, bid, direction, _ = rhs_button(direction + b, direction)
                    notes.append(note)
                    marks.append(f'\\{direction} "{bid}" ')
                cur_dir, cur_dur = direction, dur
                rhs.update(_duration_in_quarters(dur))
                parsed = (("".join(marks)) if rhs.markup else " ") + "<" + " ".join(notes) + "> " + dur
                parsed = rhs.insert(parsed)
            elif sym == "[":
                nbass += 1
                to_melody = False
                i += 1
                tmp = []
                while i < len(symbols) and symbols[i] != "]":
                    tmp.append(symbols[i])
                    if not (EXPLICIT_BASS_RE.fullmatch(symbols[i]) or IMPLICIT_BASS_RE.fullmatch(symbols[i])
                            or REST_RE.fullmatch(symbols[i])):
                        if symbols[i] not in ("", "\n"):
                            raise TabSyntaxError(f"Symbole inattendu dans l'accompagnement : {symbols[i]}")
                    i += 1
                tmp = [x for x in tmp if x not in ("", "\n")]
                if motif is None and not all(":" in x for x in tmp):
                    raise TabSyntaxError("Accompagnement implicite sans motif rythmique")
                items = (motif.decompact(" ".join(tmp)) if motif else tmp)
                out = []
                for el in items:
                    if EXPLICIT_BASS_RE.fullmatch(el):
                        printed, dur = lh_print(el)
                        lhs.update(_duration_in_quarters(dur), lhs=True)
                        out.append(lhs.insert(printed))
                    else:
                        out.append(el)
                parsed = " ".join(out)
            elif IMPLICIT_BASS_RE.fullmatch(sym):
                nbass += 1
                to_melody = False
                if motif is None:
                    raise TabSyntaxError("Basse implicite sans motif rythmique")
                out = []
                for el in motif.decompact(sym):
                    if EXPLICIT_BASS_RE.fullmatch(el):
                        printed, dur = lh_print(el)
                        lhs.update(_duration_in_quarters(dur), lhs=True)
                        out.append(lhs.insert(printed))
                    else:
                        out.append(el)
                parsed = " ".join(out)
            elif EXPLICIT_BASS_RE.fullmatch(sym):
                nbass += 1
                to_melody = False
                printed, dur = lh_print(sym)
                lhs.update(_duration_in_quarters(dur), lhs=True)
                parsed = lhs.insert(printed)
            elif sym == "{":
                if scope and scope[-1] == "\\alternative":
                    scope.append("altseq")
                else:
                    scope.append("{")
            elif sym == "}":
                if not scope:
                    raise TabSyntaxError("Accolade fermante en trop")
                scope.pop()
            elif sym == '"':
                i += 1
                parsed = '"'
                while i < len(symbols) and symbols[i] != '"':
                    parsed += " " + symbols[i]
                    i += 1
                parsed += '"'
                parsed = parsed.replace('" ', '"', 1)
            # sinon : symbole inconnu -> recopie telle quelle

            if to_melody:
                melody.append(parsed)
            if to_bass:
                bass.append(parsed)
            i += 1
    except TabSyntaxError as e:
        raise TabSyntaxError(f"ligne {line} - {e}") from None

    if scope:
        raise TabSyntaxError("Accolade ouvrante jamais fermee")
    if rhs.must_close:
        melody.append("\\endSpanners \\stopTextSpan")
    if lhs.must_close:
        bass.append("\\endSpanners \\stopTextSpan")

    out_m = " ".join(melody).replace(":", "")
    out_b = (" ".join(bass).replace(":", "")) if nbass else ""
    return Transpiled(out_m, out_b, nbass > 0, kb.ranks)


# ---------------------------------------------------------------------------
def _esc(s: str) -> str:
    return (s or "").replace("\\", "\\\\").replace('"', '\\"')


def fill_template(tr: Transpiled, *, title="", subtitle="", composer="", poet="", instrument="",
                  tagline="", tempo="4=100", time_sig="4/4", key="c \\major",
                  cadb=True, police_size=0, template: Optional[Path] = None) -> str:
    code = Path(template or TEMPLATE).read_text(encoding="utf8")
    tag = tagline
    if tag == "\\tabliato":
        tag = ('\\markup{Édité avec \\underline \\with-url #"https://jean-romain.github.io/tabliato/index.html" '
               '\\line {"Tabliato"} et \\underline \\with-url #"http://lilypond.org/web/" \\line {"Lilypond"}}')
        code = code.replace('"<tagline>"', tag)
    elif not tag:
        tag = ('\\markup{Tablature générée par accordeon-tab, d\'après le gabarit de \\underline \\with-url '
               '#"https://jean-romain.github.io/tabliato/index.html" \\line {"Tabliato"} avec \\underline '
               '\\with-url #"http://lilypond.org/web/" \\line {"Lilypond"}}')
        code = code.replace('"<tagline>"', tag)
    elif tag.startswith("\\markup"):
        code = code.replace('"<tagline>"', tag)
    else:
        code = code.replace("<tagline>", _esc(tag))
    reps = {
        "<ranks>": str(tr.ranks),
        "<basses>": tr.bass,
        "<tablature>": tr.melody,
        "<title>": _esc(title),
        "<subtitle>": _esc(subtitle),
        "<composer>": _esc(composer),
        "<poet>": _esc(poet),
        "<instrument>": _esc(instrument),
        "<tempo>": tempo,
        "<time>": time_sig,
        "<key>": key,
        "<system>": "t" if cadb else "f",
        "<fingerDisplay>": "f",
        "<bassDisplay>": "t" if tr.has_bass else "f",
        "<firstVerse>": "",
        "<leftLyrics>": "",
        "<rightLyrics>": "",
        "<policesize>": str(police_size),
    }
    for k, v in reps.items():
        code = code.replace(k, v)
    return code
