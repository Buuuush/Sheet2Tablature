"""Lecture d'un fichier MusicXML (ou MIDI) avec music21 et conversion en `Piece`."""
from __future__ import annotations

import re
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import diag
from .metadata import Meta
from .metadata import from_musicxml as meta_from_musicxml
from .model import Harmony, Item, LHEvent, MeasureInfo, Piece, as_fraction, is_simple, lily_dur, split_duration
from .rhythm import choose_meter, meter_info, repair_durations

_EPS = Fraction(1, 64)

_GRACE_TYPE_QL = {
    "quarter": Fraction(1), "eighth": Fraction(1, 2), "16th": Fraction(1, 4),
    "32nd": Fraction(1, 8), "64th": Fraction(1, 8), "128th": Fraction(1, 8),
}


def _m21():
    import music21  # import tardif : music21 est lent a charger
    return music21


def _spell(p) -> str:
    """Pitch music21 -> 'Bb3', 'F#4'."""
    return p.nameWithOctave.replace("-", "b")


def _lily_tonic(name: str) -> str:
    letter = name[0].lower()
    if "#" in name:
        return letter + "is" * name.count("#")
    if "-" in name:
        return {"e": "ees", "a": "aes"}.get(letter, letter + "es")
    return letter


def _tie_flags(el) -> Tuple[bool, bool]:
    """(tie_prev, tie_next) d'une note ou d'un accord."""
    t = getattr(el, "tie", None)
    if t is None and hasattr(el, "notes") and len(el.notes):
        t = getattr(el.notes[0], "tie", None)
    if t is None:
        return False, False
    return t.type in ("stop", "continue"), t.type in ("start", "continue")


def chord_root_quality(midis: List[int]) -> Tuple[int, str]:
    """Fondamentale (pitch class) et qualite ('maj'|'min'|'') d'un ensemble de notes."""
    m21 = _m21()
    pcs = sorted({m % 12 for m in midis})
    low = min(midis) % 12
    if len(pcs) == 1:
        return pcs[0], ""
    if len(pcs) == 2:
        other = [p for p in pcs if p != low][0]
        d = (other - low) % 12
        if d in (3, 4, 7):
            root = low
        elif d in (8, 9):      # tierce renversee : la fondamentale est la note haute
            root = other
        elif d == 5:           # quinte renversee
            root = other
        else:
            root = low
    else:
        try:
            root = m21.chord.Chord(midis).root().pitchClass
        except Exception as exc:
            diag.swallowed("analysis.chord_root_quality", exc)
            root = low
    if (root + 4) % 12 in pcs:
        return root, "maj"
    if (root + 3) % 12 in pcs:
        return root, "min"
    return root, ""


_EXT_BY_KIND = {"minor-seventh": "m7", "major-seventh": "maj7", "dominant-seventh": "7", "suspended-fourth": "sus4",
                "suspended-second": "sus2", "minor-ninth": "m9", "dominant-ninth": "9", "major-ninth": "maj9",
                "minor-sixth": "m6", "major-sixth": "6", "half-diminished-seventh": "m7b5", "diminished-seventh": "dim7"}


def _harmony_ext(kind: str) -> str:
    return _EXT_BY_KIND.get((kind or "").lower(), "")


# nom d'accord deja ecrit a l'anglo-saxonne (E-, Em, Dm7, F#maj7, C/E, Bb+...) : sa lecture ne laisse aucun doute
_PLAIN_CHORD = re.compile(r"^[A-G][#b\u266f\u266d]?(?:-|m|min|M|maj|\+|dim|\u00b0|\u00f8|aug|sus\d?|add\d+|\d+)*"
                          r"(?:/[A-G][#b\u266f\u266d]?)?$")


def _harmony_bass(cs) -> Optional[int]:
    """Classe de hauteur de la basse d'un symbole d'accord (F/G -> G) si elle differe de la fondamentale, sinon None."""
    try:
        b, r = cs.bass(), cs.root()
        if b is None or r is None or b.pitchClass == r.pitchClass:
            return None
        return b.pitchClass
    except Exception as exc:
        diag.swallowed("analysis._harmony_bass", exc)
        return None


def _harmony_quality(kind: str) -> str:
    kind = (kind or "").lower()
    if kind.startswith("minor") or kind in ("diminished", "half-diminished", "diminished-seventh"):
        return "min"
    return "maj"


def _measure_list(part):
    m21 = _m21()
    ms = list(part.getElementsByClass(m21.stream.Measure))
    if not ms:
        part = part.makeMeasures()
        ms = list(part.getElementsByClass(m21.stream.Measure))
    return ms


def _clean_names(s) -> str:
    """'Edition FANS DE TRAD and Am' -> 'Edition FANS DE TRAD' (l'OMR ajoute parfois des accords comme auteurs)."""
    import re

    from .metadata import is_chord_like
    if not s:
        return ""
    parts = [p.strip() for p in re.split(r"\s+and\s+|\s*;\s*", str(s)) if p.strip()]
    parts = [p for p in parts if not is_chord_like(p)]
    return ", ".join(parts)


def _reconcile_repeated_measures(piece: Piece, hi: int = 81, lo: int = 60) -> None:
    """Deux mesures de meme rythme qui ne different que d'une note a ligne supplementaire : on garde la note
    a ligne supplementaire (c'est ce que l'OMR perd le plus souvent : La5 lu Sol5, Do4 lu Re4)."""
    by: Dict[int, List[Item]] = {}
    for it in piece.items:
        if not it.grace:
            by.setdefault(it.measure, []).append(it)
    groups: Dict[tuple, List[int]] = {}
    for mi, its in by.items():
        if len(its) >= 4:
            groups.setdefault(tuple((i.kind, i.dur, len(i.midis)) for i in its), []).append(mi)
    for _sig, ms in groups.items():
        for a in range(len(ms)):
            for b in range(a + 1, len(ms)):
                ia, ib = by[ms[a]], by[ms[b]]
                diffs = [k for k in range(len(ia)) if ia[k].midis != ib[k].midis]
                if len(diffs) != 1:
                    continue
                k = diffs[0]
                if ia[k].kind != "note" or len(ia[k].midis) != 1 or len(ib[k].midis) != 1:
                    continue
                pa, pb = ia[k].midis[0], ib[k].midis[0]
                if abs(pa - pb) > 2:
                    continue
                keep = max(pa, pb) if max(pa, pb) >= hi else (min(pa, pb) if min(pa, pb) <= lo else None)
                if keep is None:
                    continue
                for it, p in ((ia[k], pa), (ib[k], pb)):
                    if p != keep:
                        it.midis, it.names = [keep], [_name_of(keep)]
                        piece.warn(f"Mesure {piece.measures[it.measure].number} : une note corrigee d'apres la mesure "
                                   f"{piece.measures[ms[a] if it is ib[k] else ms[b]].number} (identique, note sur ligne "
                                   f"supplementaire) - a verifier.")


def _name_of(midi: int) -> str:
    names = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]
    return f"{names[midi % 12]}{midi // 12 - 1}"


def _merged_elements(m):
    """Fusionne les voix d'une mesure en une seule ligne (par ordre d'attaque).

    L'OMR repartit parfois une melodie simple sur 2-3 voix (croches rattachees a une 2e voix) : on les remet
    bout a bout. Les notes simultanees deviennent un accord ; chaque duree est tronquee au depart de la
    note suivante.
    """
    import copy
    m21 = _m21()
    pairs = []
    for v in m.voices:
        voff = as_fraction(v.offset)
        for e in v.notesAndRests:
            if isinstance(e, m21.harmony.Harmony):
                continue
            pairs.append((as_fraction(e.offset) + voff, e))
    graces = [(o, e) for o, e in pairs if e.duration.isGrace]
    pairs = [(o, e) for o, e in pairs if not e.duration.isGrace]
    onsets = sorted({o for o, _ in pairs})
    merged = []
    for k, o in enumerate(onsets):
        group = [e for oo, e in pairs if oo == o]
        notes = [e for e in group if not e.isRest]
        nxt = onsets[k + 1] if k + 1 < len(onsets) else None
        if notes:
            base = notes[0]
            if len(notes) > 1 or isinstance(base, m21.chord.Chord):
                ps = sorted({p.midi: p for e in notes for p in e.pitches}.items())
                el = m21.chord.Chord([p for _, p in ps])
            else:
                el = copy.deepcopy(base)
            dur = max(as_fraction(e.duration.quarterLength) for e in notes)
            if base.tie is not None and not isinstance(el, m21.chord.Chord):
                pass
            elif base.tie is not None:
                el.tie = copy.deepcopy(base.tie)
        else:
            el = m21.note.Rest()
            dur = max(as_fraction(e.duration.quarterLength) for e in group)
        full = dur
        if nxt is not None and o + dur > nxt:
            dur = nxt - o
        if dur != full or len(notes) > 1:
            el.duration = m21.duration.Duration(float(dur))
        el.offset = float(o)
        merged.append(el)
    for o, e in graces:
        g = copy.deepcopy(e)
        g.offset = float(o)
        merged.append(g)
    return merged


def _voice_source(m):
    """Retourne le flux d'elements a lire pour une mesure (1re voix si plusieurs)."""
    if m.hasVoices():
        vs = list(m.voices)
        return vs[0], len(vs) > 1
    return m, False


def analyze(path: str | Path, *, transpose: int = 0, title: Optional[str] = None,
            composer: Optional[str] = None, rh_index: int = 0,
            lh_index: Optional[int] = None, time_sig: Optional[str] = None) -> Piece:
    """Analyse un MusicXML/MXL/MIDI et retourne un `Piece`."""
    m21 = _m21()
    path = Path(path)
    score = m21.converter.parse(str(path))
    if isinstance(score, m21.stream.Opus):
        score = score.scores[0]
    if transpose:
        score = score.transpose(transpose)

    parts = list(score.parts) if hasattr(score, "parts") else []
    if not parts:
        parts = [score]
    rh = parts[min(rh_index, len(parts) - 1)]
    auto_lh = lh_index is None
    if lh_index is None:
        lh_index = 1 if len(parts) > 1 else None
    lh = parts[lh_index] if (lh_index is not None and lh_index < len(parts)) else None
    if lh is rh:
        lh = None

    piece = Piece()
    md = getattr(score, "metadata", None)
    md_title = None
    if md:
        md_title = getattr(md, "title", None) or getattr(md, "movementName", None)
    cm = Meta()
    if path.suffix.lower() in (".xml", ".mxl", ".musicxml"):
        cm = meta_from_musicxml(path)
    piece.title = title or md_title or cm.title or path.stem.replace("_", " ")
    piece.title_found = bool(title or md_title or cm.title)
    piece.subtitle = cm.subtitle
    piece.poet = cm.poet
    md_comp = _clean_names(getattr(md, "composer", None) if md else None)
    piece.composer = composer or cm.composer or md_comp or ""
    if piece.composer.strip().lower() == "music21":
        piece.composer = ""
    if piece.title and piece.title.lower().startswith("music21 fragment"):
        piece.title = path.stem.replace("_", " ")

    # ---- signature, tonalite, tempo ----
    all_ts = list(rh.recurse().getElementsByClass(m21.meter.TimeSignature))
    ts = all_ts[0] if all_ts else None
    distinct_ts = {t.ratioString for t in all_ts}
    if not time_sig and len(distinct_ts) <= 1:
        # la signature lue (ou absente) est comparee a ce que disent les durees des mesures
        raw = _raw_measure_durations(rh)
        if raw:
            best, scores = choose_meter(raw, ts.ratioString if ts else None)
            if (ts is None or best != ts.ratioString) and best:
                if ts is not None:
                    piece.warn(f"Signature lue par l'OMR : {ts.ratioString}, mais les durees des mesures sont plus "
                               f"compatibles avec {best} : {best} utilisee (--mesure pour forcer).")
                time_sig = best
                piece._inferred_ts = True    # type: ignore[attr-defined]
    if time_sig:
        piece.time_sig = time_sig
        piece._forced_ts = True            # type: ignore[attr-defined]
    elif ts:
        piece.time_sig = ts.ratioString
    else:
        piece.time_sig = _infer_time_sig(rh)
        piece.warn(f"Aucune signature rythmique dans le fichier (frequent avec l'OMR) : {piece.time_sig} deduite "
                   f"de la duree des mesures. Utilisez --mesure pour la corriger.")
    if getattr(piece, "_inferred_ts", False) and ts is None:
        piece.warn(f"Aucune signature rythmique dans le fichier (frequent avec l'OMR) : {piece.time_sig} deduite "
                   f"de la duree des mesures. Utilisez --mesure pour la corriger.")
    ks = next(iter(rh.recurse().getElementsByClass(m21.key.KeySignature)), None)
    if ks is not None:
        k = ks if isinstance(ks, m21.key.Key) else ks.asKey()
        piece.key_lily = f"{_lily_tonic(k.tonic.name)} \\{k.mode if k.mode in ('major', 'minor') else 'major'}"
    mm = next(iter(rh.recurse().getElementsByClass(m21.tempo.MetronomeMark)), None)
    if mm is not None and mm.number:
        try:
            ref = as_fraction(mm.referent.quarterLength)
            piece.tempo = f"{lily_dur(ref)}={int(round(mm.number))}"
        except Exception as exc:
            diag.swallowed("analysis.analyze", exc)
            piece.tempo = f"4={int(round(mm.getQuarterBPM() or 100))}"
        piece.tempo_found = True
    elif mm is None or not mm.number:
        # tempo ecrit en mots (Allegro, Moderato...) : estimation en BPM, tempo_found reste faux (un « = nombre » lu
        # ensuite dans l'image l'emporterait)
        from .tempo import tempo_from_word
        texts = [str(getattr(mm, "text", "") or "")] if mm is not None else []
        texts += [str(getattr(te, "content", "") or "") for te in rh.recurse().getElementsByClass(m21.expressions.TextExpression)]
        for tx in texts:
            w = tempo_from_word(tx)
            if w:
                piece.tempo = f"{w[0]}={w[1]}"
                piece.warn(f"Tempo ecrit en mots ('{w[2]}') : estime a {w[1]} a la noire - a verifier (option --tempo).")
                break

    _extract_right_hand(piece, rh)
    clef = next(iter(rh.recurse().getElementsByClass(m21.clef.Clef)), None)
    oc = int(getattr(clef, "octaveChange", 0) or 0) if clef is not None else 0
    piece.rh_octave_change = oc
    if clef is None or getattr(clef, "sign", "G") == "G":
        _reconcile_repeated_measures(piece, hi=81 + 12 * oc, lo=60 + 12 * oc)
    shifts = [getattr(mi, "_shift", Fraction(0)) for mi in piece.measures]
    _extract_repeats(piece, rh)
    infer_voltas(piece)

    # ---- main gauche ----
    if lh is not None and auto_lh and getattr(piece, "_chord_symbols", None):
        # 2e portee en cle de sol (souvent avec « 8 ») + symboles d'accords = notation « guitare » (accords empiles) :
        # ce n'est pas une ligne de basses d'accordeon, on s'appuie sur les symboles d'accords.
        lh_clef = next(iter(lh.recurse().getElementsByClass(m21.clef.Clef)), None)
        if lh_clef is not None and getattr(lh_clef, "sign", "") == "G":
            piece.lh_ignored = "2e portee en cle de sol (notation guitare) ignoree : symboles d'accords utilises"
            lh = None
    if lh is not None:
        _extract_left_hand(piece, lh, shifts)
    if not piece.harmonies and getattr(piece, "_chord_symbols", None):
        piece.harmonies = piece._chord_symbols
        piece.lh_source = "symboles d'accords"
    return piece


# ---------------------------------------------------------------------------
def _raw_measure_durations(part) -> List[List[Fraction]]:
    """Durees ecrites (1re voix, hors ornements) de chaque mesure, pour juger de la signature."""
    m21 = _m21()
    out: List[List[Fraction]] = []
    for m in _measure_list(part):
        if m.hasVoices() and len(m.voices) > 1:
            els_ = _merged_elements(m)
        else:
            src, _ = _voice_source(m)
            els_ = [e for e in src.notesAndRests if not isinstance(e, m21.harmony.Harmony)]
        ds = []
        for e in sorted(els_, key=lambda e: as_fraction(e.offset)):
            if e.duration.isGrace:
                continue
            q = as_fraction(e.duration.quarterLength)
            if e.duration.tuplets:
                t = e.duration.tuplets[0]
                q = q * Fraction(int(t.numberNotesActual), int(t.numberNotesNormal))
            ds.append(q)
        out.append(ds)
    return out


def _infer_time_sig(part) -> str:
    """Deduit la signature de la duree la plus frequente des mesures (sans appeler music21.bestTimeSignature)."""
    m21 = _m21()
    counts: Dict[Fraction, int] = {}
    for m in part.getElementsByClass(m21.stream.Measure):
        end = Fraction(0)
        for e in m.flatten().notesAndRests:
            if isinstance(e, m21.harmony.Harmony) or e.duration.isGrace:
                continue
            end = max(end, as_fraction(e.offset) + as_fraction(e.duration.quarterLength))
        if Fraction(1) <= end <= 8:
            counts[end] = counts.get(end, 0) + 1
    table = {Fraction(2): "2/4", Fraction(3): "3/4", Fraction(4): "4/4", Fraction(9, 2): "9/8",
             Fraction(6): "6/4", Fraction(5): "5/4", Fraction(3, 2): "3/8", Fraction(7, 2): "7/8",
             Fraction(8): "8/4", Fraction(7): "7/4"}
    for ql, _ in sorted(counts.items(), key=lambda kv: -kv[1]):
        if ql in table:
            return table[ql]
        if ql.denominator == 1:
            return f"{int(ql)}/4"
        if ql.denominator == 2:
            return f"{int(ql * 2)}/8"
    return "4/4"


def _extract_right_hand(piece: Piece, part) -> None:
    m21 = _m21()
    ms = _measure_list(part)
    running = Fraction(0)
    chain_counter = 0
    open_chain: Optional[int] = None
    chord_syms: List[Harmony] = []
    pending_graces: List[Item] = []
    last_index = len(ms) - 1

    for mi, m in enumerate(ms):
        if m.hasVoices() and len(m.voices) > 1:
            piece.warn(f"Mesure {m.number} : plusieurs voix fusionnees en une seule ligne (a verifier).")
            els = _merged_elements(m)
        else:
            src, _ = _voice_source(m)
            els = [e for e in src.notesAndRests if not isinstance(e, m21.harmony.Harmony)]
        els.sort(key=lambda e: (as_fraction(e.offset), 0 if e.duration.isGrace else 1))

        ts = None if getattr(piece, "_forced_ts", False) else (
            m.timeSignature or m.getContextByClass(m21.meter.TimeSignature))
        ratio = ts.ratioString if ts else piece.time_sig
        num_, den_ = (int(x) for x in ratio.split("/"))
        nominal = Fraction(num_ * 4, den_)

        # decalage d'anacrouse eventuel
        shift = Fraction(0)
        real = [e for e in els if not e.duration.isGrace]
        first_off = as_fraction(real[0].offset) if real else Fraction(0)
        if mi == 0:
            pad = as_fraction(getattr(m, "paddingLeft", 0) or 0)
            if pad > 0 and first_off >= pad - _EPS:
                shift = pad
            elif first_off > 0 and (as_fraction(max(e.offset + e.duration.quarterLength for e in real)) - first_off) < nominal:
                shift = first_off

        mstart = running
        cursor = Fraction(0)
        mitems: List[Item] = []

        # triolets incomplets (erreur OMR frequente) : les notes concernees redeviennent des figures normales
        bad_tuplet: set = set()
        run: list = []
        for e in real + [None]:
            sig = None
            if e is not None and e.duration.tuplets:
                t0 = e.duration.tuplets[0]
                sig = (int(t0.numberNotesActual), int(t0.numberNotesNormal))
            if run and (e is None or sig != run[0][1]):
                if len(run) % run[0][1][0] != 0:
                    bad_tuplet.update(id(x) for x, _ in run)
                run = []
            if sig is not None:
                run.append((e, sig))
        if bad_tuplet:
            piece.warn(f"Mesure {m.number} : triolet incomplet lu par l'OMR, interprete comme des figures normales "
                       f"(erreur de reconnaissance probable - a verifier).")

        def add_rest(length: Fraction, at: Fraction):
            for part_len in split_duration(length):
                mitems.append(Item("rest", mstart + at, part_len, measure=mi))  # noqa: B023
                at += part_len

        for el in els:
            rel = as_fraction(el.offset) - shift
            if rel < 0:
                rel = Fraction(0)
            d = el.duration

            if isinstance(el, m21.note.Rest):
                kind, midis, names = "rest", [], []
            elif isinstance(el, m21.note.Note):
                kind, midis, names = "note", [el.pitch.midi], [_spell(el.pitch)]
            elif isinstance(el, m21.chord.Chord):
                ps = sorted(el.pitches, key=lambda p: p.midi)
                kind, midis, names = "note", [p.midi for p in ps], [_spell(p) for p in ps]
            else:
                continue

            # ---- ornement ----
            if d.isGrace:
                if kind != "note":
                    continue
                nominal_g = min(_GRACE_TYPE_QL.get(d.type, Fraction(1, 4)), Fraction(1, 2))
                slash = getattr(d, "slash", None)
                g = Item("note", mstart + rel, nominal_g, midis, names,
                         grace="acciaccatura" if slash else "appoggiatura", measure=mi)
                pending_graces.append(g)
                continue

            ql = as_fraction(d.quarterLength)
            tup = None
            written = ql
            if bad_tuplet:
                rel = cursor                     # lecture sequentielle : les offsets music21 sont faux ici
            if d.tuplets and id(el) in bad_tuplet:
                t = d.tuplets[0]
                written = ql * Fraction(int(t.numberNotesActual), int(t.numberNotesNormal))
            elif d.tuplets:
                t = d.tuplets[0]
                tup = (int(t.numberNotesActual), int(t.numberNotesNormal))
                written = ql * Fraction(tup[0], tup[1])

            if written > max(nominal * 2, Fraction(8)):
                piece.warn(f"Mesure {m.number} : duree aberrante ({float(written):g} noires) ignoree "
                           f"(erreur OMR) ; remplacee par la duree de la mesure.")
                written = ql = nominal
                tup = None
            if rel > cursor + _EPS:
                add_rest(rel - cursor, cursor)
                cursor = rel
            elif rel < cursor - _EPS:
                piece.warn(f"Mesure {m.number} : notes superposees ignorees (polyphonie).")
                continue

            parts = [written] if is_simple(written) else split_duration(written)
            if not parts:
                continue
            tie_prev, tie_next = _tie_flags(el) if kind == "note" else (False, False)
            at = rel
            # ornements en attente : ils precedent cette note
            if kind == "note" and pending_graces:
                for g in pending_graces:
                    g.start = mstart + rel
                    mitems.append(g)
                pending_graces = []
            else:
                pending_graces = []
            for pi, pdur in enumerate(parts):
                it = Item(kind, mstart + at, pdur, list(midis), list(names), tuplet=tup, measure=mi)
                it.tie_prev = tie_prev if pi == 0 else True
                it.tie_next = tie_next if pi == len(parts) - 1 else True
                if kind == "rest":
                    it.tie_prev = it.tie_next = False
                mitems.append(it)
                at += it.sounding
            cursor = at

        # ---- symboles d'accords de cette mesure ----
        for h in m.getElementsByClass(m21.harmony.Harmony):
            try:
                root = h.root()
            except Exception as exc:
                diag.swallowed("analysis._extract_right_hand", exc)
                root = None
            if root is None:
                continue
            chord_syms.append(Harmony(mstart + as_fraction(h.offset) - shift, root.pitchClass,
                                      _harmony_quality(getattr(h, "chordKind", "")), "chord-symbol",
                                      _harmony_ext(getattr(h, "chordKind", "")), _harmony_bass(h)))

        # textes qui sont en realite des accords (OMR : 'D/Fis', 'REm7'... lus comme du texte simple)
        from .chordnames import parse_chord_name
        for te in m.getElementsByClass(m21.expressions.TextExpression):
            fig = parse_chord_name(str(getattr(te, "content", "") or ""))
            if fig is None:
                continue
            try:
                cs = m21.harmony.ChordSymbol(fig)
                root = cs.root()
            except Exception as exc:
                diag.swallowed("analysis._extract_right_hand", exc)
                continue
            at_ = mstart + as_fraction(te.offset) - shift
            if root is None or any(abs(c.start - at_) < Fraction(1, 8) for c in chord_syms):
                continue
            chord_syms.append(Harmony(at_, root.pitchClass, _harmony_quality(getattr(cs, "chordKind", "")),
                                      "chord-symbol", _harmony_ext(getattr(cs, "chordKind", "")), _harmony_bass(cs)))
            if not _PLAIN_CHORD.match(str(te.content).strip()):       # « E- » = Em est une lecture sure : pas d'alerte
                piece.warn(f"Mesure {m.number} : le texte '{te.content}' a ete lu comme un accord ({fig}).")

        # marques de renvoi : segno, coda, Fine, D.C., D.S. (objets music21 ou texte)
        from .marks import keyword_for_class, keyword_for_text
        for el in m.recurse():
            kw = keyword_for_class(type(el).__name__)
            if kw is not None and hasattr(el, "getText"):
                try:                                            # 'To Coda' est range par music21 dans la classe Coda
                    kw = keyword_for_text(el.getText()) or kw
                except Exception as exc:
                    diag.swallowed("analysis._extract_right_hand", exc)
                    pass
            if kw is None and isinstance(el, m21.expressions.TextExpression):
                kw = keyword_for_text(str(getattr(el, "content", "") or ""))
            if kw and (mi, kw) not in piece.marks:
                piece.marks.append((mi, kw))

        # ---- longueur reelle de la mesure ----
        if mi == last_index:     # derniere mesure : les silences de remplissage finaux sont retires
            while mitems and mitems[-1].kind == "rest" and not mitems[-1].grace:
                mitems.pop()
        real_items = [i for i in mitems if not i.grace]
        content_end = max((i.end - mstart for i in real_items), default=Fraction(0))
        is_first, is_last = mi == 0, mi == last_index

        # ---- reparation rythmique (durees mal lues par l'OMR) ----
        wrong = content_end != nominal and not (content_end < nominal and (is_first or is_last))
        if wrong and real_items and all(i.tuplet is None for i in real_items):
            _, beat_, compound_ = meter_info(ratio)
            res = repair_durations([i.dur for i in real_items], nominal, beat_, compound_)
            if res:
                t = mstart
                for it, nd in zip(real_items, res[0]):
                    it.dur, it.start = nd, t
                    t += nd
                for g in (x for x in mitems if x.grace):
                    nxt = next((x for x in real_items if x.start >= g.start - _EPS), None)
                    if nxt is not None:
                        g.start = nxt.start
                content_end = max((i.end - mstart for i in real_items), default=Fraction(0))
                piece.warn(f"Mesure {m.number} : durees incoherentes corrigees automatiquement "
                           f"(somme {float(sum(i.dur for i in real_items)):g} noires) - a verifier.")
        if is_first and content_end < nominal - _EPS:
            length, pickup = content_end, True
        elif is_last and content_end < nominal - _EPS:
            length, pickup = content_end, False
        elif content_end < nominal - _EPS:
            add_rest(nominal - content_end, content_end)
            piece.warn(f"Mesure {m.number} incomplete : completee par un silence.")
            length, pickup = nominal, False
        else:
            length, pickup = max(nominal, content_end), False
            if content_end > nominal + _EPS:
                piece.warn(f"Mesure {m.number} trop longue (erreur OMR possible).")
        if not mitems:
            add_rest(nominal, Fraction(0))
            length = nominal

        # liaisons : chaines d'identifiants
        for it in sorted(mitems, key=lambda i: (i.start, 0 if i.grace else 1)):
            if it.kind != "note" or it.grace:
                if it.kind == "rest":
                    open_chain = None
                continue
            if it.tie_prev and open_chain is not None:
                it.chain = open_chain
            else:
                chain_counter += 1
                it.chain = chain_counter
            open_chain = it.chain if it.tie_next else None

        mi_info = MeasureInfo(index=mi, number=int(m.number), start=mstart, length=length,
                              nominal=nominal, time_sig=ratio, pickup=pickup)
        try:
            mi_info.new_system = any(getattr(sl, "isNew", False) for sl in m.getElementsByClass(m21.layout.SystemLayout))
        except Exception as exc:
            diag.swallowed("analysis._extract_right_hand", exc)
            pass
        mi_info._shift = shift  # type: ignore[attr-defined]
        piece.measures.append(mi_info)
        piece.items.extend(mitems)
        running += length

    # graces orphelines (fin de piece) : abandonnees
    piece._chord_symbols = chord_syms  # type: ignore[attr-defined]


def infer_voltas(piece: Piece) -> int:
    """Deduit les 1res/2es fins quand l'OMR n'a lu que les barres de reprise (cas courant avec Audiveris).

    Motif : deux barres de fin de reprise successives, sans barre de debut entre elles, la seconde section
    etant courte (<= 3 mesures) et precedee d'au moins une mesure de corps : la derniere section est la 2e fin
    et les memes nombre de mesures juste avant la 1re barre de fin forment la 1re fin.
    Retourne le nombre de reprises a fins deduites.
    """
    ms = piece.measures
    if any(m.volta_numbers for m in ms):
        return 0
    ends = [i for i, m in enumerate(ms) if m.repeat_end]
    starts = [i for i, m in enumerate(ms) if m.repeat_start]
    n = 0
    for a, b in zip(ends, ends[1:]):
        if any(a < k <= b for k in starts):
            continue                                   # une reprise independante commence entre les deux
        length = b - a
        region_start = max([k for k in starts if k <= a] or [0])
        if length > 3 or a - length < region_start:
            continue
        for k in range(a - length + 1, a + 1):
            ms[k].volta_numbers, ms[k].volta_id = [1], 2000 + 2 * n
        for k in range(a + 1, b + 1):
            ms[k].volta_numbers, ms[k].volta_id = [2], 2001 + 2 * n
        n += 1
    if n:
        piece.warn(f"{n} reprise(s) a 1re/2e fin deduite(s) des barres de reprise (non lues par l'OMR) - a verifier.")
    return n


def _extract_repeats(piece: Piece, part) -> None:
    m21 = _m21()
    ms = _measure_list(part)
    for mi, m in enumerate(ms):
        if mi >= len(piece.measures):
            break
        info = piece.measures[mi]
        lb, rb = m.leftBarline, m.rightBarline
        if isinstance(lb, m21.bar.Repeat) and lb.direction == "start":
            info.repeat_start = True
        if isinstance(rb, m21.bar.Repeat) and rb.direction == "end":
            info.repeat_end = int(getattr(rb, "times", None) or 2)
        if isinstance(rb, m21.bar.Repeat) and rb.direction == "start":
            if mi + 1 < len(piece.measures):
                piece.measures[mi + 1].repeat_start = True
    # voltas
    for vid, rbk in enumerate(part.recurse().getElementsByClass(m21.spanner.RepeatBracket)):
        try:
            numbers = list(rbk.numberRange) or [int(rbk.number)]
        except Exception as exc:
            diag.swallowed("analysis._extract_repeats", exc)
            numbers = [1]
        for el in rbk.getSpannedElements():
            if isinstance(el, m21.stream.Measure):
                for mi, m in enumerate(ms):
                    if m is el and mi < len(piece.measures):
                        piece.measures[mi].volta_numbers = numbers
                        piece.measures[mi].volta_id = vid


def _extract_left_hand(piece: Piece, part, shifts: List[Fraction]) -> None:
    m21 = _m21()
    ms = _measure_list(part)
    onsets: Dict[Fraction, Dict] = {}
    for mi, m in enumerate(ms):
        if mi >= len(piece.measures):
            break
        mstart = piece.measures[mi].start
        shift = shifts[mi] if mi < len(shifts) else Fraction(0)
        for el in m.flatten().notes:
            if isinstance(el, m21.harmony.Harmony) or el.duration.isGrace:
                continue
            rel = as_fraction(el.offset) - shift
            if rel < 0:
                rel = Fraction(0)
            if rel >= piece.measures[mi].length - _EPS:
                piece.warn(f"Mesure {piece.measures[mi].number} : main gauche plus longue que la mesure "
                           f"(erreur OMR probable), notes en trop ignorees.")
                continue
            start = mstart + rel
            end = start + as_fraction(el.duration.quarterLength)
            # les notes liees (fin / milieu de liaison) ne sont pas de nouveaux departs
            members = list(el.notes) if hasattr(el, "notes") else [el]
            midis = [n.pitch.midi for n in members
                     if not (n.tie is not None and n.tie.type in ("stop", "continue"))]
            if not midis:
                continue
            slot = onsets.setdefault(start, {"midis": set(), "end": end})
            slot["midis"].update(midis)
            slot["end"] = max(slot["end"], end)
    if not onsets:
        return

    events: List[LHEvent] = []
    last_quality: Dict[int, str] = {}
    last_bass = None
    starts = sorted(onsets)
    for i, st in enumerate(starts):
        midis = sorted(onsets[st]["midis"])
        end = onsets[st]["end"]
        if i + 1 < len(starts):
            end = min(end, starts[i + 1]) if end > st else starts[i + 1]
        pcs = {x % 12 for x in midis}
        # basse + accord ecrits ensemble (basse tres grave sous l'accord) : on retient la basse
        if len(midis) >= 3 and midis[1] - midis[0] > 7 and midis[0] < 52:
            low = midis[0]
            events.append(LHEvent(st, max(end - st, Fraction(1, 8)), "basse",
                                  Harmony(st, low % 12, last_quality.get(low % 12, ""), "lh")))
            last_bass = (st, low)
            continue
        if len(pcs) >= 2:
            ref = list(midis)
            if len(pcs) == 2 and last_bass is not None and st - last_bass[0] <= 3:
                # dyade (ex. mi-sol) jouee apres une basse (do) : on lit l'accord complet do-mi-sol
                ref = [last_bass[1]] + ref
            root, q = chord_root_quality(ref)
            kind = "accord"
            last_quality[root] = q
        else:
            root, q = midis[0] % 12, ""
            kind = "basse"
            q = last_quality.get(root, "")
            last_bass = (st, midis[0])
        h = Harmony(st, root, q, "lh")
        events.append(LHEvent(st, max(end - st, Fraction(1, 8)), kind, h))
    piece.lh_events = events
    piece.harmonies = [e.harmony for e in events]
    piece.lh_source = "portee de main gauche"
