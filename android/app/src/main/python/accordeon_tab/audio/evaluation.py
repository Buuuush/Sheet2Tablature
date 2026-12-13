"""Evaluation de l'option audio contre une partition de reference (TODO_AUDIO M0).

* `write_events` : journal `NOM_events.json` ecrit par la conversion (notes brutes, melodie, quantification avant/apres consensus).
* `evaluate` : aligne la transcription sur la reference jouee en boucle et CLASSE chaque erreur :
    - note correcte ; mauvaise octave ; note voisine (1-2 demi-tons) ; autre hauteur ;
    - pour une note fausse ou manquante : la bonne note etait-elle dans les notes brutes (=> erreur de CHOIX de melodie) ou jamais detectee ?
    - note en trop ; decalage rythmique (note juste, mais a une autre place dans la mesure).
* `run_corpus` : lance toute la chaine sur un dossier d'enregistrements annotes et compare a une reference chiffree (docs/AUDIO_BASELINE.json).

ATTENTION : un musicien varie, orne et reordonne ; le score est une BORNE BASSE de la justesse reelle.
"""
from __future__ import annotations

import json
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .io import AUDIO_EXT

EVENTS_SCHEMA = 1


# ------------------------------------------------------------------------------------------------------ journal
def write_events(path: Path, *, events, mel, raw_q, final_q, meter: dict, info, tl=None) -> Path:
    def q(lst):
        return [[round(float(x.pos), 4), round(float(x.dur), 4), int(x.midi), round(float(x.t), 3), round(float(x.conf), 2)] for x in lst]
    data = {
        "schema": EVENTS_SCHEMA, "engine": info.engine, "meter": {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in meter.items()},
        "danse": info.danse, "cached": info.cached,
        "raw": [[round(float(e.start), 3), round(float(e.end), 3), int(e.midi), round(float(e.amp), 3)] for e in events],
        "melody": [[round(float(n.start), 3), round(float(n.end), 3), int(n.midi), round(float(n.conf), 2)] for n in mel],
        "raw_q": q(raw_q), "final_q": q(final_q),
        "loop": ({"applied": info.loop.applied, "period": info.loop.period, "passes": info.loop.passes, "variations": info.loop.variations,
                  "recovered": info.loop.recovered, "dropped": info.loop.dropped, "octave_fixed": info.loop.octave_fixed}
                 if info.loop is not None else None),
    }
    if tl is not None:                       # la tablature telle qu'on l'ENTEND dans _ecoute : instants de la grille, notes liees
        qr = []
        for x in final_q:
            a = float(tl.time(x.pos))
            qr.append([round(a, 3), round(max(a + 0.03, float(tl.time(x.pos + x.dur)) - 0.02), 3), int(x.midi)])
        data["quant_real"] = qr
    Path(path).write_text(json.dumps(data), encoding="utf8")
    return Path(path)


def load_events(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf8"))
    if data.get("schema") != EVENTS_SCHEMA:
        raise ValueError(f"{path} : schema d'evenements inconnu ({data.get('schema')})")
    return data


# ------------------------------------------------------------------------------------------------------ reference
def truth_notes(path: Path) -> Tuple[List[Tuple[int, float, int]], float]:
    """Reference MusicXML : ([(midi, decalage dans la mesure en noires, numero de mesure)], duree d'une mesure en noires)."""
    from music21 import converter
    sc = converter.parse(str(path))
    out: List[Tuple[int, float, int]] = []
    bar = 4.0
    for n in sc.parts[0].recurse().notes:
        if not n.isNote or (n.tie and n.tie.type in ("stop", "continue")):
            continue
        m = n.getContextByClass("Measure")
        out.append((int(n.pitch.midi), float(n.offset), int(m.number) if m is not None and m.number else 1))
        ts = n.getContextByClass("TimeSignature")
        if ts is not None:
            bar = float(ts.barDuration.quarterLength)
    return out, bar


# ------------------------------------------------------------------------------------------------------ alignement
def align(audio: List[int], truth: List[int], reps: int = 14) -> List[Tuple[str, Optional[int], Optional[int]]]:
    """Alignement (debut et fin libres) de `audio` sur `truth` repetee. Operations (type, indice audio, indice reference dans `truth`) :
    '=' correcte, 'x' fausse, '+' en trop, '-' manquante."""
    T = np.array(list(truth) * reps)
    A = np.array(audio)
    n, m = len(A), len(T)
    D = np.zeros((n + 1, m + 1))
    B = np.zeros((n + 1, m + 1), dtype=np.int8)
    D[:, 0] = np.arange(n + 1)
    B[:, 0] = 1
    for i in range(1, n + 1):
        sub = D[i - 1, :-1] + (T != A[i - 1])
        ins = D[i - 1, 1:] + 1
        best = np.minimum(sub, ins)
        row = np.empty(m + 1)
        row[0] = D[i, 0]
        bk = np.zeros(m + 1, dtype=np.int8)
        bk[0] = 1
        for j in range(1, m + 1):
            dm = row[j - 1] + 1
            if best[j - 1] <= dm:
                row[j] = best[j - 1]
                bk[j] = 0 if sub[j - 1] <= ins[j - 1] else 1
            else:
                row[j] = dm
                bk[j] = 2
        D[i] = row
        B[i] = bk
    j = int(np.argmin(D[n]))
    i = n
    ops: List[Tuple[str, Optional[int], Optional[int]]] = []
    L = len(truth)
    while i > 0 and j > 0:
        k = B[i, j]
        if k == 0:
            ops.append(("=" if A[i - 1] == T[j - 1] else "x", i - 1, (j - 1) % L))
            i -= 1
            j -= 1
        elif k == 1:
            ops.append(("+", i - 1, None))
            i -= 1
        else:
            ops.append(("-", None, (j - 1) % L))
            j -= 1
    return ops[::-1]


def auto_shift(audio: List[int], truth: List[int]) -> int:
    """Decalage en demi-tons a ajouter a `audio` pour qu'il rejoigne la reference : classe de hauteur par correlation d'histogrammes, puis octave."""
    ha, ht = np.zeros(12), np.zeros(12)
    for p in audio:
        ha[p % 12] += 1
    for p in truth:
        ht[p % 12] += 1
    best = max(range(12), key=lambda s: float(np.dot(np.roll(ha, s), ht)))
    best = ((best + 6) % 12) - 6                              # classe de hauteur ramenee dans [-6, 5]
    shifted = [p + best for p in audio]
    octave = round((float(np.median(truth)) - float(np.median(shifted))) / 12.0)
    return best + 12 * octave


# ------------------------------------------------------------------------------------------------------ evaluation
CATEGORIES = ("correcte", "octave", "voisine", "autre_hauteur", "manquante", "en_trop")


@dataclass
class EvalResult:
    name: str = ""
    which: str = ""
    n_audio: int = 0
    n_truth: int = 0
    shift: int = 0
    counts: Counter = field(default_factory=Counter)        # CATEGORIES
    cause: Counter = field(default_factory=Counter)         # 'jamais_detectee' / 'detectee_non_retenue' (notes fausses ou manquantes)
    rhythm_off: int = 0                                     # notes justes mais decalees dans la mesure
    groups: Dict[int, Counter] = field(default_factory=dict)  # groupe de 8 mesures -> compteurs

    @property
    def f1(self) -> float:
        covered = self.counts["correcte"] + self.counts["octave"] + self.counts["voisine"] + self.counts["autre_hauteur"] + self.counts["manquante"]
        return 2 * self.counts["correcte"] / max(1, self.n_audio + covered)

    def table(self) -> str:
        n = max(1, sum(self.counts.values()))
        lines = [f"[{self.name or '?'} / {self.which}] {self.n_audio} notes transcrites, reference {self.n_truth} notes/boucle, "
                 f"decalage {self.shift:+d} demi-ton(s) ; F1 ~ {self.f1:.2f}"]
        for c in CATEGORIES:
            lines.append(f"    {c:15s} {self.counts[c]:5d}  {self.counts[c] / n:5.0%}")
        if self.cause:
            lines.append(f"    dont, pour les notes fausses/manquantes : {self.cause['jamais_detectee']} jamais detectee(s), "
                         f"{self.cause['detectee_non_retenue']} detectee(s) mais non retenue(s) (choix de la melodie)")
        lines.append(f"    decalages rythmiques (note juste, mauvaise place dans la mesure) : {self.rhythm_off}")
        if self.groups:
            lines.append("    par groupe de 8 mesures de la reference : " + " | ".join(
                f"{8 * g + 1}-{8 * g + 8}: {c['ok']}/{c['ok'] + c['-'] + c['x']}" for g, c in sorted(self.groups.items())))
        return "\n".join(lines)


def evaluate(events: dict, truth: List[Tuple[int, float, int]], bar_q: float, which: str = "final_q", name: str = "",
             shift: Optional[int] = None, reps: int = 14) -> EvalResult:
    """`which` : 'raw_q' (avant consensus) ou 'final_q' (apres)."""
    qn = events[which]
    audio = [int(x[2]) for x in qn]
    tp = [t[0] for t in truth]
    res = EvalResult(name=name, which=which, n_audio=len(audio), n_truth=len(tp))
    if not audio or not tp:
        return res
    res.shift = auto_shift(audio, tp) if shift is None else shift
    shifted = [p + res.shift for p in audio]
    ops = align(shifted, tp, reps)
    meter = events["meter"]
    qb, n_beats, phase = float(meter["qb"]), float(meter["n_beats"]), float(meter["phase"])
    raw = events.get("raw", [])
    times = [float(x[3]) for x in qn]

    def raw_has(pitch: int, t0: float, t1: float) -> bool:
        return any(abs(e[2] + res.shift - pitch) % 12 == 0 and e[1] >= t0 - 0.05 and e[0] <= t1 + 0.05 for e in raw)

    diffs = []
    for op, ai, tj in ops:
        if op == "=":
            a_pos = (float(qn[ai][0]) - phase) % n_beats
            t_pos = (truth[tj][1] / qb) % n_beats
            diffs.append(((a_pos - t_pos + n_beats / 2) % n_beats) - n_beats / 2)
    mode = float(np.median(diffs)) if diffs else 0.0
    tol = 0.3
    for k, (op, ai, tj) in enumerate(ops):
        g = (truth[tj][2] - 1) // 8 if tj is not None else None
        if op == "=":
            res.counts["correcte"] += 1
            a_pos = (float(qn[ai][0]) - phase) % n_beats
            t_pos = (truth[tj][1] / qb) % n_beats
            if abs((((a_pos - t_pos + n_beats / 2) % n_beats) - n_beats / 2) - mode) > tol:
                res.rhythm_off += 1
        elif op == "x":
            diff = abs(shifted[ai] - tp[tj])
            res.counts["octave" if diff % 12 == 0 else ("voisine" if diff <= 2 else "autre_hauteur")] += 1
            t0 = times[ai]
            t1 = times[ai + 1] if ai + 1 < len(times) else t0 + 0.5
            res.cause["detectee_non_retenue" if raw_has(tp[tj], t0, t1) else "jamais_detectee"] += 1
        elif op == "+":
            res.counts["en_trop"] += 1
        else:
            res.counts["manquante"] += 1
            prev = next((ai_ for o, ai_, _ in reversed(ops[:k]) if ai_ is not None), None)
            nxt = next((ai_ for o, ai_, _ in ops[k + 1:] if ai_ is not None), None)
            t0 = times[prev] if prev is not None else 0.0
            t1 = times[nxt] if nxt is not None else t0 + 1.0
            res.cause["detectee_non_retenue" if raw_has(tp[tj], t0, t1) else "jamais_detectee"] += 1
        if g is not None and op in ("=", "x", "-"):
            res.groups.setdefault(g, Counter())["ok" if op == "=" else op] += 1
    return res


# ------------------------------------------------------------------------------------------------------ corpus
def _convert(audio: Path, work: Path, meta: dict) -> Path:
    from .pipeline import AudioOptions, to_musicxml
    opts = AudioOptions(auto_install=False, time_sig=meta.get("mesure"), tempo=meta.get("tempo"), danse=meta.get("danse"),
                        loops=meta.get("boucles", "auto"), quantize=meta.get("quantifier", "auto"),
                        **{k: v for k, v in meta.get("options", {}).items() if k in ("onset_thr", "frame_thr", "min_len_ms", "verify", "engine")})
    to_musicxml(audio, work, opts)
    return work / f"{audio.stem}_events.json"


def run_case(name: str, audio: Path, reference: Path, meta: Optional[dict] = None, workdir: Optional[Path] = None) -> Dict[str, EvalResult]:
    meta = meta or {}
    work = Path(workdir or tempfile.mkdtemp(prefix="audio_eval_"))
    ev = load_events(_convert(audio, work, meta))
    truth, bar = truth_notes(reference)
    return {w: evaluate(ev, truth, bar, w, name, meta.get("decalage")) for w in ("raw_q", "final_q")}


def run_corpus(corpus: Path, baseline: Optional[Path] = None, out=print) -> Dict[str, Dict[str, float]]:
    """Un sous-dossier par enregistrement : un fichier audio + un .musicxml de reference (+ meta.json : mesure, tempo, danse, decalage, options)."""
    results: Dict[str, Dict[str, float]] = {}
    for d in sorted(p for p in Path(corpus).iterdir() if p.is_dir()):
        audio = next((f for f in sorted(d.iterdir()) if f.suffix.lower() in AUDIO_EXT), None)
        ref = next((f for f in sorted(d.iterdir()) if f.suffix.lower() in (".musicxml", ".mxl", ".xml")), None)
        if audio is None or ref is None:
            out(f"[{d.name}] ignore (il faut un fichier audio ET une reference .musicxml)")
            continue
        meta = json.loads((d / "meta.json").read_text(encoding="utf8")) if (d / "meta.json").exists() else {}
        try:
            res = run_case(d.name, audio, ref, meta)
        except Exception as exc:                                    # noqa: BLE001 - un enregistrement en echec n'arrete pas le corpus
            out(f"[{d.name}] ECHEC : {type(exc).__name__}: {exc}")
            continue
        for r in res.values():
            out(r.table())
        results[d.name] = {"f1_avant": round(res["raw_q"].f1, 3), "f1_apres": round(res["final_q"].f1, 3)}
    if baseline and Path(baseline).exists():
        base = json.loads(Path(baseline).read_text(encoding="utf8"))
        out("\nEcart a la reference chiffree (" + str(baseline) + ") :")
        for k, v in results.items():
            b = base.get(k)
            ref = f"  (reference {b['f1_apres']:.2f}, ecart {v['f1_apres'] - b['f1_apres']:+.2f})" if b else "  (pas de reference)"
            out(f"  {k:30s} F1 apres consensus {v['f1_apres']:.2f}{ref}")
    return results


# ------------------------------------------------------------------------------------------------------ banc d'essai synthetique
def synthetic_cases(root: Path, seed: int = 11) -> Path:
    """Cree dans `root` un corpus SYNTHETIQUE degrade (aucun enregistrement reel) : sert a verifier les mecanismes, pas a mesurer le monde reel."""
    import random

    from music21 import metadata, stream

    from .rhythm import QNote
    from .score import build_score
    from .synth import degrade_notes, synth
    sys_path_added = False
    import sys
    tests = Path(__file__).resolve().parents[2] / "tests"
    if str(tests) not in sys.path:
        sys.path.insert(0, str(tests))
        sys_path_added = True
    try:
        from make_synth_audio import tune_34, tune_44, tune_68
    finally:
        if sys_path_added:
            sys.path.remove(str(tests))
    cases = [
        ("reel_perte25", tune_44, 100.0, "4/4", dict(drop=0.25, octave=0.05, extra=0.05)),
        ("jig_perte30_accomp", tune_68, 110.0, "6/8", dict(drop=0.30, octave=0.05, extra=0.05, chords_every=2.0)),
        ("valse_perte20", tune_34, 100.0, "3/4", dict(drop=0.20, octave=0.03, extra=0.04)),
    ]
    root = Path(root)
    for name, tune, bpm, ts, deg in cases:
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        base = tune()
        period = max(s + dd for _, s, dd in base)
        n_beats = {"4/4": 4, "6/8": 2, "3/4": 3}[ts]
        period = float(int(period / n_beats + 0.999) * n_beats)
        notes = list(base)
        reps = 4
        rnd = random.Random(seed)
        played: list = []
        for c in range(reps):
            played += degrade_notes([(m, s + c * period, dd) for m, s, dd in base], rnd, **deg)
        synth(played, bpm, d / "enregistrement.wav")
        qn = [QNote(s, dd, m, 0.8, 0.0) for m, s, dd in notes]
        qb = 1.5 if ts == "6/8" else 1.0
        sc, _ = build_score(qn, n_beats=n_beats, phase=0, qb=qb, ts=ts, bpm_beat=bpm, d=3 if ts == "6/8" else 4, title=name)
        sc.metadata = metadata.Metadata(title=name)
        assert isinstance(sc, stream.Score)
        sc.write("musicxml", fp=str(d / "reference.musicxml"))
        (d / "meta.json").write_text(json.dumps({"mesure": ts, "tempo": f"{bpm:g}" if ts != "6/8" else f"4.={bpm:g}"}), encoding="utf8")
    return root

