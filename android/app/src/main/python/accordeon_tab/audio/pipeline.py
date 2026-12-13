"""Orchestration : audio -> MusicXML (+ MIDI, piano-roll, controle d'ecoute) pour le reste du programme."""
from __future__ import annotations

import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Tuple

from .. import diag
from . import cache as _cache
from . import danse as _danse
from . import loops as _loops
from . import melody as _mel
from . import rhythm as _rh
from .io import AudioError, load_audio, probe_duration, read_tags
from .report import assess, listening_mix, listening_mix_real, piano_roll, trim_held_tail, weak_sections
from .score import build_score


@dataclass
class AudioOptions:
    start: Optional[float] = None          # secondes (debut de l'extrait)
    end: Optional[float] = None
    engine: str = "auto"                   # auto | basic-pitch | pyin
    time_sig: Optional[str] = None         # mesure forcee (3/4, 4/4, 2/2, 6/8...)
    tempo: Optional[str] = None            # pulsation forcee : 100, 4=100, 2=60...
    quantize: str = "auto"                 # auto | binaire | ternaire
    listen: bool = False                   # ecrit le controle d'ecoute (stereo original / transcription)
    auto_install: bool = True
    loops: str = "auto"                    # consensus sur les boucles : auto | non
    danse: Optional[str] = None            # indice de style : reel, jig, valse... (voir danse.py)
    verify: bool = False                   # 2e detecteur (pYIN) : confiance par note
    cache: bool = True                     # cache de la detection des notes
    max_minutes: float = 15.0              # garde-fou : au-dela, demander --debut/--fin (0 = pas de limite)
    onset_thr: float = 0.5                 # seuils de Basic Pitch (reglables pour un balayage sur corpus)
    frame_thr: float = 0.3
    min_len_ms: float = 50.0
    split_db: float = 4.0                  # mode voix : creux/montee d'energie (dB) a partir duquel une note est coupee (plus grand = moins de coupures)
    grid_fine: bool = False                # toutes les notes a la demi-case (moins de decalage a la grille ; tablature en notes plus courtes)
    voix: bool = False                     # chant : pYIN (une seule ligne), notes coupees aux attaques, debuts recales sur l'attaque
    dump_events: bool = True               # ecrit NOM_events.json (notes brutes, melodie, quantification) pour tools/eval_audio.py


@dataclass
class AudioInfo:
    title: str = ""
    artist: str = ""
    duration: float = 0.0
    engine: str = ""
    bpm_quarter: float = 0.0
    time_sig: str = ""
    key: str = ""
    n_notes: int = 0
    n_events: int = 0
    ornaments: int = 0
    coverage: float = 0.0
    beat_cv: float = 0.0
    quant_err: float = 0.0
    grid: int = 4
    off_scale: float = 0.0
    weak: list = field(default_factory=list)
    contrast: float = 0.0
    unreliable: str = ""
    notes: List[str] = field(default_factory=list)       # remarques a verifier
    infos: List[str] = field(default_factory=list)       # simples informations
    files: dict = field(default_factory=dict)
    loop: Any = None                                     # loops.LoopInfo
    danse: str = ""
    octave_fixed: int = 0
    voice_split: int = 0
    voice_fine: int = 0
    voice_snap: int = 0
    unconfirmed: int = 0
    cached: bool = False
    measure_status: dict = field(default_factory=dict)   # {"douteuses": [...], "variations": [...], "total": n}


def _say(msg: str) -> None:
    print(f"[audio] {msg}", file=sys.stderr)


def _lib_version(engine: str) -> str:
    """Version de la bibliotheque de detection (fait partie de la cle de cache : un modele different = une autre detection)."""
    try:
        from importlib.metadata import version
        return version("basic-pitch" if engine == "basic-pitch" else "librosa")
    except Exception as exc:                                    # noqa: BLE001
        diag.swallowed("pipeline._lib_version", exc)
        return "?"


def parse_tempo(s: str) -> float:
    """'100' -> 100 noires/min ; '2=60' -> 120 ; '4.=60' -> 90 ; '8=200' -> 100."""
    m = re.match(r"\s*(?:(\d+)(\.?)\s*=\s*)?(\d+(?:[.,]\d+)?)\s*$", s or "")
    if not m:
        raise AudioError(f"tempo illisible : '{s}' (attendu 100, 4=100, 2=60...)")
    unit = {"1": 4.0, "2": 2.0, "4": 1.0, "8": 0.5, "16": 0.25}.get(m.group(1) or "4", 1.0)
    if m.group(2):
        unit *= 1.5
    return float(m.group(3).replace(",", ".")) * unit


def to_musicxml(src: str | Path, outdir: str | Path, opts: Optional[AudioOptions] = None) -> Tuple[Path, AudioInfo]:
    """Transcrit la melodie d'un enregistrement. Retourne (chemin du MusicXML, informations). Leve AudioError si impossible."""
    import numpy as np
    opts = opts or AudioOptions()
    src, outdir = Path(src), Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    from importlib.util import find_spec
    needed = ["librosa", "mutagen"] + ([] if opts.engine == "pyin" else ["basic_pitch", "onnxruntime"])
    missing = [m for m in needed if find_spec(m) is None]
    if missing:                                     # jamais d'installation pendant la conversion : on dit quoi faire
        raise AudioError("Composants audio manquants (" + ", ".join(missing) + "). Dans un environnement virtuel, lancez une fois : "
                         "accordeon-tab --installer-audio")
    t_start = time.time()
    info = AudioInfo()
    info.title, info.artist = read_tags(src)
    if opts.max_minutes:
        total = probe_duration(src)
        if total:
            eff = (min(opts.end, total) if opts.end else total) - (opts.start or 0.0)
            if eff > opts.max_minutes * 60:
                raise AudioError(f"{src.name} dure {total / 60:.0f} min : trop long pour une transcription fiable et rapide (limite {opts.max_minutes:.0f} min). "
                                 f"Donnez un extrait avec --debut et --fin (ex. --debut 0:30 --fin 3:30), ou relevez la limite (--duree-max MIN, 0 = aucune).")

    y, sr = load_audio(src, 22050, opts.start, opts.end)
    t0 = opts.start or 0.0
    info.duration = len(y) / sr
    _say(f"{src.name} : {info.duration:.0f} s" + (f" (extrait {t0:.0f}-{opts.end:.0f} s)" if opts.start or opts.end else ""))

    # accordage de reference (beaucoup d'enregistrements ne sont pas a La = 440) : correction avant l'estimation des hauteurs
    tuning = 0.0
    scale = 1.0
    y_pitch = y
    try:
        import librosa
        tuning = float(librosa.estimate_tuning(y=y, sr=sr))
        if abs(tuning) >= 0.15:
            r = 2.0 ** (-tuning / 12.0)
            y_pitch = librosa.resample(y, orig_sr=int(sr * r), target_sr=sr).astype(np.float32)
            scale = r                                           # t_original = t_corrige * r
            info.infos.append(f"Lecture audio : accordage corrige de {-tuning * 100:+.0f} cents (enregistrement a {tuning * 100:+.0f} cents de La 440).")
    except Exception as exc:
        diag.swallowed("pipeline.to_musicxml", exc)
        pass

    eng = opts.engine
    avail = _mel.available_engines()
    if eng == "auto":
        eng = "pyin" if opts.voix else ("basic-pitch" if avail.get("basic-pitch") else "pyin")     # une voix = une seule ligne : pYIN

    def detect(engine: str):
        """Detection avec cache (la partie lente) ; les temps rendus sont ceux du signal corrige, avant remise a l'echelle."""
        key = None
        if opts.cache:
            try:
                key = _cache.make_key(src, engine=engine, start=opts.start, end=opts.end, tuning=round(tuning, 3), lib=_lib_version(engine),
                                      onset=opts.onset_thr, frame=opts.frame_thr, minlen=opts.min_len_ms)
            except OSError as exc:
                diag.swallowed("pipeline.detect", exc)
        evs = _cache.load(key) if key else None
        if evs is not None:
            if engine == eng:
                info.cached = True
            return evs
        evs = (_mel.basic_pitch_events(y_pitch, sr, min_len_ms=opts.min_len_ms, onset_thr=opts.onset_thr, frame_thr=opts.frame_thr)
               if engine == "basic-pitch" else _mel.pyin_events(y_pitch, sr))
        if key:
            _cache.store(key, evs)
        return evs
    _say(f"detection des notes ({eng})...")
    events = detect(eng)
    if info.cached:
        _say("(resultat du cache : detection deja faite pour ce fichier et ces reglages)")
    for e in events:
        e.start *= scale
        e.end *= scale
    info.engine, info.n_events = eng, len(events)
    if len(events) < 8:
        raise AudioError("presque aucune note detectee : l'enregistrement est-il trop faible, ou sans melodie ?")

    _say(f"{len(events)} notes brutes ; choix de la melodie...")
    mel, mstat = _mel.select_melody(events)
    mel, n_spikes = _mel.remove_spikes(mel, 0.30, 7)               # attaques de basse / parasites isoles
    mel = [n for n in mel if n.end - n.start >= 0.08]
    if opts.voix:
        mel, info.voice_split, info.voice_snap = _mel.refine_with_attacks(mel, y, sr, split_db=opts.split_db)
    mel, info.octave_fixed = _mel.fix_octave_outliers(mel)        # note isolee a l'octave de ses voisines (doublure, harmonique)
    if opts.verify:
        if eng == "pyin":
            info.infos.append("Lecture audio : --verifier sans effet avec le moteur pYIN (meme detecteur).")
        elif not _mel.available_engines().get("pyin"):
            info.notes.append("--verifier : librosa/pYIN indisponible, aucune confirmation faite.")
        else:
            _say("2e detecteur (pYIN) pour la confiance par note...")
            py = detect("pyin")
            for e in py:
                e.start *= scale
                e.end *= scale
            mel, info.unconfirmed = _mel.confirm_with_pyin(mel, py)
    info.coverage = float(mstat["couverture"])
    if len(mel) < 8:
        raise AudioError("melodie introuvable parmi les notes detectees.")

    # --- rythme
    dz = _danse.get(opts.danse)
    forced_sig = opts.time_sig or (dz.time_sig if dz else None)           # une mesure donnee a la main prime sur la danse
    quant = opts.quantize if (opts.quantize != "auto" or not dz) else dz.quantize
    if dz:
        info.danse = dz.name
    forced_n = forced_qb = forced_ts = None
    if forced_sig:
        forced_n, forced_qb, forced_ts = _rh.parse_meter(forced_sig)
    hint = None
    if opts.tempo:
        q_bpm = parse_tempo(opts.tempo)
        hint = q_bpm / (forced_qb or 1.0)
    env, low = _rh.onset_envelopes(y, sr)
    _say("battue et mesure...")
    # la battue s'appuie sur l'audio ET sur les attaques de la melodie retenue (plus precises que l'enveloppe du melange)
    comb = env / (float(env.max()) or 1.0) + 2.0 * _rh.melody_envelope(mel, len(env), sr)
    beats, bpm_beat = _rh.track_beats(comb, sr, hint)
    if dz and not hint:
        beats, bpm_beat, fixed = _danse.fix_tempo_octave(beats, bpm_beat, dz.bpm)
        if fixed:
            info.notes.append(f"Battue corrigee d'un facteur 2 ({'un temps sur deux gardes' if fixed == 'moitie' else 'temps intermediaires ajoutes'}) "
                              f"pour rester dans la plage d'un(e) {dz.label} : verifiez le tempo.")
    info.beat_cv = _rh.beat_regularity(beats)
    rep = _rh.repetition_scores(beats, mel)
    n_beats, phase, contrast = _rh.detect_meter(beats, env, low, sr, forced_sig, rep)
    info.contrast = contrast
    if forced_n:
        n_beats, qb, ts = forced_n, forced_qb, forced_ts
    else:
        qb, ts = 1.0, f"{n_beats}/4"
    info.time_sig = ts
    info.bpm_quarter = bpm_beat * qb

    tl = _rh.Timeline(beats)                          # temps relatifs au debut de l'extrait
    pos = tl.pos(np.array([n.start for n in mel]))
    d, qerr, errs = _rh.choose_grid(pos, quant)
    if forced_sig and qb == 1.5 and quant == "auto":
        d = 3                                       # mesure composee imposee (6/8, 9/8, 12/8) : les croches sont des tiers de pulsation
    info.grid, info.quant_err = d, qerr
    compound = False
    if not forced_sig and d == 3 and n_beats in (2, 3, 4):
        # pulsation subdivisee en 3 : mesure composee (jig 6/8, slip jig 9/8, 12/8) et non « n/4 avec triolets »
        qb, ts, compound = 1.5, f"{3 * n_beats}/8", True
        info.time_sig = ts
        info.bpm_quarter = bpm_beat * qb
    qnotes, ornaments, info.voice_fine, d_eff = _rh.quantize_notes_ex(mel, tl, d, subdivide=opts.voix, fine=opts.grid_fine)
    d_grid, d = d, d_eff                                              # d = resolution EFFECTIVE (2x la grille si des cases ont ete subdivisees)
    qnotes, held = trim_held_tail(qnotes, n_beats, phase)
    if held:
        info.notes.append(f"Fin de morceau tenue (notes prolongees sur {held + 1} mesures : fondu, accord tenu ?) : raccourcie a une mesure.")
    info.ornaments, info.n_notes = ornaments + n_spikes, len(qnotes)
    if len(qnotes) < 4:
        raise AudioError("trop peu de notes apres quantification.")
    raw_q = qnotes
    weak = weak_sections(raw_q, tl, n_beats, phase)                    # mesure sur la lecture brute : le consensus lisserait ces signaux
    qnotes, linfo = _loops.apply_consensus(qnotes, n_beats, phase, d, lambda p: float(tl.time(p)), opts.loops)
    info.loop = linfo
    info.n_notes = len(qnotes)

    score, sinfo = build_score(qnotes, n_beats=n_beats, phase=phase, qb=qb, ts=ts, bpm_beat=bpm_beat, d=d,
                               title=info.title or src.stem)
    info.key = sinfo["tonalite"]
    info.off_scale = float(sinfo["hors_gamme"])

    # --- sorties
    stem = src.stem
    xml = outdir / f"{stem}.musicxml"
    score.write("musicxml", fp=str(xml))
    info.files["musicxml"] = xml
    try:
        mid = outdir / f"{stem}.mid"
        score.write("midi", fp=str(mid))
        info.files["midi"] = mid
    except Exception as exc:
        diag.swallowed("pipeline.to_musicxml", exc)
        pass
    bar_times = [float(tl.time(phase + k * n_beats)) for k in range(-1, int((len(beats) - phase) / n_beats) + 1)]
    pr = piano_roll(outdir / f"{stem}_pianoroll.png", events, mel, beats, bar_times, 0.0, min(info.duration, 90.0))
    if pr:
        info.files["pianoroll"] = pr
    if opts.listen:
        lm = listening_mix(outdir / f"{stem}_ecoute", y, sr, qnotes, tl, beats)
        if lm:
            info.files["ecoute"] = lm
        lr = listening_mix_real(outdir / f"{stem}_ecoute_reel", y, sr, mel)
        if lr:
            info.files["ecoute_reel"] = lr

    info.weak = weak
    if weak:
        def fmt(t):
            return f"{int(t // 60)}:{int(t % 60):02d}"
        desc = "; ".join(f"mesures {a}-{b} ({fmt(t0)}-{fmt(t1)} : {', '.join(r)})" for a, b, t0, t1, r in weak[:6])
        info.notes.append(f"Passages de lecture douteuse (le musicien joue peut-etre autre chose que le theme, ou l'accompagnement couvre la melodie) : "
                          f"{desc}{' ...' if len(weak) > 6 else ''}.")
    # --- consensus des boucles, octaves, confiance
    if linfo.applied:
        (info.notes if linfo.variations else info.infos).append(linfo.summary())
    elif opts.loops == "auto":
        info.infos.append(linfo.summary())
    if opts.voix:
        info.infos.append(f"Mode voix : {info.voice_split} note(s) coupee(s) a une attaque franche (meme hauteur rechantee), {info.voice_snap} debut(s) recale(s) sur l'attaque acoustique, "
                          f"{info.voice_fine} note(s) placee(s) a la demi-case (ornements chantes gardes au lieu d'etre fondus en une seule note).")
    if info.octave_fixed:
        info.infos.append(f"Lecture audio : {info.octave_fixed} note(s) isolee(s) ramenee(s) a l'octave de leurs voisines (doublure ou harmonique probable).")
    if opts.verify and info.unconfirmed:
        info.infos.append(f"Lecture audio : {info.unconfirmed} note(s) non confirmee(s) par le 2e detecteur (pesent moins dans le vote des boucles).")
    n_bars = int(sinfo["mesures"])
    weak_bars = sorted({m for a_, b_, *_ in weak for m in range(a_, b_ + 1)})
    info.measure_status = {"total": n_bars, "douteuses": weak_bars, "variations": list(linfo.variations)}
    if weak_bars or linfo.variations:
        n_sure = n_bars - len(set(weak_bars) | set(linfo.variations))
        info.infos.append(f"Fiabilite par mesure : {max(0, n_sure)} sure(s) sur {n_bars} ; {len(weak_bars)} dans un passage douteux ; "
                          f"{len(linfo.variations)} ou les passes divergent. A verifier en priorite : les mesures douteuses (extraits _douteux*.png).")
    if not forced_sig:
        hint_txt = _danse.suggest(ts, compound, d)
        if hint_txt:
            info.infos.append("Lecture audio : " + hint_txt)
    # extraits piano-roll limites aux passages douteux (revue humaine ciblee)
    crops = []
    for i, (_a, _b, t0_, t1_, _r) in enumerate(weak[:4], 1):
        cp = piano_roll(outdir / f"{stem}_douteux{i}.png", events, mel, beats, bar_times, float(t0_), float(t1_))
        if cp:
            crops.append(cp)
    if crops:
        info.files["douteux"] = crops
    if opts.dump_events:
        try:
            from .evaluation import write_events
            info.files["events"] = write_events(outdir / f"{stem}_events.json", events=events, mel=mel, raw_q=raw_q, final_q=qnotes,
                                                meter={"n_beats": n_beats, "phase": phase, "qb": qb, "d": d, "ts": ts, "bpm_beat": bpm_beat},
                                                info=info, tl=tl)
        except Exception as exc:                                # noqa: BLE001 - un journal d'evaluation ne doit jamais bloquer la conversion
            diag.swallowed("pipeline.write_events", exc)
    info.unreliable, extra = assess(beat_cv=info.beat_cv, quant_err=qerr, coverage=info.coverage, contrast=contrast,
                                    n_notes=info.n_notes, duration=info.duration, ornaments=ornaments,
                                    forced_meter=bool(forced_sig), off_scale=float(sinfo["hors_gamme"]), key=info.key)
    info.notes += extra
    grid_name = {4: "double-croche", 3: "triolet", 6: "triolet de double-croche", 8: "triple-croche", 2: "croche"}.get(d_grid, str(d_grid))
    info.infos.append(
        f"Lecture audio ({eng}) : {info.n_notes} notes de melodie retenues sur {len(events)} detectees (couverture {info.coverage:.0%}), "
        f"tempo ~{(bpm_beat if compound else info.bpm_quarter):.0f} {'a la noire pointee' if compound else 'a la noire'}, mesure {ts}{' (forcee)' if forced_sig else (' (composee, detectee)' if compound else '')}, tonalite {info.key}, "
        f"grille {grid_name} (erreur {qerr:.0%}), regularite des temps {info.beat_cv:.0%}, notes hors gamme {info.off_scale:.0%}.")
    if sinfo.get("anacrouse"):
        info.infos.append("Lecture audio : anacrouse detectee (premiere mesure incomplete).")
    _say(f"termine en {time.time() - t_start:.0f} s : {info.n_notes} notes, {sinfo['mesures']} mesures, {ts}, ~{info.bpm_quarter:.0f} bpm, {info.key}")
    return xml, info
