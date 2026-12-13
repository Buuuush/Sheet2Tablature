"""Choix automatique de la transposition la plus jouable sur le clavier (utile surtout pour les enregistrements, souvent dans
une autre tonalite que Sol/Do)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Optional, Tuple

from .analysis import analyze
from .solver import Options, solve


def _cost(sol) -> float:
    st = sol.stats
    out_of_range = 0
    for n in sol.notes:
        m = re.match(r"(\d+) note\(s\) hors etendue", n)
        if m:
            out_of_range += int(m.group(1))
    return st.get("boutons_3e_rangee", 0) + 0.05 * st.get("changements_de_soufflet", 0) + 2.0 * out_of_range


def best_transposition(xml: Path, *, clavier: str = "auto", keyboards_file: Optional[str] = None, rh_index: int = 0,
                       lh_index: Optional[int] = None, time_sig: Optional[str] = None,
                       candidates=range(-6, 7)) -> Tuple[int, Dict[int, float]]:
    """Retourne (demi-tons, tableau des couts). On ne transpose que si le gain est net (>= 10 % et >= 3 points de cout)."""
    table: Dict[int, float] = {}
    for k in candidates:
        piece = analyze(xml, transpose=k, rh_index=rh_index, lh_index=lh_index, time_sig=time_sig)
        sol = solve(piece, Options(clavier=clavier, lh_mode="none", auto_harmony=False, keyboards_file=keyboards_file))
        table[k] = _cost(sol)
    base = table.get(0, max(table.values()))
    best = min(table, key=lambda k: (table[k], abs(k)))
    if best != 0 and (base - table[best] >= 3 and table[best] <= 0.9 * base):
        return best, table
    return 0, table
