"""Mode --debug : rend visibles les erreurs que le programme avale volontairement (export TEF, recuperation de systemes...).

Hors mode debug, ces erreurs restent silencieuses (la conversion continue) ; avec --debug, chacune est ecrite
sur stderr avec sa trace, pour qu'un bug ne se cache plus derriere un « tout va bien ».
"""
from __future__ import annotations

import sys
import traceback

_DEBUG = False


def set_debug(value: bool) -> None:
    global _DEBUG
    _DEBUG = bool(value)


def is_debug() -> bool:
    return _DEBUG


def swallowed(where: str, exc: BaseException) -> None:
    """A appeler dans un `except Exception as e:` dont on ignore volontairement l'erreur."""
    if not _DEBUG:
        return
    print(f"[debug] erreur ignoree dans « {where} » : {type(exc).__name__}: {exc}", file=sys.stderr)
    print("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)), file=sys.stderr)


def debug(msg: str) -> None:
    if _DEBUG:
        print(f"[debug] {msg}", file=sys.stderr)
