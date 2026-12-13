"""Configuration de homr dans l'app (remplace le `globals.py` Kivy d'Andromr, https://github.com/aicelen/Andromr, AGPL-3.0)."""
import os
from pathlib import Path

try:                                   # Chaquopy : le module `java` n'existe que sur Android
    import java  # type: ignore  # noqa: F401
    platform = "android"
except ImportError:
    platform = "linux"

APP_PATH = str(Path(__file__).resolve().parent.parent)      # les tokenizers sont sous <APP_PATH>/homr/transformer/
MODEL_STORAGE = os.environ.get("ACCORDEON_MODELS") or os.path.join(os.path.expanduser("~"), ".accordeon_tab", "models")

MODEL_BASE_URL = "https://github.com/aicelen/Andromr/releases/download/v1.0/"
MODEL_HASHES = {          # SHA256 des archives, identiques a celles d'Andromr (verifiees au telechargement)
    "segnet_308_int8.zip": "2c7ba2ad87a20f11b5122ce76cb244167ba67c2d0be962ac55f746f6ef03f377",
    "encoder_414_int8.zip": "69e2c54bf46bb8d48ee23bd8e8b90edb0da699c79a3ec118b310177ae6c48332",
    "decoder_414_int8.zip": "1d0c29a5be7b52a35dc6a1d1d43282e95ce1297e8de656540eecd3ee99201060",
}


class AppData:
    def __init__(self) -> None:
        self.threads = max(1, min(4, (os.cpu_count() or 2) // 2))
        self.hashes = MODEL_HASHES
        self.homr_progress = 0
        self.homr_state = ""
        self.download_progress = 0
        self.downloaded_assets = ""


appdata = AppData()
