"""The project's logger (python/src/forge_importer/log.py), loaded by path: it uses only the standard
library, so a GPU machine that has torch and triton but not the importer's dependencies can use it."""

import importlib.util
import sys
from pathlib import Path

_path = Path(__file__).resolve().parents[2] / "python" / "src" / "forge_importer" / "log.py"
_spec = importlib.util.spec_from_file_location("forge_log", _path)
assert _spec and _spec.loader
log = importlib.util.module_from_spec(_spec)
sys.modules["forge_log"] = log  # logging.Logger names are fine, but dataclass-style lookups want it registered
_spec.loader.exec_module(log)
