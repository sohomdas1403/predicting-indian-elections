# helper functions

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # the repository root (one level above code/)
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"

