# helper functions

from pathlib import Path
from sklearn.base import BaseEstimator, TransformerMixin

ROOT = Path(__file__).resolve().parents[1]   # the repository root (one level above code/)
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"

class AddInteractions(BaseEstimator, TransformerMixin):
    """Append constituency x candidate interaction columns to a DataFrame."""
    def __init__(self, constituency, candidate):
        self.constituency = constituency
        self.candidate = candidate

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.constituency:
            for k in self.candidate:
                X[f"{c}_x_{k}"] = X[c] * X[k]
        return X