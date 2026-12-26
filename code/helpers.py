"""Shared paths, feature lists, model steps, baselines and scoring functions."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]   # the repository root (one level above code/)
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"

# ---------------------------------------------------------------- names
STATE_NAMES = {
    "AP": "Andhra Pradesh", "AR": "Arunachal Pradesh", "AS": "Assam", "BR": "Bihar", "CG": "Chhattisgarh", "DL": "Delhi",
    "GA": "Goa", "GJ": "Gujarat", "HP": "Himachal Pradesh", "HR": "Haryana", "JH": "Jharkhand", "JK": "Jammu & Kashmir",
    "KA": "Karnataka", "KL": "Kerala", "MH": "Maharashtra", "ML": "Meghalaya", "MN": "Manipur", "MP": "Madhya Pradesh",
    "MZ": "Mizoram", "NL": "Nagaland", "OD": "Odisha", "PB": "Punjab", "PY": "Puducherry", "RJ": "Rajasthan",
    "SK": "Sikkim", "TG": "Telangana", "TN": "Tamil Nadu", "TR": "Tripura", "UK": "Uttarakhand", "UP": "Uttar Pradesh",
    "WB": "West Bengal",
}

# Party names for figures and tables, where Lok Dhaba's differ from common usage
PARTY_NAMES = {
    "AAAP": "AAP", "JKPDP": "PDP", "JKN": "NC", "United Democratic Party": "UDP", "Tipra Motha Party": "TMP", "AITC": "TMC", "CPM": "CPI(M)",
    "ADMK": "AIADMK", "SHS": "Shiv Sena",
}

# ---------------------------------------------------------------- features
# "independent" is left out: it is identical to party_type == "Independents".
HISTORY = ["party_prev_share", "party_prev_won", "party_prev_contested", "party_prev_lead", "own_prev_share",
           "party_prev_state_seatshare", "party_prev_state_largest"]
CANDIDATE = ["incumbent", "recontest", "turncoat", "same_constituency", "terms_before", "contested_before"]
RACE = ["n_candidates", "log_electors"]
CATEGORICAL = {"party_type": "Independents", "sex": "M", "constituency_type": "GEN"}   # column: reference category
SHRUG = ["sc_share", "st_share", "literacy", "agri_share", "manuf_share", "large_firm_share", "nl_level", "nl_growth"]

BINARY = ["party_prev_won", "party_prev_contested", "party_prev_state_largest",
          "incumbent", "recontest", "turncoat", "same_constituency"]

FEATURE_SETS = {
    "A": HISTORY + CANDIDATE + RACE + list(CATEGORICAL),            # election history and candidates
    "B": HISTORY + CANDIDATE + RACE + list(CATEGORICAL) + SHRUG,    # A + constituency data
}

# ---------------------------------------------------------------- model steps
class AddInteractions(BaseEstimator, TransformerMixin):
    """Append constituency x candidate interaction columns to a DataFrame.

    Every column in `constituency` is multiplied by every column in `candidate`, and by every
    column whose name starts with `prefix` (the party-type dummies).
    """
    def __init__(self, constituency, candidate, prefix=None):
        self.constituency = constituency
        self.candidate = candidate
        self.prefix = prefix

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        dummies = [c for c in X.columns if self.prefix and c.startswith(self.prefix)]
        new = {f"{c} x {k}": X[c] * X[k] for c in self.constituency for k in list(self.candidate) + dummies}
        return pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)

# ---------------------------------------------------------------- probabilities and scores
def normalize_within_race(p, race_id):
    """Rescale candidate probabilities so that they sum to 1 in each race."""
    p = pd.Series(np.clip(np.asarray(p, dtype=float), 1e-6, 1))      # avoids 0/0 and log(0)
    return (p / p.groupby(np.asarray(race_id)).transform("sum")).to_numpy()


def predicted_winners(df, score):
    """One row per race: the candidate with the highest score. Races where every score is missing are left out.

    Ties go to the first row; rows are sorted by name in the clean data, so this is unrelated to the result.
    """
    score = pd.Series(np.asarray(score, dtype=float), index=df.index).dropna()
    return df.loc[score.groupby(df.loc[score.index, "race_id"]).idxmax()]


def race_log_loss(df, p):
    """Mean of -log(probability given to the actual winner), with one winner per race."""
    p = np.asarray(p)
    return -np.log(p[df["win"].to_numpy() == 1]).mean()


def evaluate(df, score, probabilities=True):
    """Accuracy overall and by state, log loss, and predicted and actual seats per party.

    A race where a baseline makes no pick counts as wrong in `accuracy`.
    """
    n_races = df["race_id"].nunique()
    picks = predicted_winners(df, score)
    by_state = picks.groupby("state")["win"].sum() / df.groupby("state")["race_id"].nunique()
    seats = pd.DataFrame({
        "predicted": picks.groupby(["election_id", "party_key"]).size(),
        "actual": df[df["win"] == 1].groupby(["election_id", "party_key"]).size(),
    }).fillna(0).astype(int)
    return {
        "accuracy": picks["win"].sum() / n_races,
        "log_loss": race_log_loss(df, score) if probabilities else np.nan,
        "races_with_pick": len(picks) / n_races,
        "accuracy_when_pick": picks["win"].mean(),
        "by_state": by_state,
        "seats": seats,
    }

# ---------------------------------------------------------------- baselines
def baseline_scores(df):
    """Simple rules, each as a score per candidate (highest wins; missing = the rule cannot pick this candidate)."""
    share = df["party_prev_share"]
    tiebreak = (df["own_prev_share"] + share) / 100     # only matters if a rule fits several candidates
    return {
        # Last time's winning party has the highest previous share; if it is not running, the next-best party is picked
        "Previous party wins": share.where(share > 0),
        "Incumbent wins": (1 + tiebreak).where(df["incumbent"] == 1),
        "State's largest party wins": (1 + tiebreak).where(df["party_prev_state_largest"] == 1),
        "Anti-incumbency (best other party)": share.where((df["party_prev_won"] == 0) & (share > 0)),
    }
