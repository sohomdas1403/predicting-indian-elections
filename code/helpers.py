"""Shared file paths, names, feature lists and functions."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ==============================================================================
# Filepaths (used in all files)
# ==============================================================================

ROOT = Path(__file__).resolve().parents[1]   # the repository root
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"


# ==============================================================================
# Names (used in 04_figures)
# ==============================================================================

STATE_NAMES = {
    "AP": "Andhra Pradesh", "AR": "Arunachal Pradesh", "AS": "Assam", "BR": "Bihar", "CG": "Chhattisgarh", "DL": "Delhi",
    "GA": "Goa", "GJ": "Gujarat", "HP": "Himachal Pradesh", "HR": "Haryana", "JH": "Jharkhand", "JK": "Jammu & Kashmir",
    "KA": "Karnataka", "KL": "Kerala", "MH": "Maharashtra", "ML": "Meghalaya", "MN": "Manipur", "MP": "Madhya Pradesh",
    "MZ": "Mizoram", "NL": "Nagaland", "OD": "Odisha", "PB": "Punjab", "PY": "Puducherry", "RJ": "Rajasthan",
    "SK": "Sikkim", "TG": "Telangana", "TN": "Tamil Nadu", "TR": "Tripura", "UK": "Uttarakhand", "UP": "Uttar Pradesh",
    "WB": "West Bengal",
}

# Lok Dhaba's party abbreviation changed to vernacular one for convenience (esp. for the maps)
PARTY_NAMES = {
    "AAAP": "AAP", "JKPDP": "PDP", "JKN": "NC", "United Democratic Party": "UDP", "Tipra Motha Party": "TMP", "AITC": "TMC", "CPM": "CPI(M)",
    "ADMK": "AIADMK", "SHS": "Shiv Sena",
}


# ==============================================================================
# Features (used in 03_model)
# ==============================================================================

# "independent" column is left out as it is identical to "Independents"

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
    "B": HISTORY + CANDIDATE + RACE + list(CATEGORICAL) + SHRUG,    # A + SHRUG constituency data
}


# ==============================================================================
# 1. Preprocessing and model pipeline (used in 03_model)
# ==============================================================================

# Creates the 56 interaction terms for logistic regression B, activated with interactions=True in `tune` and `train_final`
class AddInteractions(BaseEstimator, TransformerMixin):
    """Append constituency x candidate interaction columns to a DataFrame.

    Every column in `constituency` is multiplied by every column in `candidate`, and by every
    column whose name starts with `prefix` (the party-type dummies).
    """
    def __init__(self, constituency, candidate, prefix=None):
        self.constituency = constituency
        self.candidate = candidate
        self.prefix = prefix

    # Nothing to learn, but the pipeline needs a fit method
    def fit(self, X, y=None):
        return self

    # Multiplies the columns and adds the results to the table
    def transform(self, X):
        dummies = [c for c in X.columns if self.prefix and c.startswith(self.prefix)]
        new = {f"{c} x {k}": X[c] * X[k] for c in self.constituency for k in list(self.candidate) + dummies}
        return pd.concat([X, pd.DataFrame(new, index=X.index)], axis=1)


def preprocessing(features):
    """Ready raw features for the models.

    1. Numeric features: gaps filled with the median, missing marker added, standardised
    2. Binary features: passed through unchanged
    3. Categorical features: one-hot encoded
    """
    numeric = [c for c in features if c not in BINARY and c not in CATEGORICAL]
    return ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                              ("scale", StandardScaler())]), numeric),
        ("binary", "passthrough", BINARY),
        ("categorical", OneHotEncoder(drop=list(CATEGORICAL.values()), handle_unknown="ignore", sparse_output=False),
         list(CATEGORICAL)),
    ], verbose_feature_names_out=False).set_output(transform="pandas")


def make_pipeline(model, feature_set, interactions=False):
    """
    Combine all steps from raw data to model predictions into one reusable object.
    Steps: preprocessing, interactions (only for logistic regression B), then the model.
    """
    steps = [("prep", preprocessing(FEATURE_SETS[feature_set]))]
    if interactions:
        steps.append(("interact", AddInteractions(SHRUG, ["incumbent", "party_prev_state_largest"], prefix="party_type_")))
    return Pipeline(steps + [("model", clone(model))])      # a fresh copy, so fitting B cannot overwrite A


# ==============================================================================
# 2. Probabilities and scores (used in 03_model)
# ==============================================================================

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
        "by_state": by_state,
        "seats": seats,
    }


def predict_races(pipeline, X):
    """Win probabilities that sum to 1 within each race."""
    return normalize_within_race(pipeline.predict_proba(X)[:, 1], X["race_id"])


# ==============================================================================
# 3. Simple rules (used in 03_model)
# ==============================================================================

def baseline_scores(df):
    """
    Give every candidate a score under each simple rule. The highest score in a race is the predicted winner.
    A missing score (NaN) means the rule cannot pick that candidate.
    """
    share = df["party_prev_share"]
    tiebreak = (df["own_prev_share"] + share) / 100     # only matters if a rule fits several candidates
    return {
        # Last time's winning party has the highest previous share; if it is not running, the next-best party is picked
        "Previous party wins": share.where(share > 0),
        "Incumbent wins": (1 + tiebreak).where(df["incumbent"] == 1),
        "State's largest party wins": (1 + tiebreak).where(df["party_prev_state_largest"] == 1),
        "Anti-incumbency (best other party)": share.where((df["party_prev_won"] == 0) & (share > 0)),
    }


# ==============================================================================
# 4. Tuning and training (used in 03_model)
# ==============================================================================

# Scorers for the cross-validation. race_id travels with X but is not used as a feature.
def cv_log_loss(pipeline, X, y):
    return -race_log_loss(X.assign(win=np.asarray(y)), predict_races(pipeline, X))      # negative: higher is better

def cv_accuracy(pipeline, X, y):
    picks = predicted_winners(X.assign(win=np.asarray(y)), predict_races(pipeline, X))
    return picks["win"].mean()


def tune(name, model, grid, feature_set, train, interactions=False):
    """
    1. Try every setting in the grid with 5-fold CV, keeping each election whole within a fold.
    2. Each time, the model trains on 4 folds and is validated on the 5th.
    3. Returns the table of average scores and the settings with the lowest log loss.
    """
    start = time.time()
    search = GridSearchCV(make_pipeline(model, feature_set, interactions), {f"model__{k}": v for k, v in grid.items()},
                          cv=GroupKFold(n_splits=5), scoring={"log_loss": cv_log_loss, "accuracy": cv_accuracy},
                          refit=False, n_jobs=-1)
    search.fit(train, train["win"], groups=train["election_id"])
    cv = pd.DataFrame({"model": name, "settings": [{k.removeprefix("model__"): v for k, v in p.items()}
                                                   for p in search.cv_results_["params"]],
                       "cv_log_loss": -search.cv_results_["mean_test_log_loss"],
                       "cv_log_loss_sd": search.cv_results_["std_test_log_loss"],
                       "cv_accuracy": search.cv_results_["mean_test_accuracy"]})
    cv["chosen"] = cv["cv_log_loss"] == cv["cv_log_loss"].min()
    best = cv.loc[cv["cv_log_loss"].idxmin(), "settings"]
    print(f"{name}: chose {best} in {time.time() - start:.0f}s")
    return cv, best


def train_final(model, settings, feature_set, train, interactions=False):
    """Fit the model with the given settings on all training elections."""
    pipeline = make_pipeline(model, feature_set, interactions)
    pipeline.set_params(**{f"model__{k}": v for k, v in settings.items()})
    return pipeline.fit(train, train["win"])
