"""Feature engineering - every feature uses ONLY information available before the match/innings.

Match features come from a running ``MatchState`` that is updated *after* each match is featurised,
so leakage is impossible by construction.  The same state object is used at prediction time.

Player features are leakage-free "history" statistics (expanding means shifted by one innings,
rolling last-5 form, mean vs this opposition, mean at this venue).  High-cardinality categoricals
(opposition, venue, player) are therefore encoded as *historical target means* instead of one-hot columns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MATCH_FEATURES = ["elo_diff", "form_diff", "h2h_rate", "venue_diff", "toss_team1", "toss_bat"]
FEATURE_LABELS = {
    "elo_diff": "Team strength (Elo) difference",
    "form_diff": "Recent form (last 5 matches) difference",
    "h2h_rate": "Head-to-head record",
    "venue_diff": "Venue record difference",
    "toss_team1": "Toss won by Team 1",
    "toss_bat": "Toss decision = bat first",
}


class MatchState:
    """Running team knowledge: Elo, last-5 form, head-to-head and venue records."""

    def __init__(self, k: float = 24.0):
        self.k = k
        self.elo, self.form, self.h2h, self.venue = {}, {}, {}, {}

    # ---- helpers (smoothed so tiny samples do not produce extreme values)
    def _elo(self, t):
        return self.elo.get(t, 1500.0)

    def _form(self, t):
        f = self.form.get(t, [])
        return (sum(f) + 1.0) / (len(f) + 2.0)

    def h2h_record(self, a, b):
        return self.h2h.get((a, b), (0, 0))

    def venue_record(self, t, v):
        return self.venue.get((t, v), (0, 0))

    def _h2h(self, a, b):
        w, g = self.h2h_record(a, b)
        return (w + 1.0) / (g + 2.0)

    def _venue(self, t, v):
        w, g = self.venue_record(t, v)
        return (w + 1.0) / (g + 2.0)

    def features(self, t1, t2, venue, toss_winner, toss_decision) -> dict:
        return {
            "elo_diff": self._elo(t1) - self._elo(t2),
            "form_diff": self._form(t1) - self._form(t2),
            "h2h_rate": self._h2h(t1, t2) - 0.5,
            "venue_diff": self._venue(t1, venue) - self._venue(t2, venue),
            "toss_team1": float(toss_winner == t1),
            "toss_bat": float(str(toss_decision).lower() == "bat"),
        }

    def update(self, t1, t2, venue, winner):
        w1 = 1.0 if winner == t1 else 0.0
        exp1 = 1.0 / (1.0 + 10 ** ((self._elo(t2) - self._elo(t1)) / 400.0))
        self.elo[t1] = self._elo(t1) + self.k * (w1 - exp1)
        self.elo[t2] = self._elo(t2) + self.k * ((1 - w1) - (1 - exp1))
        for t, won in ((t1, w1), (t2, 1 - w1)):
            self.form[t] = (self.form.get(t, []) + [won])[-5:]
            w, g = self.venue.get((t, venue), (0, 0))
            self.venue[(t, venue)] = (w + won, g + 1)
        for a, b, won in ((t1, t2, w1), (t2, t1, 1 - w1)):
            w, g = self.h2h.get((a, b), (0, 0))
            self.h2h[(a, b)] = (w + won, g + 1)


def build_match_dataset(matches: pd.DataFrame):
    """Walk matches chronologically; features are computed BEFORE the state sees the result."""
    m = matches.sort_values(["date", "id"]).reset_index(drop=True)
    state, rows = MatchState(), []
    for r in m.itertuples(index=False):
        f = state.features(r.team1, r.team2, r.venue, r.toss_winner, r.toss_decision)
        f["y"] = int(r.winner == r.team1)
        rows.append(f)
        state.update(r.team1, r.team2, r.venue, r.winner)
    X = pd.DataFrame(rows)
    y = X.pop("y")
    return X[MATCH_FEATURES], y, m, state


# --------------------------------------------------------------------------- player tables
def batting_innings(deliv: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    d = deliv[deliv["extras_type"] != "wides"].copy()
    d["four"] = (d["batsman_runs"] == 4).astype(int)
    d["six"] = (d["batsman_runs"] == 6).astype(int)
    d["dot"] = (d["batsman_runs"] == 0).astype(int)
    keys = ["match_id", "inning", "batter", "batting_team", "bowling_team"]
    out = (d.groupby(keys, sort=False)
             .agg(runs=("batsman_runs", "sum"), balls=("batsman_runs", "size"),
                  fours=("four", "sum"), sixes=("six", "sum"), dots=("dot", "sum"))
             .reset_index())
    out["pos"] = out.groupby(["match_id", "inning"]).cumcount() + 1
    wk = (deliv[deliv["is_wicket"] == 1][["match_id", "inning", "player_dismissed"]]
          .rename(columns={"player_dismissed": "batter"}).drop_duplicates().assign(dismissed=1))
    out = out.merge(wk, how="left", on=["match_id", "inning", "batter"])
    out["dismissed"] = out["dismissed"].fillna(0).astype(int)
    out["sr"] = out["runs"] / out["balls"] * 100.0
    mm = matches[["id", "date", "venue", "season"]].rename(columns={"id": "match_id"})
    out = out.merge(mm, on="match_id", how="left")
    return out.sort_values(["date", "match_id", "inning"], kind="mergesort").reset_index(drop=True)


def bowling_innings(deliv: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    d = deliv.copy()
    leg = ~d["extras_type"].isin(["wides", "noballs"])
    d["legal"] = leg.astype(int)
    non_bowler_extras = d["extras_type"].isin(["byes", "legbyes"])
    d["conceded"] = d["total_runs"] - np.where(non_bowler_extras, d["extra_runs"], 0)
    d["wkt"] = ((d["is_wicket"] == 1) & ~d["dismissal_kind"].isin(
        ["run out", "retired hurt", "retired out", "obstructing the field"])).astype(int)
    d["dot_legal"] = (leg & (d["conceded"] == 0)).astype(int)
    keys = ["match_id", "inning", "bowler", "bowling_team", "batting_team"]
    out = (d.groupby(keys, sort=False)
             .agg(balls=("legal", "sum"), runs=("conceded", "sum"), wkts=("wkt", "sum"),
                  dots=("dot_legal", "sum")).reset_index())
    out = out[out["balls"] > 0].copy()
    out["econ"] = out["runs"] * 6.0 / out["balls"]
    mm = matches[["id", "date", "venue", "season"]].rename(columns={"id": "match_id"})
    out = out.merge(mm, on="match_id", how="left")
    return out.sort_values(["date", "match_id", "inning"], kind="mergesort").reset_index(drop=True)


def phase_stats(deliv: pd.DataFrame) -> pd.DataFrame:
    """Team batting / bowling numbers by phase (Powerplay 1-6, Middle 7-15, Death 16-20)."""
    d = deliv.copy()
    d["phase"] = pd.cut(d["over"], [0, 6, 15, 20], labels=["Powerplay", "Middle", "Death"])
    leg = ~d["extras_type"].isin(["wides", "noballs"])
    d["legal"] = leg.astype(int)
    d["wkt"] = ((d["is_wicket"] == 1) & ~d["dismissal_kind"].isin(
        ["run out", "retired hurt", "retired out", "obstructing the field"])).astype(int)
    bat = (d.groupby(["batting_team", "phase"], observed=True)
             .agg(runs=("total_runs", "sum"), balls=("legal", "sum"), wkts_lost=("is_wicket", "sum"))
             .reset_index().rename(columns={"batting_team": "team"}))
    bat["bat_rr"] = bat["runs"] / bat["balls"].replace(0, np.nan) * 6
    bowl = (d.groupby(["bowling_team", "phase"], observed=True)
              .agg(runs_c=("total_runs", "sum"), balls_b=("legal", "sum"), wkts_taken=("wkt", "sum"))
              .reset_index().rename(columns={"bowling_team": "team"}))
    bowl["bowl_econ"] = bowl["runs_c"] / bowl["balls_b"].replace(0, np.nan) * 6
    bowl["bowl_sr"] = bowl["balls_b"] / bowl["wkts_taken"].replace(0, np.nan)
    out = bat.merge(bowl, on=["team", "phase"])
    out["phase"] = out["phase"].astype(str)
    return out[["team", "phase", "bat_rr", "wkts_lost", "bowl_econ", "bowl_sr", "wkts_taken"]]


# --------------------------------------------------------------------------- history features
SUFFIXES = ("avg", "last5", "opp", "venue", "std")


def feature_columns(targets):
    return ["n_prior", "inning"] + [f"{t}_{s}" for t in targets for s in SUFFIXES]


def add_history_features(df: pd.DataFrame, id_col: str, opp_col: str, venue_col: str,
                         targets, glob: dict | None = None) -> pd.DataFrame:
    """Leakage-free history features. For each target t and row i, only rows BEFORE i are used.

    glob : {t: (mean, std)} fixed priors for inference; None -> expanding global prior (training).
    """
    df = df.sort_values(["date", "match_id", "inning"], kind="mergesort").reset_index(drop=True)
    gid = df.groupby(id_col)
    df["n_prior"] = gid.cumcount()
    n = df["n_prior"].replace(0, np.nan)
    new = {}
    for t in targets:
        v = df[t].astype(float).fillna(0.0)
        s1 = v.groupby(df[id_col]).cumsum() - v
        s2 = (v ** 2).groupby(df[id_col]).cumsum() - v ** 2
        avg = s1 / n
        std = np.sqrt((s2 / n - avg ** 2).clip(lower=0))
        # opposition-specific and venue-specific prior means
        out = {}
        for name, keys in (("opp", [id_col, opp_col]), ("venue", [id_col, venue_col])):
            g = df.groupby(keys)
            c = g.cumcount().replace(0, np.nan)
            out[name] = (v.groupby([df[k] for k in keys]).cumsum() - v) / c
        last5 = v.groupby(df[id_col]).transform(lambda s: s.shift().rolling(5, min_periods=1).mean())
        if glob is None:
            gm = df[t].astype(float).expanding().mean().shift().fillna(0.0)
            gs = df[t].astype(float).expanding().std().shift().fillna(0.0)
        else:
            gm = pd.Series(glob[t][0], index=df.index)
            gs = pd.Series(glob[t][1], index=df.index)
        avg_f = avg.fillna(gm)
        new[f"{t}_avg"] = avg_f
        new[f"{t}_last5"] = last5.fillna(avg_f)
        new[f"{t}_opp"] = out["opp"].fillna(avg_f)
        new[f"{t}_venue"] = out["venue"].fillna(avg_f)
        new[f"{t}_std"] = std.fillna(gs)
    return pd.concat([df, pd.DataFrame(new)], axis=1)
