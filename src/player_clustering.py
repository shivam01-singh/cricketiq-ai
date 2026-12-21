"""Player intelligence: career tables, impact ranking, consistency, and K-Means role clustering."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .config import MIN_BAT_BALLS, MIN_BOWL_BALLS, MIN_INNINGS_CONSISTENCY, SEED

BAT_FEATS = ["avg", "sr", "boundary_pct", "dot_pct", "runs_per_inn"]
BOWL_FEATS = ["econ", "bowl_sr", "wkts_per_inn", "dot_pct"]

GROUP_DESCRIPTIONS = {
    "Elite Batters": "High average AND high strike rate - the match-winners; score big, score fast.",
    "Aggressive Batters": "Highest strike rate and boundary share; high-risk, high-tempo hitters.",
    "Consistent Batters": "Solid averages with lower risk; anchor the innings and rarely fail.",
    "Developing Batters": "Below-league averages/strike rates; lower-order or fringe batters.",
    "Developing Batters II": "A second lower-impact batting group found by the algorithm.",
    "Strike Bowlers": "Take wickets at the fastest rate (lowest balls per wicket).",
    "Economical Bowlers": "Concede the fewest runs per over and bowl many dot balls.",
    "Support Bowlers": "Average wicket-taking and economy; fill overs for the team.",
    "Support Bowlers II": "A second support-bowler group found by the algorithm.",
    "All-Rounder": "Qualifies as both a batter and a bowler (rule-based overlay, see docs).",
}


# --------------------------------------------------------------------------- career tables
def career_batting(bat: pd.DataFrame, min_balls: int = MIN_BAT_BALLS) -> pd.DataFrame:
    g = bat.groupby("batter").agg(innings=("runs", "size"), runs=("runs", "sum"), balls=("balls", "sum"),
                                  dismissals=("dismissed", "sum"), fours=("fours", "sum"),
                                  sixes=("sixes", "sum"), dots=("dots", "sum"),
                                  run_mean=("runs", "mean"), run_std=("runs", "std"),
                                  last_season=("season", "max")).reset_index()
    g = g[g["balls"] >= min_balls].copy()
    g["avg"] = (g["runs"] / g["dismissals"].clip(lower=1)).clip(upper=60)   # cap: limits not-out inflation
    g["sr"] = g["runs"] / g["balls"] * 100
    g["boundary_pct"] = (g["fours"] + g["sixes"]) / g["balls"] * 100
    g["dot_pct"] = g["dots"] / g["balls"] * 100
    g["runs_per_inn"] = g["runs"] / g["innings"]
    g["cv"] = (g["run_std"].fillna(0) / g["run_mean"].replace(0, np.nan)).fillna(5.0)
    g["consistency"] = 1.0 / (1.0 + g["cv"])                    # 1 = very steady, ->0 = erratic
    return g.reset_index(drop=True)


def career_bowling(bowl: pd.DataFrame, min_balls: int = MIN_BOWL_BALLS) -> pd.DataFrame:
    g = bowl.groupby("bowler").agg(innings=("wkts", "size"), balls=("balls", "sum"), runs=("runs", "sum"),
                                   wkts=("wkts", "sum"), dots=("dots", "sum"),
                                   last_season=("season", "max")).reset_index()
    g = g[g["balls"] >= min_balls].copy()
    g["econ"] = g["runs"] * 6 / g["balls"]
    g["bowl_sr"] = g["balls"] / g["wkts"].clip(lower=1)
    g["wkts_per_inn"] = g["wkts"] / g["innings"]
    g["dot_pct"] = g["dots"] / g["balls"] * 100
    return g.reset_index(drop=True)


# --------------------------------------------------------------------------- ranking
def _z(s: pd.Series) -> pd.Series:
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd > 0 else s * 0


def _scale100(s: pd.Series) -> pd.Series:
    rng = s.max() - s.min()
    return (s - s.min()) / rng * 100 if rng > 0 else s * 0 + 50


def rank_batters(cb: pd.DataFrame) -> pd.DataFrame:
    """Impact = 0.30 z(avg) + 0.25 z(SR) + 0.25 z(runs/inn) + 0.20 z(consistency); scaled to 0-100."""
    d = cb.copy()
    raw = 0.30 * _z(d["avg"]) + 0.25 * _z(d["sr"]) + 0.25 * _z(d["runs_per_inn"]) + 0.20 * _z(d["consistency"])
    d["impact_score"] = _scale100(raw)
    d["high_impact"] = d["impact_score"] >= d["impact_score"].quantile(0.90)
    elig = d["innings"] >= MIN_INNINGS_CONSISTENCY
    thr = d.loc[elig, "consistency"].quantile(2 / 3) if elig.any() else np.inf
    d["consistent"] = elig & (d["consistency"] >= thr)
    d["rank"] = d["impact_score"].rank(ascending=False, method="min").astype(int)
    return d.sort_values("rank").reset_index(drop=True)


def rank_bowlers(cw: pd.DataFrame) -> pd.DataFrame:
    """Impact = 0.35 z(wkts/inn) - 0.30 z(economy) - 0.20 z(balls/wkt) + 0.15 z(dot %)."""
    d = cw.copy()
    raw = (0.35 * _z(d["wkts_per_inn"]) - 0.30 * _z(d["econ"]) - 0.20 * _z(d["bowl_sr"])
           + 0.15 * _z(d["dot_pct"]))
    d["impact_score"] = _scale100(raw)
    d["high_impact"] = d["impact_score"] >= d["impact_score"].quantile(0.90)
    d["rank"] = d["impact_score"].rank(ascending=False, method="min").astype(int)
    return d.sort_values("rank").reset_index(drop=True)


# --------------------------------------------------------------------------- clustering
def _name_clusters(cz: pd.DataFrame, rules: list, fallback: str) -> dict:
    names, remaining = {}, set(cz.index)
    for label, score in rules:
        if not remaining:
            break
        c = max(remaining, key=lambda i: score(cz.loc[i]))
        remaining.remove(c)
        names[c] = label
    for j, c in enumerate(sorted(remaining)):
        names[c] = fallback if j == 0 else f"{fallback} {'I' * (j + 1)}"
    return names


BAT_RULES = [("Elite Batters", lambda r: r["avg"] + r["sr"] + r["runs_per_inn"]),
             ("Aggressive Batters", lambda r: r["sr"] + r["boundary_pct"]),
             ("Consistent Batters", lambda r: r["avg"] + r["runs_per_inn"] - r["sr"])]
BOWL_RULES = [("Strike Bowlers", lambda r: -r["bowl_sr"] + r["wkts_per_inn"]),
              ("Economical Bowlers", lambda r: -r["econ"] + r["dot_pct"])]


def cluster_players(df: pd.DataFrame, feats: list, rules: list, fallback: str, id_col: str) -> dict:
    if len(df) < 12:
        raise ValueError("Not enough qualifying players to cluster (need >= 12).")
    X = StandardScaler().fit_transform(df[feats])
    ks = list(range(2, min(8, len(df) - 1) + 1))
    diag = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
        diag.append({"k": k, "inertia": float(km.inertia_),
                     "silhouette": float(silhouette_score(X, km.labels_))})
    diag = pd.DataFrame(diag)
    cand = diag[(diag["k"] >= 3) & (diag["k"] <= 6)]
    best_k = int((cand if len(cand) else diag).sort_values("silhouette", ascending=False).iloc[0]["k"])
    km = KMeans(n_clusters=best_k, n_init=10, random_state=SEED).fit(X)
    cz = pd.DataFrame(km.cluster_centers_, columns=feats)
    names = _name_clusters(cz, rules, fallback)
    out = df.copy()
    out["cluster_id"] = km.labels_
    out["group"] = out["cluster_id"].map(names)
    pca = PCA(n_components=2, random_state=SEED).fit(X)
    xy = pca.transform(X)
    out["pc1"], out["pc2"] = xy[:, 0], xy[:, 1]
    summary = out.groupby("group")[feats].mean().round(2)
    summary.insert(0, "players", out.groupby("group").size())
    summary["meaning"] = [GROUP_DESCRIPTIONS.get(g, "") for g in summary.index]
    return {"players": out, "diagnostics": diag, "best_k": best_k, "summary": summary.reset_index(),
            "silhouette": float(diag.loc[diag["k"] == best_k, "silhouette"].iloc[0]),
            "explained_variance": [float(v) for v in pca.explained_variance_ratio_], "features": feats,
            "id_col": id_col}


def build_player_intelligence(bat: pd.DataFrame, bowl: pd.DataFrame) -> dict:
    cb, cw = career_batting(bat), career_bowling(bowl)
    rb, rw = rank_batters(cb), rank_bowlers(cw)
    cl_bat = cluster_players(rb, BAT_FEATS, BAT_RULES, "Developing Batters", "batter")
    cl_bowl = cluster_players(rw, BOWL_FEATS, BOWL_RULES, "Support Bowlers", "bowler")
    # rule-based all-rounder overlay: meaningful batting AND bowling workload
    ar = set(cb.loc[cb["balls"] >= 1.5 * MIN_BAT_BALLS, "batter"]) & \
         set(cw.loc[cw["balls"] >= 1.5 * MIN_BOWL_BALLS, "bowler"])
    return {"career_bat": rb, "career_bowl": rw, "cluster_bat": cl_bat, "cluster_bowl": cl_bowl,
            "all_rounders": sorted(ar)}


def player_role(intel: dict, player: str) -> dict:
    cb = intel["cluster_bat"]["players"]
    cw = intel["cluster_bowl"]["players"]
    b = cb[cb["batter"] == player]
    w = cw[cw["bowler"] == player]
    return {"bat_group": b["group"].iloc[0] if len(b) else None,
            "bowl_group": w["group"].iloc[0] if len(w) else None,
            "all_rounder": player in intel["all_rounders"]}


def player_timeline(bat: pd.DataFrame, player: str, window: int = 8) -> pd.DataFrame:
    d = bat[bat["batter"] == player][["date", "season", "runs", "balls", "sr", "bowling_team"]].copy()
    d = d.reset_index(drop=True)
    d["innings_no"] = np.arange(1, len(d) + 1)
    d["rolling_runs"] = d["runs"].rolling(window, min_periods=1).mean()
    d["rolling_sr"] = (d["runs"].rolling(window, min_periods=1).sum()
                       / d["balls"].rolling(window, min_periods=1).sum() * 100)
    return d
