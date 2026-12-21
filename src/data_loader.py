"""Data loading.

REAL mode  : reads  data/raw/matches.csv  and  data/raw/deliveries.csv
             (the public IPL ball-by-ball dataset - Kaggle "IPL Complete Dataset" / Cricsheet export).
DEMO mode  : if those files are absent, a *synthetic* ball-by-ball simulation is generated.
             Demo data uses fictional teams and players and is labelled DEMO everywhere in the UI.
             It exists only so the pipeline and dashboard can run end-to-end; it is NOT real cricket history.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DEMO, RAW, SEED

TEAM_RENAMES = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
}
NON_BOWLER_DISMISSALS = {"run out", "retired hurt", "retired out", "obstructing the field"}


def real_data_available() -> bool:
    return (RAW / "matches.csv").exists() and (RAW / "deliveries.csv").exists()


# --------------------------------------------------------------------------- normalisation
def _normalise(matches: pd.DataFrame, deliveries: pd.DataFrame):
    m = matches.copy()
    d = deliveries.copy()
    d = d.rename(columns={"batsman": "batter"})
    for col in ("team1", "team2", "toss_winner", "winner"):
        if col in m:
            m[col] = m[col].replace(TEAM_RENAMES)
    for col in ("batting_team", "bowling_team"):
        d[col] = d[col].replace(TEAM_RENAMES)

    m["date"] = pd.to_datetime(m["date"], errors="coerce")
    m = m.dropna(subset=["date", "winner", "team1", "team2"])
    m = m[(m["winner"] == m["team1"]) | (m["winner"] == m["team2"])]
    if "venue" not in m:
        m["venue"] = "Unknown"
    m["venue"] = m["venue"].fillna("Unknown")
    m["season"] = m["date"].dt.year
    m = m.sort_values(["date", "id"]).reset_index(drop=True)

    # deliveries
    d = d[d["match_id"].isin(m["id"]) & d["inning"].isin([1, 2])].copy()
    if d["over"].min() == 0:                      # Cricsheet style 0-19 -> 1-20
        d["over"] = d["over"] + 1
    if "extras_type" not in d:
        ex = pd.Series(np.nan, index=d.index, dtype="object")
        if "wide_runs" in d:
            ex[d["wide_runs"] > 0] = "wides"
        if "noball_runs" in d:
            ex[d["noball_runs"] > 0] = "noballs"
        d["extras_type"] = ex
    if "extra_runs" not in d:
        d["extra_runs"] = d["total_runs"] - d["batsman_runs"]
    if "dismissal_kind" not in d:
        d["dismissal_kind"] = np.nan
    if "player_dismissed" not in d:
        d["player_dismissed"] = np.nan
    if "is_wicket" not in d:
        d["is_wicket"] = d["player_dismissed"].notna().astype(int)
    keep = ["match_id", "inning", "batting_team", "bowling_team", "over", "ball", "batter", "bowler",
            "batsman_runs", "extra_runs", "total_runs", "extras_type", "is_wicket",
            "player_dismissed", "dismissal_kind"]
    d = d[keep].reset_index(drop=True)
    mcols = ["id", "season", "date", "team1", "team2", "venue", "toss_winner", "toss_decision", "winner"]
    return m[mcols], d


# --------------------------------------------------------------------------- demo generator
DEMO_TEAMS = ["Alpha Strikers", "Beta Blazers", "Gamma Giants", "Delta Dynamos",
              "Epsilon Eagles", "Zeta Zephyrs", "Theta Thunder", "Omega Orbit"]
DEMO_VENUES = {"Demo Oval": 1.00, "Synthetic Park": 1.12, "Mock Stadium": 0.90,
               "Sample Ground": 1.05, "Test Arena": 0.96, "Placeholder Field": 1.02}


def _make_squads(rng):
    squads = {}
    for t in DEMO_TEAMS:
        ab = t[:3].upper()
        players = []
        for i in range(11):
            players.append({
                "name": f"{ab} Player {i + 1:02d}",
                "skill": float(np.clip(0.85 - 0.045 * i + rng.normal(0, 0.12), 0.2, 0.98)),
                "aggr": float(rng.uniform(0.1, 0.95)),
                "wick": float(rng.uniform(0.2, 0.9)) if i >= 4 else float(rng.uniform(0.0, 0.3)),
                "ctrl": float(rng.uniform(0.2, 0.9)) if i >= 4 else float(rng.uniform(0.0, 0.3)),
            })
        squads[t] = players
    return squads


def _drift(squads, rng):
    for pl in squads.values():
        for p in pl:
            for k in ("skill", "wick", "ctrl"):
                p[k] = float(np.clip(p[k] + rng.normal(0, 0.04), 0.0, 1.0))


def _ball(rng, b, w, vf):
    p_w = float(np.clip(0.035 + 0.05 * (w["wick"] - b["skill"]) + 0.02 * (b["aggr"] - 0.5), 0.01, 0.12))
    if rng.random() < p_w:
        return 0, True
    edge = (b["skill"] - 0.5) - 0.8 * (w["ctrl"] - 0.5)
    bm = float(np.clip(1 + 0.9 * (b["aggr"] - 0.5) + 0.5 * edge, 0.3, 2.2)) * vf
    dm = float(np.clip(1 + 0.4 * (w["ctrl"] - 0.5) - 0.3 * edge, 0.5, 1.5)) * (1 + 0.3 * (b["aggr"] - 0.5))
    sm = float(np.clip(1 + 0.5 * (b["skill"] - 0.5) - 0.6 * (b["aggr"] - 0.5), 0.5, 1.5))
    wts = np.array([0.41 * dm, 0.34 * sm, 0.07, 0.01, 0.095 * bm, 0.06 * bm])
    cum = np.cumsum(wts / wts.sum())
    return int((0, 1, 2, 3, 4, 6)[int(np.searchsorted(cum, rng.random()))]), False


def _innings(rng, mid, inning, bat_team, bowl_team, bat, bowl, vf, target=None):
    rows, striker, non, nxt, wk, total = [], 0, 1, 2, 0, 0
    bowlers = bowl[5:10]
    done = False
    for over in range(1, 21):
        bw = bowlers[(over - 1) % 5]
        for ball in range(1, 7):
            b = bat[striker]
            runs, wicket = _ball(rng, b, bw, vf)
            total += runs
            rows.append((mid, inning, bat_team, bowl_team, over, ball, b["name"], bw["name"], runs, 0, runs,
                         None, int(wicket), b["name"] if wicket else None, "caught" if wicket else None))
            if wicket:
                wk += 1
                if wk >= 10:
                    done = True
                else:
                    striker = nxt
                    nxt += 1
            elif runs % 2 == 1:
                striker, non = non, striker
            if target is not None and total >= target:
                done = True
            if done:
                break
        if done:
            break
        striker, non = non, striker
    return rows, total


def generate_demo_data(seed: int = SEED):
    rng = np.random.default_rng(seed)
    squads = _make_squads(rng)
    venues = list(DEMO_VENUES)
    m_rows, d_rows, mid = [], [], 1
    for season in range(2018, 2024):
        _drift(squads, rng)
        fixtures = [(a, b) for a in DEMO_TEAMS for b in DEMO_TEAMS if a != b]
        rng.shuffle(fixtures)
        for k, (t1, t2) in enumerate(fixtures):
            venue = venues[int(rng.integers(len(venues)))]
            vf = DEMO_VENUES[venue]
            toss_w = t1 if rng.random() < 0.5 else t2
            decision = "field" if rng.random() < 0.6 else "bat"
            first = toss_w if decision == "bat" else (t2 if toss_w == t1 else t1)
            second = t2 if first == t1 else t1
            r1, s1 = _innings(rng, mid, 1, first, second, squads[first], squads[second], vf)
            r2, s2 = _innings(rng, mid, 2, second, first, squads[second], squads[first], vf, target=s1 + 1)
            winner = second if s2 > s1 else first
            d_rows += r1 + r2
            m_rows.append((mid, season, pd.Timestamp(f"{season}-04-01") + pd.Timedelta(days=k),
                           t1, t2, venue, toss_w, decision, winner))
            mid += 1
    matches = pd.DataFrame(m_rows, columns=["id", "season", "date", "team1", "team2", "venue",
                                            "toss_winner", "toss_decision", "winner"])
    deliveries = pd.DataFrame(d_rows, columns=[
        "match_id", "inning", "batting_team", "bowling_team", "over", "ball", "batter", "bowler",
        "batsman_runs", "extra_runs", "total_runs", "extras_type", "is_wicket", "player_dismissed",
        "dismissal_kind"])
    return matches, deliveries


# --------------------------------------------------------------------------- public API
def load_data(force_demo: bool = False):
    """Return (matches, deliveries, source_info)."""
    if real_data_available() and not force_demo:
        m = pd.read_csv(RAW / "matches.csv")
        d = pd.read_csv(RAW / "deliveries.csv", low_memory=False)
        m, d = _normalise(m, d)
        mode, label = "REAL", "Real historical IPL data (data/raw/)"
    else:
        mp, dp = DEMO / "matches.csv", DEMO / "deliveries.csv"
        if mp.exists() and dp.exists():
            m = pd.read_csv(mp, parse_dates=["date"])
            d = pd.read_csv(dp, low_memory=False)
        else:
            m, d = generate_demo_data()
            m.to_csv(mp, index=False)
            d.to_csv(dp, index=False)
        mode = "DEMO"
        label = "DEMO MODE - synthetic simulated data with fictional teams/players (not real cricket history)"
    m = m.sort_values(["date", "id"]).reset_index(drop=True)
    info = {"mode": mode, "label": label, "n_matches": int(len(m)), "n_deliveries": int(len(d)),
            "seasons": [int(m["season"].min()), int(m["season"].max())],
            "n_teams": int(pd.concat([m["team1"], m["team2"]]).nunique())}
    return m, d, info
