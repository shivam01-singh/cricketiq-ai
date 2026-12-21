"""Build data/raw/*.csv from a public Cricsheet-derived IPL export:  python -m src.prepare_data
Source data: https://cricsheet.org (ODC Attribution License)."""
import pandas as pd

from .config import RAW

BASE = "https://raw.githubusercontent.com/AryanRanebit/ipl-data-analysis/HEAD/data/processed/"

# one name per ground (renamed stadiums and spelling variants)
VENUE_ALIASES = {
    "Feroz Shah Kotla": "Arun Jaitley Stadium", "Sardar Patel Stadium": "Narendra Modi Stadium",
    "Subrata Roy Sahara Stadium": "Maharashtra Cricket Association Stadium",
    "Punjab Cricket Association IS Bindra Stadium": "Punjab Cricket Association Stadium",
    "M.Chinnaswamy Stadium": "M Chinnaswamy Stadium", "Zayed Cricket Stadium": "Sheikh Zayed Stadium",
    "MA Chidambaram Stadium, Chepauk": "MA Chidambaram Stadium",
}


def clean_venue(name: str) -> str:
    base = str(name).split(",")[0].strip()          # drop ", City" suffixes
    return VENUE_ALIASES.get(base, base)


def main():
    m = pd.read_csv(BASE + "matches.csv").rename(columns={"match_id": "id"})
    d = pd.read_csv(BASE + "deliveries.csv", low_memory=False).rename(columns={
        "innings": "inning", "runs_batter": "batsman_runs", "extras_runs": "extra_runs",
        "wicket_kind": "dismissal_kind", "player_out": "player_dismissed"})
    m["venue"] = m["venue"].map(clean_venue)
    # tied matches: take the winner of the deciding (last) super over
    so = d[d["inning"] > 2]
    for i in m.index[m["result"] == "tie"]:
        x = so[so["match_id"] == m.at[i, "id"]]
        last = x[x["inning"] > x["inning"].max() - 2]
        score = last.groupby("batting_team")["total_runs"].sum().sort_values(ascending=False)
        if len(score) == 2 and score.iloc[0] > score.iloc[1]:
            m.at[i, "winner"] = score.index[0]
    # 2014 KKR v RR: super over also level, Rajasthan Royals won on boundary count
    m.loc[m["id"] == 729315, "winner"] = "Rajasthan Royals"
    m.to_csv(RAW / "matches.csv", index=False)
    d.to_csv(RAW / "deliveries.csv", index=False)
    print(f"{len(m)} matches, {len(d)} deliveries, {m.venue.nunique()} venues, up to {m.date.max()}")


if __name__ == "__main__":
    main()
