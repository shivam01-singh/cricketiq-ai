"""Rule-based natural-language insights generated from COMPUTED numbers (model outputs + statistics).

No text here is canned: every sentence is assembled from values calculated for the current selection.
"""
from __future__ import annotations

import pandas as pd


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def _phase_gap(phase: pd.DataFrame, t1: str, t2: str):
    """Return the phase where one team's bowling economy beats the other's by the widest margin."""
    a = phase[phase["team"] == t1].set_index("phase")
    b = phase[phase["team"] == t2].set_index("phase")
    best = None
    for ph in a.index.intersection(b.index):
        gap = b.loc[ph, "bowl_econ"] - a.loc[ph, "bowl_econ"]          # >0 => t1 concedes fewer
        if best is None or abs(gap) > abs(best[1]):
            best = (ph, gap, a.loc[ph, "bowl_econ"], b.loc[ph, "bowl_econ"])
    return best


def match_insights(pred: dict, bundle: dict, phase: pd.DataFrame) -> list[str]:
    t1, t2, fav = pred["team1"], pred["team2"], pred["favourite"]
    pf = max(pred["p_team1"], pred["p_team2"])
    out = [f"{fav} has the higher predicted winning probability ({_pct(pf)}) under the selected "
           f"conditions, with {pred['confidence'].lower()} model confidence."]

    for c in pred["contributions"][:2]:
        f, v, eff = c["feature"], c["value"], c["effect_on_team1"]
        who = t1 if eff > 0 else t2
        if abs(eff) < 0.005:
            continue
        if f == "elo_diff":
            e1, e2 = pred["elo"]
            ew, eo = (e1, e2) if who == t1 else (e2, e1)
            out.append(f"Strength rating: {who} is rated higher (Elo {ew:.0f} vs {eo:.0f}), which moves the "
                       f"forecast by {abs(eff) * 100:.1f} points towards {who}.")
        elif f == "form_diff":
            f1, f2 = pred["form"]
            out.append(f"Recent form favours {who}: {t1} won {sum(f1)} of their last {len(f1)}, "
                       f"{t2} won {sum(f2)} of their last {len(f2)}.")
        elif f == "h2h_rate":
            w, g = pred["h2h"]
            out.append(f"Head-to-head: {t1} have won {int(w)} of {int(g)} previous meetings with {t2} "
                       f"in the dataset, nudging the forecast towards {who}.")
        elif f == "venue_diff":
            (w1, g1), (w2, g2) = pred["venue_rec1"], pred["venue_rec2"]
            out.append(f"Venue record at {pred['venue']}: {t1} {int(w1)}/{int(g1)} wins, "
                       f"{t2} {int(w2)}/{int(g2)} wins - a factor favouring {who}.")
        elif f.startswith("toss"):
            out.append(f"The toss scenario (won by {pred['toss_winner']}, chose to {pred['toss_decision']}) "
                       f"shifts the forecast {abs(eff) * 100:.1f} points towards {who}.")

    gap = _phase_gap(phase, t1, t2) if len(phase) else None
    if gap and abs(gap[1]) >= 0.15:
        ph, g, e1, e2 = gap
        better = t1 if g > 0 else t2
        out.append(f"{better}'s bowling is stronger in the {ph.lower()} overs "
                   f"(economy {min(e1, e2):.2f} vs {max(e1, e2):.2f}).")

    sm = bundle["selected_metrics"]
    out.append(f"Reliability: on {sm['n']} unseen later matches the {bundle['name']} scored "
               f"{_pct(sm['accuracy'])} accuracy (always-pick-majority baseline: "
               f"{_pct(bundle['majority_baseline_acc'])}). Cricket is high-variance - treat close calls cautiously.")
    if pred["margin"] < 0.15:
        out.append("This looks like a near coin-flip: the model finds no decisive edge for either side.")
    return out


def batter_insights(pred: dict, role: dict | None = None, career_row: pd.Series | None = None) -> list[str]:
    s, p = pred["stats"], pred["player"]
    out = [f"Model expects {p} to score about {pred['exp_runs']:.0f} runs at a strike rate near "
           f"{pred['exp_sr']:.0f} vs {pred['opposition']} (typical error on unseen innings: "
           f"±{pred['mae_runs']:.0f} runs)."]
    top = max(pred["category_probs"], key=pred["category_probs"].get)
    out.append(f"Most likely performance band: {top} ({_pct(pred['category_probs'][top])} probability).")
    if s["innings_vs_opp"] >= 3 and s["avg_vs_opp"] is not None:
        diff = s["avg_vs_opp"] - s["career_rpi"]
        word = "better" if diff > 3 else "worse" if diff < -3 else "in line with career form"
        out.append(f"Against {pred['opposition']} {p} averages {s['avg_vs_opp']:.1f} runs per innings over "
                   f"{s['innings_vs_opp']} innings (career: {s['career_rpi']:.1f}) - {word}.")
    elif s["innings_vs_opp"] > 0:
        out.append(f"Only {s['innings_vs_opp']} innings against {pred['opposition']} - too few to call a pattern.")
    if s["innings"] >= 8:
        if s["last5_avg"] > 1.25 * max(s["career_rpi"], 1):
            out.append(f"Form flag: last-5 average {s['last5_avg']:.1f} is well above the career runs-per-innings ({s['career_rpi']:.1f}).")
        elif s["last5_avg"] < 0.7 * max(s["career_rpi"], 1):
            out.append(f"Form flag: last-5 average {s['last5_avg']:.1f} is well below the career runs-per-innings ({s['career_rpi']:.1f}).")
    if career_row is not None:
        tags = []
        if bool(career_row.get("consistent", False)):
            tags.append("a consistent performer")
        if bool(career_row.get("high_impact", False)):
            tags.append("a high-impact player (top 10% impact score)")
        if tags:
            out.append(f"{p} is classified as " + " and ".join(tags) + ".")
    if role and role.get("bat_group"):
        out.append(f"K-Means group: {role['bat_group']}.")
    return out


def bowler_insights(pred: dict, role: dict | None = None, career_row: pd.Series | None = None) -> list[str]:
    s, p = pred["stats"], pred["player"]
    out = [f"Model expects {p} to take about {pred['exp_wkts']:.1f} wickets with an economy near "
           f"{pred['exp_econ']:.1f} vs {pred['opposition']} (typical wicket error ±{pred['mae_wkts']:.1f})."]
    if s["innings_vs_opp"] >= 3 and s["wkts_vs_opp"] is not None:
        d = s["wkts_vs_opp"] - s["career_wkts_per_inn"]
        out.append(f"Against {pred['opposition']}: {s['wkts_vs_opp']:.2f} wickets/innings and economy "
                   f"{s['econ_vs_opp']:.2f} over {s['innings_vs_opp']} innings "
                   f"({'above' if d > 0.15 else 'below' if d < -0.15 else 'near'} career wicket rate).")
    if career_row is not None and bool(career_row.get("high_impact", False)):
        out.append(f"{p} is a high-impact bowler (top 10% impact score).")
    if role and role.get("bowl_group"):
        out.append(f"K-Means group: {role['bowl_group']}.")
    return out


def dataset_insights(art: dict) -> list[str]:
    m, intel, bundle = art["tables"]["matches"], art["intel"], art["match"]
    out = []
    elo = sorted(bundle["state"].elo.items(), key=lambda kv: -kv[1])
    if elo:
        out.append(f"Highest-rated team right now: {elo[0][0]} (Elo {elo[0][1]:.0f}); "
                   f"lowest: {elo[-1][0]} ({elo[-1][1]:.0f}).")
    cb, cw = intel["career_bat"], intel["career_bowl"]
    if len(cb):
        r = cb.iloc[0]
        out.append(f"Top batting impact score: {r['batter']} ({r['impact_score']:.0f}/100, "
                   f"avg {r['avg']:.1f}, SR {r['sr']:.0f}).")
    if len(cw):
        r = cw.iloc[0]
        out.append(f"Top bowling impact score: {r['bowler']} ({r['impact_score']:.0f}/100, "
                   f"econ {r['econ']:.2f}, {r['wkts_per_inn']:.2f} wkts/inn).")
    toss_win = (m["toss_winner"] == m["winner"]).mean()
    out.append(f"Toss winners won {_pct(toss_win)} of {len(m)} matches - "
               f"{'a small edge' if toss_win > 0.52 else 'essentially no edge' if toss_win > 0.48 else 'a slight disadvantage'}.")
    return out
