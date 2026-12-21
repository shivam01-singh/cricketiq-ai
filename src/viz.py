"""Plotly figure builders (dark futuristic theme). Pure functions: data in -> figure out."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

GREEN, BLUE, AMBER, PURPLE, RED, CYAN = "#39FF88", "#00B4FF", "#FFB020", "#9B6BFF", "#FF4D6D", "#22D3EE"
PALETTE = [GREEN, BLUE, AMBER, PURPLE, RED, CYAN]
GRID = "rgba(255,255,255,0.07)"


def style(fig: go.Figure, h: int = 380, title: str | None = None) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=h, colorway=PALETTE,
        font=dict(family="Inter, Segoe UI, sans-serif", color="#CFE0F0", size=12),
        margin=dict(l=10, r=10, t=48 if title else 16, b=10),
        title=dict(text=title, font=dict(size=15, color="#FFFFFF"), x=0.01) if title else None,
        legend=dict(bgcolor="rgba(0,0,0,0)"), hoverlabel=dict(bgcolor="#10141B"))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID)
    return fig


def gauge(p: float, label: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p * 100, number=dict(suffix="%", font=dict(size=46, color=GREEN)),
        title=dict(text=label, font=dict(size=14)),
        gauge=dict(axis=dict(range=[0, 100], tickcolor="#6B7A8C"), bar=dict(color=GREEN, thickness=0.28),
                   bgcolor="rgba(255,255,255,0.04)", borderwidth=0,
                   steps=[dict(range=[0, 50], color="rgba(0,180,255,0.10)"),
                          dict(range=[50, 100], color="rgba(57,255,136,0.10)")],
                   threshold=dict(line=dict(color="#FFFFFF", width=2), value=50))))
    return style(fig, 260)


def prob_bar(t1: str, p1: float, t2: str, p2: float) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(x=[p1 * 100], y=[""], orientation="h", name=t1, marker_color=GREEN,
                text=[f"{t1}  {p1 * 100:.1f}%"], textposition="inside", insidetextanchor="start")
    fig.add_bar(x=[p2 * 100], y=[""], orientation="h", name=t2, marker_color=BLUE,
                text=[f"{p2 * 100:.1f}%  {t2}"], textposition="inside", insidetextanchor="end")
    fig.update_layout(barmode="stack", showlegend=False, xaxis=dict(range=[0, 100], visible=False),
                      yaxis=dict(visible=False))
    return style(fig, 90)


def contribution_chart(contribs: list, t1: str, t2: str) -> go.Figure:
    d = sorted(contribs, key=lambda r: r["effect_on_team1"])
    x = [r["effect_on_team1"] * 100 for r in d]
    fig = go.Figure(go.Bar(x=x, y=[r["label"] for r in d], orientation="h",
                           marker_color=[GREEN if v >= 0 else BLUE for v in x],
                           text=[f"{v:+.1f}" for v in x], textposition="outside"))
    fig.update_layout(xaxis_title=f"favours {t2}   <-   shift in win probability (pts)   ->   favours {t1}")
    return style(fig, 330, "Why this prediction? (factor-by-factor effect)")


def confusion_fig(cm, labels, title="Confusion matrix") -> go.Figure:
    cm = np.array(cm)
    fig = go.Figure(go.Heatmap(z=cm, x=[f"Pred {l}" for l in labels], y=[f"Actual {l}" for l in labels],
                               colorscale=[[0, "#10141B"], [1, GREEN]], showscale=False,
                               text=cm, texttemplate="%{text}", textfont=dict(size=18)))
    fig.update_yaxes(autorange="reversed")
    return style(fig, 320, title)


def roc_fig(metrics_by_model: dict) -> go.Figure:
    fig = go.Figure()
    for i, (name, m) in enumerate(metrics_by_model.items()):
        fig.add_scatter(x=m["fpr"], y=m["tpr"], mode="lines", name=f"{name} (AUC {m['roc_auc']:.3f})",
                        line=dict(color=PALETTE[i % len(PALETTE)], width=2.5))
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess",
                    line=dict(color="#6B7A8C", dash="dash"))
    fig.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate")
    return style(fig, 340, "ROC curves (unseen test matches)")


def comparison_bar(df: pd.DataFrame, cols: list, title: str) -> go.Figure:
    fig = go.Figure()
    for i, c in enumerate(cols):
        fig.add_bar(x=df["model"], y=df[c], name=c.replace("test_", "").replace("_", " "),
                    marker_color=PALETTE[i % len(PALETTE)])
    fig.update_layout(barmode="group")
    return style(fig, 330, title)


def importance_fig(df: pd.DataFrame) -> go.Figure:
    d = df.sort_values("importance")
    fig = go.Figure(go.Bar(x=d["importance"], y=d["feature"], orientation="h", marker_color=BLUE,
                           error_x=dict(type="data", array=d["std"], color="#6B7A8C")))
    fig.update_layout(xaxis_title="Drop in ROC-AUC when feature is shuffled")
    return style(fig, 320, "Permutation importance (validation set)")


def elbow_fig(diag: pd.DataFrame, best_k: int, title: str) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_scatter(x=diag["k"], y=diag["inertia"], name="Inertia (elbow)", mode="lines+markers",
                    line=dict(color=BLUE, width=3), secondary_y=False)
    fig.add_scatter(x=diag["k"], y=diag["silhouette"], name="Silhouette", mode="lines+markers",
                    line=dict(color=GREEN, width=3), secondary_y=True)
    fig.add_vline(x=best_k, line_dash="dash", line_color=AMBER, annotation_text=f"chosen k={best_k}")
    fig.update_xaxes(title="Number of clusters k", dtick=1)
    fig.update_yaxes(title="Inertia", secondary_y=False)
    fig.update_yaxes(title="Silhouette score", secondary_y=True, showgrid=False)
    return style(fig, 340, title)


def cluster_scatter(players: pd.DataFrame, id_col: str, hover: list, title: str) -> go.Figure:
    fig = go.Figure()
    for i, (g, d) in enumerate(players.groupby("group")):
        fig.add_scatter(x=d["pc1"], y=d["pc2"], mode="markers", name=g,
                        marker=dict(size=11, color=PALETTE[i % len(PALETTE)], opacity=0.85,
                                    line=dict(width=1, color="#07090D")),
                        customdata=d[[id_col] + hover].values,
                        hovertemplate="<b>%{customdata[0]}</b><br>" + "<br>".join(
                            f"{h}: %{{customdata[{j + 1}]:.1f}}" for j, h in enumerate(hover)) + "<extra>" + g + "</extra>")
    fig.update_layout(xaxis_title="Principal component 1", yaxis_title="Principal component 2")
    return style(fig, 460, title)


def radar(series: dict, title: str) -> go.Figure:
    fig = go.Figure()
    for i, (name, vals) in enumerate(series.items()):
        labels = list(vals.keys())
        v = list(vals.values())
        fig.add_scatterpolar(r=v + v[:1], theta=labels + labels[:1], name=name, fill="toself", opacity=0.55,
                             line=dict(color=PALETTE[i % len(PALETTE)], width=2.5))
    fig.update_layout(polar=dict(bgcolor="rgba(255,255,255,0.03)",
                                 radialaxis=dict(range=[0, 100], gridcolor=GRID, tickfont=dict(size=9)),
                                 angularaxis=dict(gridcolor=GRID)))
    return style(fig, 430, title)


def timeline_fig(tl: pd.DataFrame, player: str) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=tl["innings_no"], y=tl["runs"], name="Runs in innings", marker_color="rgba(0,180,255,0.45)",
                secondary_y=False)
    fig.add_scatter(x=tl["innings_no"], y=tl["rolling_runs"], name="Rolling avg runs (8)", mode="lines",
                    line=dict(color=GREEN, width=3), secondary_y=False)
    fig.add_scatter(x=tl["innings_no"], y=tl["rolling_sr"], name="Rolling strike rate", mode="lines",
                    line=dict(color=AMBER, width=2, dash="dot"), secondary_y=True)
    fig.update_xaxes(title="Innings number (chronological)")
    fig.update_yaxes(title="Runs", secondary_y=False)
    fig.update_yaxes(title="Strike rate", secondary_y=True, showgrid=False)
    return style(fig, 380, f"{player} - performance over time")


def phase_fig(phase: pd.DataFrame, t1: str, t2: str) -> go.Figure:
    order = ["Powerplay", "Middle", "Death"]
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Batting run rate (runs/over)",
                                                       "Bowling economy (lower is better)"))
    for i, (t, col) in enumerate(((t1, GREEN), (t2, BLUE))):
        d = phase[phase["team"] == t].set_index("phase").reindex(order)
        fig.add_bar(x=order, y=d["bat_rr"], name=t, marker_color=col, legendgroup=t, row=1, col=1)
        fig.add_bar(x=order, y=d["bowl_econ"], name=t, marker_color=col, legendgroup=t, showlegend=False,
                    row=1, col=2)
    fig.update_layout(barmode="group")
    return style(fig, 330)


def pred_vs_actual(actual, pred, title: str) -> go.Figure:
    lim = [0, max(max(actual), max(pred)) * 1.05]
    fig = go.Figure()
    fig.add_scatter(x=actual, y=pred, mode="markers", marker=dict(color=BLUE, size=6, opacity=0.6),
                    name="Test innings")
    fig.add_scatter(x=lim, y=lim, mode="lines", line=dict(color=GREEN, dash="dash"), name="Perfect")
    fig.update_layout(xaxis_title="Actual", yaxis_title="Predicted")
    return style(fig, 320, title)


def category_bars(probs: dict) -> go.Figure:
    fig = go.Figure(go.Bar(x=list(probs.keys()), y=[v * 100 for v in probs.values()],
                           marker_color=[BLUE, AMBER, GREEN], text=[f"{v * 100:.0f}%" for v in probs.values()],
                           textposition="outside"))
    fig.update_yaxes(range=[0, 100], title="Probability (%)")
    return style(fig, 280, "Performance band probabilities")


def matches_per_season(m: pd.DataFrame) -> go.Figure:
    d = m.groupby("season").size().reset_index(name="matches")
    fig = go.Figure(go.Bar(x=d["season"], y=d["matches"], marker_color=GREEN))
    fig.update_xaxes(type="category")
    return style(fig, 260, "Matches per season")


def league_phase_fig(phase: pd.DataFrame) -> go.Figure:
    order = ["Powerplay", "Middle", "Death"]
    rr = phase.groupby("phase")["bat_rr"].mean().reindex(order)
    fig = go.Figure(go.Bar(x=order, y=rr.values, marker_color=[BLUE, GREEN, AMBER],
                           text=[f"{v:.2f}" for v in rr.values], textposition="outside"))
    return style(fig, 260, "League run rate by phase (runs/over)")
