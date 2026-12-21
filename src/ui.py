"""Shared Streamlit helpers: theme/CSS, cached artefact loading, small HTML components, history log."""
from __future__ import annotations

import html
from datetime import datetime

import pandas as pd
import streamlit as st

from .config import HISTORY_CSV
from .pipeline import load_artifacts

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: radial-gradient(1200px 600px at 8% -10%, rgba(57,255,136,.10), transparent 60%),
                     radial-gradient(900px 500px at 100% 0%, rgba(0,180,255,.12), transparent 55%), #07090D; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; max-width: 1280px; }
h1,h2,h3 { font-family: 'Space Grotesk', sans-serif !important; letter-spacing: -.01em; }
section[data-testid="stSidebar"] { background: #0A0D13; border-right: 1px solid rgba(255,255,255,.06); }
@keyframes rise { from {opacity:0; transform: translateY(8px);} to {opacity:1; transform:none;} }
.glass { background: linear-gradient(145deg, rgba(255,255,255,.065), rgba(255,255,255,.02));
         border: 1px solid rgba(255,255,255,.09); border-radius: 16px; padding: 16px 20px;
         backdrop-filter: blur(10px); animation: rise .4s ease both; transition: border-color .2s, transform .2s; }
.glass:hover { border-color: rgba(57,255,136,.45); transform: translateY(-2px); }
.hero { padding: 28px 32px; border-radius: 20px; border: 1px solid rgba(57,255,136,.25);
        background: linear-gradient(120deg, rgba(57,255,136,.10), rgba(0,180,255,.10) 60%, rgba(255,255,255,.02)); }
.hero h1 { font-size: 2.6rem; margin: 0; background: linear-gradient(90deg,#39FF88,#00B4FF);
           -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.hero p { color: #9FB3C8; margin: 6px 0 0; font-size: 1.02rem; }
.kpi .l { color: #8CA0B5; font-size: .74rem; text-transform: uppercase; letter-spacing: .09em; }
.kpi .v { font-family: 'Space Grotesk'; font-size: 1.9rem; font-weight: 700; line-height: 1.15; }
.kpi .s { color: #6B7A8C; font-size: .76rem; }
.g { color: #39FF88; } .b { color: #00B4FF; } .a { color: #FFB020; } .r { color: #FF4D6D; }
.badge { display:inline-block; padding: 3px 10px; border-radius: 999px; font-size: .72rem; font-weight: 600; }
.badge.demo { background: rgba(255,176,32,.14); color: #FFB020; border: 1px solid rgba(255,176,32,.45); }
.badge.real { background: rgba(57,255,136,.12); color: #39FF88; border: 1px solid rgba(57,255,136,.45); }
.insight { border-left: 3px solid #39FF88; padding: 8px 14px; margin: 8px 0; background: rgba(255,255,255,.035);
           border-radius: 0 10px 10px 0; color: #DCE7F3; font-size: .93rem; }
.insight.b { border-left-color: #00B4FF; }
.chip { display:inline-block; padding: 4px 14px; border-radius: 999px; font-weight: 600; font-size: .85rem;
        border: 1px solid currentColor; }
.stButton > button { border-radius: 12px; border: 1px solid rgba(57,255,136,.55); font-weight: 600; transition: all .2s; }
.stButton > button:hover { box-shadow: 0 0 18px rgba(57,255,136,.35); border-color: #39FF88; color: #39FF88; }
button[data-baseweb="tab"] { font-weight: 600; }
div[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }
</style>
"""


def setup(title: str, icon: str = "🏏"):
    st.set_page_config(page_title=f"{title} · CricketIQ AI", page_icon=icon, layout="wide",
                       initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown("<div style='font-family:Space Grotesk;font-size:1.35rem;font-weight:700'>"
                    "CRICKET<span class='g'>IQ</span> AI</div>"
                    "<div style='color:#6B7A8C;font-size:.78rem;margin-bottom:10px'>"
                    "The Intelligence Behind Cricket</div>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading CricketIQ models (first run trains them - about 15 s)...")
def get_artifacts() -> dict:
    return load_artifacts(auto_train=True)


def sidebar_status(art: dict):
    src = art["tables"]["source"]
    cls = "real" if src["mode"] == "REAL" else "demo"
    with st.sidebar:
        st.markdown(f"<span class='badge {cls}'>{src['mode']} DATA</span>", unsafe_allow_html=True)
        st.caption(src["label"])


def kpi(label: str, value: str, sub: str = "", color: str = "g") -> str:
    return (f"<div class='glass kpi'><div class='l'>{html.escape(label)}</div>"
            f"<div class='v {color}'>{html.escape(str(value))}</div><div class='s'>{html.escape(sub)}</div></div>")


def insights_html(items: list, alt: bool = False) -> str:
    cls = "insight b" if alt else "insight"
    return "".join(f"<div class='{cls}'>{html.escape(t)}</div>" for t in items)


def demo_banner(art: dict):
    if art["tables"]["source"]["mode"] == "DEMO":
        st.warning("DEMO MODE: all numbers come from a synthetic simulation with fictional teams and players. "
                   "To use real IPL history, place matches.csv and deliveries.csv in data/raw/ and run "
                   "`python train.py` (see README).", icon="⚠️")


# --------------------------------------------------------------------------- analysis history
def add_history(kind: str, title: str, detail: str):
    row = pd.DataFrame([{"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "type": kind,
                         "analysis": title, "result": detail}])
    try:
        row.to_csv(HISTORY_CSV, mode="a", header=not HISTORY_CSV.exists(), index=False)
    except OSError:
        pass                                    # read-only hosting: history is best-effort


def read_history(n: int = 8) -> pd.DataFrame:
    try:
        return pd.read_csv(HISTORY_CSV).tail(n).iloc[::-1].reset_index(drop=True)
    except Exception:
        return pd.DataFrame(columns=["time", "type", "analysis", "result"])
