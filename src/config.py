"""Central paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
DEMO = DATA / "demo"
MODELS = ROOT / "models"
HISTORY_CSV = DATA / "history.csv"
for _p in (RAW, DEMO, MODELS):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15          # remaining 15 % = test (chronological)
MIN_BAT_BALLS = 100                         # career minimum for ranking / clustering
MIN_BOWL_BALLS = 120                        # 20 overs
MIN_INNINGS_CONSISTENCY = 8
