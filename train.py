"""Train every model and save artefacts:   python train.py   [--demo]"""
import argparse

from src.pipeline import train_all

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train CricketIQ AI models")
    ap.add_argument("--demo", action="store_true", help="force synthetic demo data even if data/raw exists")
    args = ap.parse_args()
    train_all(force_demo=args.demo)
