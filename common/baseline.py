"""인기순 추천 — 모든 모델이 넘어야 하는 기준선이자, 다른 팀 결과가 오기 전 쓰는 가짜 모델.

    python -m common.baseline --split val
    python -m common.baseline --split test
결과: artifacts/recs_pop_{split}.parquet
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
import pandas as pd  # noqa: E402
from common.interfaces import history_for, save_recs, to_recs, truth  # noqa: E402


def popular_items(history: pd.DataFrame, days: int = 7, n: int = C.CANDIDATES) -> list:
    """히스토리 마지막 `days`일 동안 많이 팔린 순."""
    recent = history[history["ts"] > history["ts"].max() - pd.Timedelta(days=days)]
    return recent["item_id"].value_counts().index[:n].tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--k", type=int, default=C.K)
    a = ap.parse_args()
    top = popular_items(history_for(a.split), n=a.k)
    users = sorted(truth(a.split))
    recs = to_recs(users, [top] * len(users), [[float(a.k - r) for r in range(a.k)]] * len(users))
    save_recs(recs, f"pop_{a.split}")


if __name__ == "__main__":
    main()
