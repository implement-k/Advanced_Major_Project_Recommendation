"""공통 평가 — 어느 팀이든 자기 결과를 직접 채점합니다.

    python -m common.evaluate artifacts/recs_pop.parquet --split val
    python -m common.evaluate artifacts/recs_*.parquet --split test --k 12

지표
  recall@K   : 실제로 산 상품 중 추천 K개 안에 든 비율 (사용자 평균)
  ndcg@K     : 맞힌 상품이 위에 있을수록 높음
  hit@K      : 하나라도 맞힌 사용자 비율
  coverage   : 전체 상품 중 한 번이라도 추천된 비율
  cold_recall: 평가 직전까지 판매 기록이 없던 상품에 대한 recall (CLIP 효과가 드러나는 곳)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from common.interfaces import check_recs, history_for, load_items, truth  # noqa: E402


def per_user_scores(recs: pd.DataFrame, gt: dict, k: int) -> pd.DataFrame:
    """사용자별 recall/ndcg — A/B 테스트에서도 재사용."""
    top = recs[recs["rank"] <= k].sort_values(["user_id", "rank"])
    rec_lists = top.groupby("user_id")["item_id"].agg(list).to_dict()
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    rows = []
    for u, items in gt.items():
        pred = rec_lists.get(u, [])
        hits = np.array([p in items for p in pred], dtype=float)
        dcg = float((hits * disc[: len(hits)]).sum())
        idcg = float(disc[: min(len(items), k)].sum())
        rows.append((u, hits.sum() / len(items), dcg / idcg, float(hits.sum() > 0)))
    return pd.DataFrame(rows, columns=["user_id", "recall", "ndcg", "hit"])


def evaluate(recs: pd.DataFrame, split: str = "test", k: int = C.K) -> dict:
    check_recs(recs)
    gt = truth(split)
    s = per_user_scores(recs, gt, k)

    seen = set(history_for(split)["item_id"])
    gt_cold = {u: {i for i in its if i not in seen} for u, its in gt.items()}
    gt_cold = {u: its for u, its in gt_cold.items() if its}
    cold = per_user_scores(recs, gt_cold, k) if gt_cold else None

    n_items = len(load_items())
    rec_items = recs.loc[recs["rank"] <= k, "item_id"].nunique()
    missing = len(set(gt) - set(recs["user_id"]))
    return {
        "users": len(gt),
        "users_missing": missing,
        f"recall@{k}": round(s.recall.mean(), 4),
        f"ndcg@{k}": round(s.ndcg.mean(), 4),
        f"hit@{k}": round(s.hit.mean(), 4),
        "coverage": round(rec_items / n_items, 4),
        "cold_users": len(gt_cold),
        f"cold_recall@{k}": round(cold.recall.mean(), 4) if cold is not None else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--k", type=int, default=C.K)
    a = ap.parse_args()
    rows = []
    for f in a.files:
        r = evaluate(pd.read_parquet(f), a.split, a.k)
        rows.append({"model": Path(f).stem.replace("recs_", ""), **r})
    print(pd.DataFrame(rows).set_index("model").to_string())
    for r in rows:
        if r["users_missing"]:
            print(f"⚠ {r['model']}: 정답이 있는 사용자 {r['users_missing']}명에게 추천이 없음 (0점 처리됨)")


if __name__ == "__main__":
    main()
