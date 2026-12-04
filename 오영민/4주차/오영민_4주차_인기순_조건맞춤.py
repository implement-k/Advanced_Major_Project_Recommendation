"""4주차 인기순 기준선에 A안과 같은 추천 대상 및 제외 규칙을 적용한다.

저장소 루트에서 검증 데이터 준비 후 실행한다.
    python -m common.baseline --split val
    python 오영민/4주차/오영민_4주차_인기순_조건맞춤.py

검증 사용자 수와 Recall@12 집계만 표준 출력에 남긴다.
"""

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = PROJECT_ROOT / "실험"


def main():
    sys.path[:0] = [str(EXPERIMENT_DIR), str(PROJECT_ROOT)]
    mentor = importlib.import_module("4주차_인기섞기")

    split = "val"
    k = mentor.C.K
    baseline_path = mentor.C.ART_DIR / f"recs_pop_{split}.parquet"
    if not baseline_path.is_file():
        raise SystemExit(f"{baseline_path.name}이 없습니다. python -m common.baseline --split val 을 먼저 실행하세요.")

    truth = mentor.truth(split)
    history = mentor.history_for(split).sort_values("ts")
    recent_picks = history.groupby("user_id")["item_id"].agg(lambda items: list(items)[-5:]).to_dict()
    items, _ = mentor.labels()
    catalog = SimpleNamespace(item_ids=list(items.index))
    positions = {item: index for index, item in enumerate(catalog.item_ids)}
    popularity = mentor.pop_score(catalog, split=split, days=7)

    recommendations = []
    for user_id in truth:
        picks = recent_picks.get(user_id)
        if not picks:
            continue
        scores = popularity.copy()
        for item_id in picks:
            if item_id in positions:
                scores[positions[item_id]] = -1e9
        for rank, index in enumerate(np.argsort(-scores)[:k], start=1):
            recommendations.append((user_id, catalog.item_ids[index], rank, float(scores[index])))

    matched = pd.DataFrame(recommendations, columns=["user_id", "item_id", "rank", "score"])
    official_metrics = mentor.evaluate(pd.read_parquet(baseline_path), split=split, k=k)
    matched_metrics = mentor.evaluate(matched, split=split, k=k)
    expected_missing = len(set(truth) - set(recent_picks))
    if (
        official_metrics["users"] != matched_metrics["users"]
        or official_metrics["users_missing"] != 0
        or matched_metrics["users_missing"] != expected_missing
    ):
        raise RuntimeError("인기순 두 방식의 평가 분모 또는 추천 누락 수가 기대값과 다릅니다.")

    summary = {
        "validation_users": len(truth),
        "validation_users_with_histories": int(matched["user_id"].nunique()),
        "original_popularity_recall_at_12": float(official_metrics["recall@12"]),
        "popularity_with_same_eligibility_and_exclusions_recall_at_12": float(matched_metrics["recall@12"]),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
