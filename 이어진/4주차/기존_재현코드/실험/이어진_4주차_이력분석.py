"""저장된 사용자별 적중 수로 이력 유무·평가지표 차이를 분석합니다. 재학습은 하지 않습니다."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from common.baseline import popular_items
from common.interfaces import history_for, truth


def main():
    directory = C.ART_DIR / "week4_이어진"
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    gt = truth("val")
    users = sorted(gt)
    seen = set(history_for("val").user_id)
    warm = np.array([u in seen for u in users])
    top = set(popular_items(history_for("val"), n=C.K))
    pop = np.array([len(gt[u] & top) / len(gt[u]) for u in users])
    rates, totals, hits = {}, None, {}
    for v in "AB":
        for k, mode in (("일반", "normal"), ("실사용", "live")):
            arrays = [np.load(directory / f"{v}_seed{s}" / f"{mode}_counts.npz")
                      for s in summary["settings"]["seeds"]]
            totals = arrays[0]["totals"]
            h = np.mean([a["hits"] for a in arrays], axis=0)
            hits[(v, k)] = h
            rates[(v, k)] = h.sum(1) / totals.sum(1)
    lines = ["# 구매 이력 유무에 따른 평가", "",
             "모든 값은 세 학습 시드의 평균입니다. 이력이 없다는 것은 이 표본의 학습 기간에 구매가 없다는 뜻입니다.", "",
             "| 대상 | 사용자 수 | 인기순 Recall@12 | A 일반 | B 일반 | A 실사용 | B 실사용 |", "|---|---|---|---|---|---|---|"]
    masks = [("전체", np.ones(len(users), dtype=bool)), ("학습 이력 있음", warm), ("학습 이력 없음", ~warm)]
    for name, mask in masks:
        vals = [pop[mask].mean()] + [rates[(v, k)][mask].mean() for k in ("일반", "실사용") for v in "AB"]
        lines.append(f"| {name} | {mask.sum():,} | " + " | ".join(f"{x:.6f}" for x in vals) + " |")
    lines += ["", "실사용 평가 함수는 구매 이력이 없으면 추천 생성을 건너뛰며, 채점 시 해당 사용자를 0점으로 포함합니다.",
              "전체 실사용 Recall = 이력 있는 사용자 Recall × (1,524 / 2,656).", "",
              "## 이력이 있는 사용자만 비교한 차이의 95% 구간", "",
              "같은 사용자들을 2,000번 재추출했습니다. 세 학습 시드는 평균으로 고정했습니다.", "",
              "| 조건 | 비교 | 차이 | 95% 구간 |", "|---|---|---|---|"]
    idx = np.random.default_rng(42).integers(0, warm.sum(), size=(2000, warm.sum()))
    for k in ("일반", "실사용"):
        for name, delta in (("B−A", rates[("B", k)] - rates[("A", k)]),
                            ("A−인기순", rates[("A", k)] - pop),
                            ("B−인기순", rates[("B", k)] - pop)):
            d = delta[warm]
            ci = np.percentile(d[idx].mean(1), [2.5, 97.5])
            lines.append(f"| {k} | {name} | {d.mean():+.6f} | [{ci[0]:+.6f}, {ci[1]:+.6f}] |")
    lines += ["", "## 묶음별 기여와 실제 적중 수", "",
              "| 묶음 | 정답 수 | A 실사용 평균 적중 | B 실사용 평균 적중 | 적중 차이 | 전체 정답 기준 비율에 대한 차이 |", "|---|---|---|---|---|---|"]
    for b, name in enumerate(summary["buckets"]):
        ha, hb = hits[("A", "실사용")][:, b].sum(), hits[("B", "실사용")][:, b].sum()
        lines.append(f"| {name} | {totals[:, b].sum():.0f} | {ha:.3f} | {hb:.3f} | {hb - ha:+.3f} | {(hb - ha) / totals.sum():+.6f} |")
    lines += ["", "마지막 열은 전체 정답 5,609건 기준 비율의 분해입니다. 사용자 평균 Recall의 분해와는 다릅니다.",
              "", "이력 유무는 사후 분석입니다. 이번 과제의 val 성적을 보고 모형을 다시 고르거나 test 성적으로 해석하지 않습니다."]
    out = C.ROOT / "실험" / "결과_4주차_이어진_이력분석.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
