"""[3주차 · 멘토 제공 · 나승빈] 리허설 로그에서 공통 상품과 두 점수 규칙을 비교합니다.

    python -m experiment.simulate_live --n 200
    python 실험/3주차_공통상품.py

결과: 실험/결과_3주차_공통상품.md
"""
import argparse

import pandas as pd

from w3 import C, save
from experiment.interleaving import win_rate_ci, winner


def judge(sources):
    res = sources.apply(winner)
    a, b, t = int((res == "A").sum()), int((res == "B").sum()), int((res == "tie").sum())
    r, lo, hi = win_rate_ci(b, a)
    return a, b, t, r, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(C.ART_DIR / "logs" / "sim_events.jsonl"))
    a = ap.parse_args()
    log = pd.read_json(a.log, lines=True)
    imp = log[log["event"] == "impression"]
    cv = log[log["event"].isin(["click", "like"])].drop_duplicates(["anon_id", "item_id"])
    users = imp["anon_id"].unique()
    ex = cv.groupby("anon_id")["source"].agg(list).reindex(users).apply(lambda s: s if isinstance(s, list) else [])
    tm = cv.groupby("anon_id")["team"].agg(list).reindex(users).apply(lambda s: s if isinstance(s, list) else [])
    lines = ["| 칸 | 공통 상품 비율 | 클릭 |", "|---|---|---|"]
    ck = cv.groupby("position").size()
    for p, g in imp.groupby("position"):
        lines.append(f"| {int(p)} | {(g['source'] == 'both').mean():.1%} | {int(ck.get(p, 0))} |")
    lines += ["", f"화면 전체의 공통 상품 비율: {(imp['source'] == 'both').mean():.1%} · 참여 {len(users)}명 · 1개 이상 누른 사람 {cv['anon_id'].nunique()}명", "",
              "| 점수 규칙 | A 승 | B 승 | 무승부 | B 승률 | 95% 구간 |", "|---|---|---|---|---|---|"]
    for n, s in (("공통 상품 제외", ex), ("넣은 쪽 점수", tm)):
        x, y, t, r, lo, hi = judge(s)
        lines.append(f"| {n} | {x} | {y} | {t} | {r:.3f} | {lo:.3f} ~ {hi:.3f} |")
    save("결과_3주차_공통상품.md", "\n".join(lines))


if __name__ == "__main__":
    main()
