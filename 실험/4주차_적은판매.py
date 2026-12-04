"""[4주차 · 멘토 제공 · 이어진] 판매 기록이 적은 상품에서는 사진(B안)이 도움이 될까?

    python 실험/4주차_적은판매.py

3주차에는 A안(상품 번호만)과 B안(번호 + CLIP 사진 벡터)의 recall 범위가 겹쳤습니다.
사진 정보는 판매 기록이 적은 상품에서 도움이 될 것이라는 가설을 확인합니다.

정답 상품(val 주간에 실제로 산 상품)을 학습 기간 판매 수로 네 묶음으로 나누고,
묶음마다 '추천 12개 안에 들어간 정답의 비율'(맞힌 정답 수 ÷ 그 묶음의 정답 수)을 잽니다.

  일반   : 사용자 번호를 주고 만든 추천 (recs_tt?_val.parquet)
  실사용 : 번호 없이 최근 구매 5개만 주고 만든 추천 (3주차 실사용 recall과 같은 방식)

팀 최종 조합(학습 10회, 온도 0.10, 번호 가림 0.5)으로 A·B를 시드 42·43·44에서 학습합니다.
결과: 실험/결과_4주차_적은판매.md
"""
import argparse

import numpy as np
import pandas as pd

from w3 import C, LiveRecommender, SEEDS, fmt, history_for, save, train, truth

BUCKETS = [("0건 (처음 팔림)", 0, 0), ("1~9건", 1, 9), ("10~49건", 10, 49), ("50건 이상", 50, 10**9)]


def bucket_of(n):
    for name, lo, hi in BUCKETS:
        if lo <= n <= hi:
            return name


def live_recs(rec, split="val"):
    gt = truth(split)
    h = history_for(split).sort_values("ts")
    last = h.groupby("user_id")["item_id"].agg(lambda s: list(s)[-5:]).to_dict()
    out = {}
    for u in gt:
        p = last.get(u)
        if not p:
            continue
        s = rec.IV @ rec.user_vector(p)
        for i in p:
            if i in rec.pos:
                s[rec.pos[i]] = -1e9
        out[u] = {rec.item_ids[j] for j in np.argsort(-s)[: C.K]}
    return out


def hit_rates(recs: dict, gt: dict, sales):
    hit = {b[0]: 0 for b in BUCKETS}
    tot = {b[0]: 0 for b in BUCKETS}
    for u, items in gt.items():
        r = recs.get(u, set())
        for i in items:
            b = bucket_of(int(sales.get(i, 0)))
            tot[b] += 1
            hit[b] += i in r
    return {b: (hit[b] / tot[b] if tot[b] else float("nan")) for b in hit}, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--id-drop", type=float, default=0.5)
    a = ap.parse_args()
    gt = truth("val")
    sales = history_for("val")["item_id"].value_counts()
    res = {}
    tot = None
    for v in "AB":
        for s in SEEDS:
            print(f"  variant={v} seed={s} 학습 중...", flush=True)
            train(v, "val", s, temp=a.temp, epochs=a.epochs, id_drop=a.id_drop)
            r = pd.read_parquet(C.ART_DIR / f"recs_tt{v}_val.parquet")
            r = r[r["rank"] <= C.K].groupby("user_id")["item_id"].agg(set).to_dict()
            normal, tot = hit_rates(r, gt, sales)
            live, _ = hit_rates(live_recs(LiveRecommender(v, "val")), gt, sales)
            res.setdefault((v, "일반"), []).append(normal)
            res.setdefault((v, "실사용"), []).append(live)
    lines = ["| 정답 상품의 학습 판매 수 | 정답 수 | A 일반 | B 일반 | A 실사용 | B 실사용 |", "|---|---|---|---|---|---|"]
    for name, _, _ in BUCKETS:
        cells = [fmt([d[name] for d in res[(v, k)]]) for k in ("일반", "실사용") for v in "AB"]
        lines.append(f"| {name} | {tot[name]:,} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")
    note = (f"칸 = 추천 12개 안에 들어간 정답의 비율. 시드 {SEEDS} 평균 (괄호 = 최소~최대). val, 학습 {a.epochs}회, 온도 {a.temp}, 번호 가림 {a.id_drop}.\n"
            "정답 수가 적은 묶음은 숫자가 크게 흔들립니다. 부트스트랩으로 사용자 표본의 흔들림도 함께 보세요.")
    save("결과_4주차_적은판매.md", "\n".join(lines) + "\n\n" + note)


if __name__ == "__main__":
    main()
