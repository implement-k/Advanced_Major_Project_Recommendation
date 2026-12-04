"""[3주차 · 멘토 제공] 설정값 하나를 시드 3개로 비교합니다. 일반 평가와 실사용 조건 평가를 함께 냅니다.

    python 실험/3주차_설정비교.py --param temp --values 0.05 0.1 0.2       # 오영민
    python 실험/3주차_설정비교.py --param epochs --values 3 5 10           # 이어진
    python 실험/3주차_설정비교.py --param id_drop --values 0 0.5 --variant A   # 권구현
    python 실험/3주차_설정비교.py --param id_drop --values 0 0.5 --variant B   # 권구현

결과: 화면 + 실험/결과_3주차_<param>_<variant>.md (두 줄의 범위가 겹치면 '차이 없음'으로 봅니다)
"""
import argparse

import pandas as pd

from w3 import C, LiveRecommender, SEEDS, evaluate, fmt, history_for, save, train, variety


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--param", required=True, choices=["temp", "epochs", "id_drop"])
    ap.add_argument("--values", nargs="+", required=True)
    ap.add_argument("--variant", default="B", choices=["A", "B"])
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--id-drop", type=float, default=0.5)
    a = ap.parse_args()
    sales = history_for("val")["item_id"].value_counts()
    lines = [f"| {a.param} | recall@12 | ndcg@12 | coverage | 평균 판매 수 | 실사용 recall@12 | 서로 다른 상품 | 상위 10개 비율 |", "|---|---|---|---|---|---|---|---|"]
    from w3 import live_recall
    for v in a.values:
        rows = []
        for s in SEEDS:
            print(f"  {a.param}={v} seed={s} 학습 중...", flush=True)
            kw = dict(temp=a.temp, epochs=a.epochs, id_drop=a.id_drop)
            kw[a.param] = float(v) if a.param != "epochs" else int(v)
            train(a.variant, "val", s, **kw)
            recs = pd.read_parquet(C.ART_DIR / f"recs_tt{a.variant}_val.parquet")
            m = evaluate(recs, split="val", k=C.K)
            rec = LiveRecommender(a.variant, "val")
            d, top = variety(rec)
            rows.append((m["recall@12"], m["ndcg@12"], m["coverage"], recs["item_id"].map(sales).fillna(0).mean(), live_recall(rec), d, top))
        c = list(zip(*rows))
        lines.append(f"| {v} | {fmt(c[0])} | {fmt(c[1])} | {fmt(c[2], 3)} | {fmt(c[3], 1)} | {fmt(c[4])} | {fmt(c[5], 0)} | {fmt(c[6], 2)} |")
    note = f"시드 {SEEDS} 평균 (괄호 = 최소~최대). variant {a.variant}, val. 고정: temp {a.temp}, epochs {a.epochs}, id_drop {a.id_drop} (비교하는 값 제외)"
    save(f"결과_3주차_{a.param}_{a.variant}.md", "\n".join(lines) + "\n\n" + note)


if __name__ == "__main__":
    main()
