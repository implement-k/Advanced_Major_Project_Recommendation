"""[4주차 · 멘토 제공 · 권구현·오영민·홍연일] 번호 없는 추천에 인기 점수를 섞으면 인기순을 넘을까?

    python 실험/4주차_인기섞기.py --variant B --alphas 0 0.5 1 2
    python 실험/4주차_인기섞기.py --variant B --alphas 0 1 --grid      # 사진 격자도 저장

3주차에 번호 없이 추천한 실사용 recall@12(약 0.015)가 인기순(0.0338)보다 낮았습니다.
모델 점수와 인기 점수를 섞어 봅니다.

    섞은 점수 = 모델 점수(사용자마다 표준화) + alpha × 인기 점수(log(1+판매 수)를 표준화)

판매 수는 기본으로 인기순 기준선(common/baseline.py)과 같은 '마지막 7일'입니다.
--pop-days 0 이면 학습 기간 전체(약 12주) 판매 수를 씁니다. 둘을 비교해 보세요.

alpha=0은 3주차와 같은 모델 그대로, alpha가 클수록 인기순에 가까워집니다.
팀 최종 조합(학습 10회, 온도 0.10, 번호 가림 0.5)으로 시드 42·43·44를 학습해 val에서 잽니다.

표의 칸
  실사용 recall@12 : 번호 없이 최근 구매 5개만 주고 맞힌 비율 (3주차와 같은 정의)
  서로 다른 상품   : 대표 60개 중 5개를 300번 골랐을 때 추천에 나온 상품 종류 수
  검정·흰색 일치   : 대표 상품 중 검정(흰색) 5개를 골랐을 때 추천 12개 중 같은 색 개수 (시드 평균)
결과: 실험/결과_4주차_인기섞기_<variant>.md, (--grid) 실험/결과_4주차_인기섞기_<alpha>.png
"""
import argparse
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image

from w3 import C, LiveRecommender, SEEDS, evaluate, fmt, history_for, labels, onboarding, save, train, truth
from ranking.live import apply_rules


def pop_score(rec, split="val", days=7):
    h = history_for(split)
    if days:
        h = h[h["ts"] > h["ts"].max() - pd.Timedelta(days=days)]
    sales = h["item_id"].value_counts()
    p = np.log1p(np.array([sales.get(i, 0) for i in rec.item_ids], float))
    return ((p - p.mean()) / (p.std() + 1e-9)).astype("float32")


def blended(rec, picks, pop, alpha):
    s = rec.IV @ rec.user_vector(picks)
    s = (s - s.mean()) / (s.std() + 1e-9)
    return s + alpha * pop


def live_recall(rec, pop, alpha, split="val"):
    gt = truth(split)
    h = history_for(split).sort_values("ts")
    last = h.groupby("user_id")["item_id"].agg(lambda s: list(s)[-5:]).to_dict()
    rows = []
    for u in gt:
        p = last.get(u)
        if not p:
            continue
        s = blended(rec, p, pop, alpha)
        for i in p:
            if i in rec.pos:
                s[rec.pos[i]] = -1e9
        for r, j in enumerate(np.argsort(-s)[: C.K], 1):
            rows.append((u, rec.item_ids[j], r, float(s[j])))
    d = pd.DataFrame(rows, columns=["user_id", "item_id", "rank", "score"])
    return float(evaluate(d, split=split, k=C.K)["recall@12"])


def recommend(rec, picks, pop, alpha):
    return apply_rules(blended(rec, picks, pop, alpha), rec.item_ids, rec.cats, exclude=picks)


def variety(rec, pop, alpha, n=300, seed=7):
    ob, rng, c = onboarding(), np.random.default_rng(seed), Counter()
    for _ in range(n):
        c.update(recommend(rec, [str(i) for i in rng.choice(ob, 5, replace=False)], pop, alpha))
    return len(c), sum(v for _, v in c.most_common(10)) / (n * C.K)


def grid(rows, items, path, cell=110):
    W = max(len(r) for r in rows)
    im = Image.new("RGB", (W * cell, len(rows) * cell), "white")
    for y, r in enumerate(rows):
        for x, i in enumerate(r):
            try:
                im.paste(Image.open(C.ROOT / items.loc[i, "image_path"]).convert("RGB").resize((cell - 6, cell - 6)), (x * cell + 3, y * cell + 3))
            except OSError:
                pass
    im.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="B", choices=["A", "B"])
    ap.add_argument("--alphas", nargs="+", type=float, default=[0, 0.5, 1, 2])
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--id-drop", type=float, default=0.5)
    ap.add_argument("--pop-days", type=int, default=7, help="인기 점수에 쓸 최근 일수 (0 = 전체 기간)")
    ap.add_argument("--grid", action="store_true", help="마지막 시드 모델로 검정·흰색·섞어서 격자 저장")
    a = ap.parse_args()

    items, col = labels()
    ob = onboarding()
    picks = {c: [i for i in ob if col[i] == c][:5] for c in ("black", "white")}
    picks = {c: p for c, p in picks.items() if len(p) == 5}
    mixed = [str(i) for i in np.random.default_rng(42).choice(ob, 5, replace=False)]

    res = {al: [] for al in a.alphas}
    shared = {al: [] for al in a.alphas}
    for s in SEEDS:
        print(f"  seed={s} 학습 중...", flush=True)
        train(a.variant, "val", s, temp=a.temp, epochs=a.epochs, id_drop=a.id_drop)
        rec = LiveRecommender(a.variant, "val")
        pop = pop_score(rec, days=a.pop_days)
        for al in a.alphas:
            d, top = variety(rec, pop, al)
            by_colour = {c: recommend(rec, p, pop, al) for c, p in picks.items()}
            match = [sum(col[i] == c for i in row) for c, row in by_colour.items()]
            lists = [set(row) for row in by_colour.values()] + [set(recommend(rec, mixed, pop, al))]
            shared[al].append(len(set.intersection(*lists)))
            res[al].append((live_recall(rec, pop, al), d, top, *match))
            print(f"    alpha={al}: 실사용 recall {res[al][-1][0]:.4f}", flush=True)
    pop_recall = evaluate(pd.read_parquet(C.ART_DIR / "recs_pop_val.parquet"), split="val", k=C.K)["recall@12"]

    head = "| alpha | 실사용 recall@12 | 서로 다른 상품 | 상위 10개 비율 | " + " | ".join(f"{c} 일치(12칸)" for c in picks) + " |"
    lines = [head, "|" + "---|" * (4 + len(picks))]
    for al in a.alphas:
        c = list(zip(*res[al]))
        lines.append(f"| {al:g} | {fmt(c[0])} | {fmt(c[1], 0)} | {fmt(c[2], 2)} | " + " | ".join(f"{np.mean(c[3 + k]):.1f}" for k in range(len(picks))) + " |")
    lines.append(f"| 인기순 (모두 같은 12개) | {pop_recall:.4f} | 12 | 1.00 | " + " | ".join("—" for _ in picks) + " |")
    note = (f"시드 {SEEDS} 평균 (괄호 = 최소~최대). variant {a.variant}, val. 학습 {a.epochs}회, 온도 {a.temp}, 번호 가림 {a.id_drop}.\n"
            f"인기 점수의 판매 수: {'마지막 ' + str(a.pop_days) + '일' if a.pop_days else '학습 기간 전체'} (val 직전까지). 색 일치는 정렬 규칙(같은 카테고리 4개까지)을 적용한 추천 12개 기준입니다.")
    detail = [
        "### 시드별 결과",
        "| 학습 시드 | alpha | 실사용 recall@12 | 서로 다른 상품 | 상위 10개 비율 | "
        + "".join(f"{c} 일치(12칸) | " for c in picks)
        + "모든 격자 줄 공통 상품 |",
        "|" + "---|" * (6 + len(picks)),
    ]
    for j, seed in enumerate(SEEDS):
        for al in a.alphas:
            recall, distinct, top, *match = res[al][j]
            detail.append(f"| {seed} | {al:g} | {recall:.6f} | {distinct} | {top:.4f} | "
                          + "".join(f"{n} | " for n in match) + f"{shared[al][j]} |")
    save(f"결과_4주차_인기섞기_{a.variant}{'' if a.pop_days == 7 else f'_전체기간' if a.pop_days == 0 else f'_{a.pop_days}일'}.md",
         "\n".join(lines) + "\n\n" + note + "\n\n" + "\n".join(detail))

    if a.grid:
        for al in a.alphas:
            rows = [p + recommend(rec, p, pop, al) for p in list(picks.values()) + [mixed]]
            path = C.ROOT / "실험" / f"결과_4주차_인기섞기_{al:g}.png"
            grid(rows, items, path)
            print("격자:", path, "(줄마다 앞 5칸 = 고른 상품, 뒤 12칸 = 추천. 줄 순서:", ", ".join(list(picks) + ["섞어서"]) + ")")


if __name__ == "__main__":
    main()
