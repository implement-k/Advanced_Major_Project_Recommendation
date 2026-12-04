"""[3주차 · 멘토 제공 · 홍연일] 상황별 추천을 사진 격자로 저장하고 우연 기대값과 비교합니다.

    python 실험/3주차_추천격자.py

대표 상품 60개에서 가장 많은 색·카테고리로 5개를 고르는 상황과 섞인 상황을 만듭니다.
번호를 안 가린 모델과 가린 모델을 각각 학습해 B안 추천을 비교합니다.
결과: 실험/결과_3주차_격자_<drop>.png, 실험/결과_3주차_추천격자.md
"""
from collections import Counter

import numpy as np
from PIL import Image

from w3 import C, LiveRecommender, labels, onboarding, save, train


def grid(rows, items, path):
    cell = 110
    W = max(len(r) for _, r in rows)
    im = Image.new("RGB", (W * cell, len(rows) * cell), "white")
    for y, (_, r) in enumerate(rows):
        for x, i in enumerate(r):
            try:
                im.paste(Image.open(C.ROOT / items.loc[i, "image_path"]).convert("RGB").resize((cell - 6, cell - 6)), (x * cell + 3, y * cell + 3))
            except OSError:
                pass
    im.save(path)


def main():
    items, col = labels()
    ob = onboarding()
    n_col = Counter(col.values())
    cats = items["category"].to_dict()
    cc, ct = Counter(col[i] for i in ob), Counter(cats[i] for i in ob)
    rng = np.random.default_rng(42)
    sit = []
    for c, n in cc.most_common(2):
        if n >= 5:
            sit.append((f"색 {c}", "col", c, [i for i in ob if col[i] == c][:5]))
    for c, n in ct.most_common(2):
        sit.append((f"카테고리 {c}", "cat", c, [i for i in ob if cats[i] == c][:5]))
    sit.append(("섞어서", None, None, [str(i) for i in rng.choice(ob, 5, replace=False)]))
    N = len(items)
    lines = ["| 상황 | 기준 | 우연 기대값(12칸) | 번호 안 가림 | 번호 가림 |", "|---|---|---|---|---|"]
    res = {}
    for drop in (0.0, 0.5):
        train("B", "test", id_drop=drop)
        rec = LiveRecommender("B", "test")
        rows, res[drop] = [], {}
        for name, kind, val, picks in sit:
            r = rec.recommend_from_items(picks)
            rows.append((name, picks + r))
            res[drop][name] = sum((col[i] if kind == "col" else cats[i]) == val for i in r) if kind else None
        grid(rows, items, C.ROOT / "실험" / f"결과_3주차_격자_{drop}.png")
    for name, kind, val, _ in sit:
        base = (n_col[val] if kind == "col" else Counter(cats.values())[val]) / N * C.K if kind else None
        f = (lambda x: "—" if x is None else f"{x}/12")
        lines.append(f"| {name} | {val or '—'} | {'—' if base is None else f'{base:.1f}'} | {f(res[0.0][name])} | {f(res[0.5][name])} |")
    save("결과_3주차_추천격자.md", "\n".join(lines) + "\n\n격자의 앞 5칸은 고른 상품, 뒤 12칸은 추천입니다. 카테고리는 정렬 규칙 때문에 최대 4/12입니다.")


if __name__ == "__main__":
    main()
