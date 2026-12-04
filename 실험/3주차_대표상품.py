"""[3주차 · 멘토 제공 · 김대한] 시드별 대표 상품 60개의 카테고리 분포와 사진 격자를 만듭니다.

    python 실험/3주차_대표상품.py

결과: 실험/결과_3주차_대표상품.md, 실험/결과_3주차_대표상품_<시드>.png
"""
from collections import Counter

import numpy as np
from PIL import Image

from w3 import C, labels, save
from common.interfaces import load_item_emb
from search.onboarding import pick_representatives

SEEDS = [42, 43, 44, 45, 46]


def main():
    items, col = labels()
    ids, X = load_item_emb("img")
    X = np.ascontiguousarray(X, dtype="float32")
    cats = sorted(items["category"].unique())
    base = Counter(items["category"])
    lines = ["| 시드 | 색 종류 | coverage 평균 | coverage 최악 | " + " | ".join(cats) + " |", "|---|---|---|---|" + "---|" * len(cats),
             "| 전체 비율로 기대 | — | — | — | " + " | ".join(f"{base[c] / len(items) * 60:.1f}" for c in cats) + " |"]
    rng = np.random.default_rng(0)
    r = [(X @ X[rng.choice(len(X), 60, replace=False)].T).max(1).mean() for _ in range(300)]
    for s in SEEDS:
        idx, _ = pick_representatives(X, 60, s)
        sim = (X @ X[idx].T).max(1)
        c = Counter(items.loc[ids[i], "category"] for i in idx)
        lines.append(f"| {s} | {len({col[ids[i]] for i in idx})} | {sim.mean():.4f} | {sim.min():.4f} | " + " | ".join(str(c[k]) for k in cats) + " |")
        im = Image.new("RGB", (10 * 120, 6 * 120), "white")
        for n, i in enumerate(idx):
            try:
                im.paste(Image.open(C.ROOT / items.loc[ids[i], "image_path"]).convert("RGB").resize((114, 114)), ((n % 10) * 120 + 3, (n // 10) * 120 + 3))
            except OSError:
                pass
        im.save(C.ROOT / "실험" / f"결과_3주차_대표상품_{s}.png")
    save("결과_3주차_대표상품.md", "\n".join(lines) + f"\n\n무작위 60개 300번의 coverage 평균: {np.mean(r):.4f} (최고 {np.max(r):.4f})")


if __name__ == "__main__":
    main()
