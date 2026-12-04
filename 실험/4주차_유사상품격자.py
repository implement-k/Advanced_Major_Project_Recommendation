"""[4주차 · 멘토 제공 · 이준혁] 유사 상품 10개를 사진 벡터와 설명글 벡터로 찾아 비교합니다.

    python 실험/4주차_유사상품격자.py
    python 실험/4주차_유사상품격자.py --seed 43 --n 60

서버의 GET /similar/{item_id}는 사진 벡터(img_emb)로 비슷한 상품 10개를 찾습니다.
같은 상품을 설명글 벡터(txt_emb)로 찾으면 무엇이 달라지는지 봅니다.

  같은 카테고리 / 같은 색 : 찾은 10개 중 질의 상품과 카테고리(색)가 같은 비율
  우연 기대값             : 아무 상품이나 10개 골랐을 때의 같은 비율
  두 방식이 겹친 상품     : 사진 10개와 설명글 10개에 함께 든 상품 수 (10개 중)

질의는 대표 상품 60개 중 n개를 시드로 고릅니다. 검색은 Flat(정확 검색)과 같은 내적 계산입니다.
결과: 실험/결과_4주차_유사상품.md, 실험/결과_4주차_유사상품_격자.png
  격자는 질의 8개 × 2줄: 윗줄 = [질의 | 사진 벡터 10개], 아랫줄 = [질의 | 설명글 벡터 10개]
"""
import argparse
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw

from w3 import C, labels, onboarding, save
from common.interfaces import load_item_emb

K = 10


def top(X, q, k=K):
    s = X @ X[q]
    s[q] = -9
    return np.argsort(-s)[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=60, help="질의 상품 수 (대표 상품 60개 중)")
    a = ap.parse_args()
    ids, IMG = load_item_emb("img")
    _, TXT = load_item_emb("txt")
    pos = {i: k for k, i in enumerate(ids)}
    items, col = labels()
    cat = items["category"].to_dict()
    ob = [i for i in onboarding() if i in pos]
    q_ids = list(np.random.default_rng(a.seed).choice(ob, min(a.n, len(ob)), replace=False))

    stat = {m: Counter() for m in ("사진", "설명글")}
    overlap = []
    found = {}
    for q in q_ids:
        qi = pos[q]
        r = {"사진": [ids[j] for j in top(IMG, qi)], "설명글": [ids[j] for j in top(TXT, qi)]}
        found[q] = r
        overlap.append(len(set(r["사진"]) & set(r["설명글"])))
        for m, lst in r.items():
            stat[m]["cat"] += sum(cat[i] == cat[q] for i in lst)
            stat[m]["col"] += sum(col[i] == col[q] for i in lst)

    N = len(ids)
    cc, colc = Counter(cat[i] for i in ids), Counter(col[i] for i in ids)
    base_cat = np.mean([(cc[cat[q]] - 1) / (N - 1) for q in q_ids])
    base_col = np.mean([(colc[col[q]] - 1) / (N - 1) for q in q_ids])
    tot = len(q_ids) * K
    lines = ["| 찾는 방식 | 같은 카테고리 | 같은 색 |", "|---|---|---|"]
    for m in ("사진", "설명글"):
        lines.append(f"| {m} 벡터 | {stat[m]['cat'] / tot:.1%} | {stat[m]['col'] / tot:.1%} |")
    lines.append(f"| 우연 기대값 | {base_cat:.1%} | {base_col:.1%} |")
    note = (f"질의 {len(q_ids)}개 (대표 상품 중, 시드 {a.seed}), 질의마다 {K}개. "
            f"두 방식이 겹친 상품: 평균 {np.mean(overlap):.1f}개 / {K}개 (최소 {min(overlap)}, 최대 {max(overlap)}).\n"
            "색은 설명글에서 읽은 라벨입니다. 설명글에는 색 이름이 들어 있어 설명글 벡터가 색에서 유리합니다(신재욱 3주차).")
    save("결과_4주차_유사상품.md", "\n".join(lines) + "\n\n" + note)

    cell, show = 100, q_ids[:8]
    im = Image.new("RGB", ((K + 1) * cell + 8, len(show) * 2 * cell), "white")
    d = ImageDraw.Draw(im)
    for y, q in enumerate(show):
        for row, m in enumerate(("사진", "설명글")):
            yy = (2 * y + row) * cell
            for x, i in enumerate([q] + found[q][m]):
                try:
                    im.paste(Image.open(C.ROOT / items.loc[i, "image_path"]).convert("RGB").resize((cell - 6, cell - 6)), (x * cell + 3 + (8 if x else 0), yy + 3))
                except OSError:
                    pass
            d.rectangle([cell + 3, yy + 2, cell + 6, yy + cell - 2], fill=(47, 91, 211) if row == 0 else (196, 106, 18))
    path = C.ROOT / "실험" / "결과_4주차_유사상품_격자.png"
    im.save(path)
    print("격자:", path, "(파란 막대 줄 = 사진 벡터, 주황 막대 줄 = 설명글 벡터)")


if __name__ == "__main__":
    main()
