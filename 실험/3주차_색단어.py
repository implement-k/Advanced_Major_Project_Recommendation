"""[3주차 · 멘토 제공 · 신재욱] 설명글에서 색 단어를 지운 텍스트 검색을 조건별로 잽니다.

    python 실험/3주차_색단어.py

조건: 원본 / 색 단어 제거 / 색 단어와 collection 제거(가짜 데이터에서만 의미 있음)
결과: 실험/결과_3주차_색단어.md
"""
import re

import faiss
import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

from w3 import labels, save


def main():
    items, col = labels()
    ids = list(items.index)
    y = np.array([col[i] for i in ids])
    words = sorted({c for c in y if c}, key=len, reverse=True)
    m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
    p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    T = [str(items.loc[i, "text"]) for i in ids]
    pat = re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\b", re.I)
    tidy = lambda t: re.sub(r"(\s*\.\s*)+", ". ", re.sub(r"\s+", " ", t)).strip()  # noqa: E731
    nocol = lambda t: pat.sub("", t)  # noqa: E731
    nocoll = lambda t: re.sub(r"collection\s*\d+", "", t, flags=re.I)  # noqa: E731

    def enc(ts):
        o = []
        with torch.no_grad():
            for s in range(0, len(ts), 128):
                f = m.get_text_features(**p(text=ts[s:s + 128], return_tensors="pt", padding=True, truncation=True))
                o.append((f.pooler_output if hasattr(f, "pooler_output") else f).numpy())
        o = np.vstack(o).astype("float32")
        return o / np.linalg.norm(o, axis=1, keepdims=True)

    rows = ["| 조건 | 같은 색 비율 | 예시 |", "|---|---|---|"]
    conds = [("원본", T), ("색 단어 제거", [tidy(nocol(t)) for t in T]), ("색 단어 + collection 제거", [tidy(nocoll(nocol(t))) for t in T])]
    for name, ts in conds:
        E = enc(ts)
        ix = faiss.IndexFlatIP(E.shape[1])
        ix.add(E)
        _, I = ix.search(E, 11)
        v = np.mean([[y[j] == y[q] for j in [x for x in r if x != q][:10]] for q, r in enumerate(I)])
        rows.append(f"| {name} | {v:.2%} | {ts[0][:60]} |")
    _, c = np.unique(y, return_counts=True)
    save("결과_3주차_색단어.md", "\n".join(rows) + f"\n\n무작위 이웃의 기대값: {((c / c.sum()) ** 2).sum():.2%} (상품 {len(ids):,}개, 색 {len(c)}종)")


if __name__ == "__main__":
    main()
