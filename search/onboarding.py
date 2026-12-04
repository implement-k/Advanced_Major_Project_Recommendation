"""[검색 · 3팀] 온보딩 상품 세트 — 200명 테스트 첫 화면에서 학생이 고를 상품 60개

    python -m search.onboarding --n 60
결과: artifacts/onboarding_items.parquet (item_id, cluster)  → 6팀 테스트 화면

스타일이 한쪽으로 몰리면 학생 취향을 제대로 알 수 없으므로,
CLIP 이미지 벡터를 n개 군집으로 나누고 군집마다 '가장 대표적인 상품' 하나씩 고릅니다.
"""
import argparse
import sys
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from common.interfaces import load_item_emb, load_items  # noqa: E402


def pick_representatives(X: np.ndarray, n: int, seed: int = C.SEED):
    """정규화된 벡터 X[N, d]에서 서로 다른 스타일의 대표 상품 n개의 index와 군집 번호를 반환.
    반환: (indices: 길이 n, 중복 없음), (clusters: 길이 n)"""
    # TODO(3팀, 2주차): k-means 군집별 대표 상품 고르기
    X = np.ascontiguousarray(X, dtype="float32")  # faiss는 float32, 연속 메모리만 받음
    km = faiss.Kmeans(X.shape[1], n, niter=25, seed=seed, spherical=True)
    km.train(X)
    _, assign = km.index.search(X, 1)
    assign = assign.ravel()
    indices, clusters = [], []
    for c in range(n):
        members = np.where(assign == c)[0]
        if len(members) == 0:  # 비어 있는 군집은 건너뜀
            continue
        indices.append(members[np.argmax(X[members] @ km.centroids[c])])
        clusters.append(c)
    if len(indices) < n:  # 빈 군집만큼 모자라면, 어느 중심에도 덜 가까운 상품부터 채움
        rest = np.setdiff1d(np.arange(len(X)), indices)
        far = rest[np.argsort((X[rest] @ km.centroids.T).max(1))[: n - len(indices)]]
        indices += far.tolist()
        clusters += assign[far].tolist()
    return np.array(indices), np.array(clusters)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=C.SEED, help="[4주차] 군집 시드. 검색팀이 정한 최종 시드를 넣습니다")
    a = ap.parse_args()
    ids, X = load_item_emb("img")
    items = load_items().set_index("item_id")
    ok = np.array([bool(items.loc[i, "has_image"]) if i in items.index else False for i in ids])
    ids, X = ids[ok], X[ok]  # 첫 화면에는 이미지 있는 상품만
    idx, clu = pick_representatives(X, a.n, a.seed)
    out = pd.DataFrame({"item_id": ids[idx], "cluster": clu})
    C.ART_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(C.ART_DIR / "onboarding_items.parquet", index=False)
    cats = items.loc[out["item_id"], "category"].value_counts()
    print(f"저장: {C.ART_DIR / 'onboarding_items.parquet'}  ({len(out)}개, 군집 {out.cluster.nunique()}개, 시드 {a.seed})")
    print("카테고리 분포:", cats.to_dict())


if __name__ == "__main__":
    main()
