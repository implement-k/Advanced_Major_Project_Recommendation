"""[검색 · 3팀] FAISS 유사 상품 검색 — search_similar(item_id, k)

    python -m search.faiss_index --build                 # 인덱스 생성 (Flat + HNSW)
    python -m search.faiss_index --query 0100000007      # 비슷한 상품 Top-10
    python -m search.faiss_index --bench                 # Flat(정확) vs HNSW(근사) 속도·정확도 비교
    python -m search.faiss_index --grid 8                # 검색 결과 이미지 격자 저장 (품질 점검용)

벡터가 L2 정규화돼 있으므로 내적(IP) = 코사인 유사도입니다.
"""
import argparse
import sys
import time
from pathlib import Path

import faiss
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from common.interfaces import load_item_emb, load_items  # noqa: E402

IDX_DIR = C.ART_DIR / "faiss"


def make_index(X: np.ndarray, kind: str = "flat"):
    """정규화된 벡터 X[N, d]로 내적(IP) 인덱스를 만들어 반환.
    kind="flat": 정확 검색(IndexFlatIP) / kind="hnsw": 근사 검색(IndexHNSWFlat, M=32, 내적 기준)."""
    d = X.shape[1]
    if kind == "flat":
        index = faiss.IndexFlatIP(d)
    else:
        index = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 80
    index.add(np.ascontiguousarray(X, dtype="float32"))
    return index


def topk_excluding_self(index, ids, q: np.ndarray, self_id, k: int):
    """질의 벡터 q[d]로 검색해 자기 자신(self_id)을 뺀 상위 k개 [(item_id, score)] 반환 (점수 내림차순)."""
    D, I = index.search(q.reshape(1, -1).astype("float32"), k + 1)
    out = [(str(ids[i]), float(s)) for s, i in zip(D[0], I[0]) if i >= 0 and ids[i] != self_id]
    return out[:k]


def build(kind: str = "img"):
    ids, X = load_item_emb(kind)
    IDX_DIR.mkdir(parents=True, exist_ok=True)
    flat = make_index(X, "flat")
    hnsw = make_index(X, "hnsw")
    faiss.write_index(flat, str(IDX_DIR / f"{kind}_flat.index"))
    faiss.write_index(hnsw, str(IDX_DIR / f"{kind}_hnsw.index"))
    np.save(IDX_DIR / f"{kind}_ids.npy", ids)
    print(f"인덱스 저장: {IDX_DIR}  ({len(ids):,}개, {X.shape[1]}차원)")


class SimilarSearch:
    """실험팀 데모 서버가 import해서 쓰는 검색기."""

    def __init__(self, kind: str = "img", index: str = "flat"):
        self.index = faiss.read_index(str(IDX_DIR / f"{kind}_{index}.index"))
        self.ids = np.load(IDX_DIR / f"{kind}_ids.npy", allow_pickle=True)
        self.pos = {iid: i for i, iid in enumerate(self.ids)}
        if hasattr(self.index, "hnsw"):
            self.index.hnsw.efSearch = 64

    def search_similar(self, item_id: str, k: int = 10):
        if item_id not in self.pos:
            raise KeyError(f"모르는 item_id: {item_id}")
        return topk_excluding_self(self.index, self.ids, self.index.reconstruct(self.pos[item_id]), item_id, k)


def bench(kind: str = "img", k: int = 10, n_query: int = 500):
    _, X = load_item_emb(kind)
    flat = faiss.read_index(str(IDX_DIR / f"{kind}_flat.index"))
    hnsw = faiss.read_index(str(IDX_DIR / f"{kind}_hnsw.index"))
    q = X[np.random.default_rng(C.SEED).choice(len(X), min(n_query, len(X)), replace=False)]
    t = time.perf_counter(); _, I_true = flat.search(q, k); t_flat = time.perf_counter() - t
    print(f"{'방식':<14}{'recall@'+str(k):>10}{'ms/쿼리':>10}")
    print(f"{'Flat(정확)':<14}{1.0:>10.3f}{t_flat / len(q) * 1000:>10.3f}")
    for ef in (16, 32, 64, 128):
        hnsw.hnsw.efSearch = ef
        t = time.perf_counter(); _, I = hnsw.search(q, k); dt = time.perf_counter() - t
        rec = np.mean([len(set(a) & set(b)) / k for a, b in zip(I, I_true)])
        print(f"{'HNSW ef=' + str(ef):<14}{rec:>10.3f}{dt / len(q) * 1000:>10.3f}")


def grid(n: int = 8, k: int = 6, kind: str = "img"):
    """쿼리 n개 × 결과 k개 이미지를 한 장으로 — 눈으로 품질 점검."""
    from PIL import Image
    items = load_items().set_index("item_id")
    s = SimilarSearch(kind)
    rng = np.random.default_rng(C.SEED)
    qs = rng.choice(s.ids, n, replace=False)
    cell = 96
    canvas = Image.new("RGB", ((k + 1) * cell, n * cell), "white")
    for r, qid in enumerate(qs):
        row = [qid] + [i for i, _ in s.search_similar(qid, k)]
        for c, iid in enumerate(row):
            try:
                im = Image.open(C.ROOT / items.loc[iid, "image_path"]).convert("RGB").resize((cell - 4, cell - 4))
                canvas.paste(im, (c * cell + 2, r * cell + 2))
            except Exception:
                pass
    out = C.ART_DIR / "similar_grid.jpg"
    canvas.save(out)
    print(f"저장: {out}  (맨 왼쪽 열 = 쿼리 상품)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="img", choices=["img", "txt"])
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--query")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--grid", type=int)
    a = ap.parse_args()
    if a.build:
        build(a.kind)
    if a.query:
        for iid, score in SimilarSearch(a.kind).search_similar(a.query, a.k):
            print(f"{iid}  {score:.4f}")
    if a.bench:
        bench(a.kind, a.k)
    if a.grid:
        grid(a.grid, kind=a.kind)
