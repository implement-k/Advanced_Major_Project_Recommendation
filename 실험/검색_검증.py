"""저장된 인덱스와 직접 내적 계산을 비교하는 실제 데이터 검증."""
import sys
from pathlib import Path

import faiss
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.interfaces import load_item_emb
from search.faiss_index import SimilarSearch, make_index, topk_excluding_self

faiss.omp_set_num_threads(1)
ids, X = load_item_emb('img')
saved_flat = SimilarSearch(index='flat')
saved_hnsw = SimilarSearch(index='hnsw')
memory_flat = make_index(X, 'flat')
memory_hnsw = make_index(X, 'hnsw')
memory_hnsw.hnsw.efSearch = 64
positions = np.random.default_rng(2026).choice(len(ids), 20, replace=False)
for pos in positions:
    iid = ids[pos]
    result = saved_flat.search_similar(iid)
    assert result == topk_excluding_self(memory_flat, ids, X[pos], iid, 10)
    # 독립 기준: FAISS 없이 전체 상품의 내적을 직접 계산한다.
    scores = X @ X[pos]
    scores[pos] = -np.inf
    expected = np.sort(scores)[-10:][::-1]
    actual = [score for _, score in result]
    assert np.allclose(actual, expected, atol=1e-6)
    hresult = saved_hnsw.search_similar(iid)
    assert hresult == topk_excluding_self(memory_hnsw, ids, X[pos], iid, 10)
    for r in (result, hresult):
        assert len(r) == 10 and len({i for i, _ in r}) == 10
        assert iid not in {i for i, _ in r}
        assert [s for _, s in r] == sorted([s for _, s in r], reverse=True)
print('PASS: 20 actual product queries; saved Flat equals in-memory Flat and brute-force scores.')
print('PASS: saved HNSW equals in-memory HNSW (M=32, efSearch=64, threads=1).')
print('PASS: both return 10 unique products, exclude self, and sort scores descending.')
