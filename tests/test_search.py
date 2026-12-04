"""검색 · 3팀 자동 채점:  pytest tests/test_search.py -v"""
import numpy as np
import pytest

from search.clip_embed import l2norm
from search.faiss_index import make_index, topk_excluding_self
from search.onboarding import pick_representatives


def rand(n=300, d=32, seed=0):
    return l2norm(np.random.default_rng(seed).normal(size=(n, d)))


# ① 행별 L2 정규화 ─────────────────────────────────────
def test_l2norm_unit_length():
    x = np.random.default_rng(1).normal(size=(50, 16)) * 7
    y = l2norm(x)
    assert y.dtype == np.float32
    assert np.allclose(np.linalg.norm(y, axis=1), 1, atol=1e-5)


def test_l2norm_keeps_direction_and_zero_rows():
    x = np.array([[3.0, 4.0], [0.0, 0.0]])
    y = l2norm(x)
    assert np.allclose(y[0], [0.6, 0.8], atol=1e-6)
    assert np.all(np.isfinite(y)) and np.allclose(y[1], 0)


# ② FAISS 인덱스 ───────────────────────────────────────
@pytest.mark.parametrize("kind", ["flat", "hnsw"])
def test_make_index_finds_itself(kind):
    X = rand()
    idx = make_index(X, kind)
    assert idx.ntotal == len(X)
    D, I = idx.search(X[:20], 1)
    assert (I[:, 0] == np.arange(20)).mean() >= 0.95
    assert np.allclose(D[:, 0], 1, atol=1e-3), "내적 인덱스인지 확인 (정규화 벡터 자기 자신 = 1)"


def test_flat_matches_bruteforce():
    X = rand(seed=2)
    idx = make_index(X, "flat")
    _, I = idx.search(X[:5], 10)
    brute = np.argsort(-(X[:5] @ X.T), axis=1)[:, :10]
    assert (I == brute).all()


# ③ 자기 자신 제외 Top-k ────────────────────────────────
def test_topk_excludes_self_and_sorted():
    X = rand(seed=3)
    ids = np.array([f"i{j:03d}" for j in range(len(X))])
    idx = make_index(X, "flat")
    out = topk_excluding_self(idx, ids, X[7], "i007", 10)
    assert len(out) == 10
    assert "i007" not in [i for i, _ in out]
    scores = [s for _, s in out]
    assert scores == sorted(scores, reverse=True)
    best = ids[np.argsort(-(X @ X[7]))[1]]
    assert out[0][0] == best


# ④ 온보딩 대표 상품 ────────────────────────────────────
@pytest.mark.week(2)
def test_pick_representatives_covers_styles():
    rng = np.random.default_rng(4)
    centers = l2norm(rng.normal(size=(10, 32)))
    X = l2norm(np.repeat(centers, 40, 0) + rng.normal(0, 0.05, (400, 32)))
    true_style = np.repeat(np.arange(10), 40)
    idx, clu = pick_representatives(X, 10, seed=0)
    assert len(idx) == 10 and len(set(idx.tolist())) == 10
    assert len(clu) == 10
    assert len(set(true_style[idx])) >= 9, "10개 스타일에서 고르게 뽑혀야 함"


@pytest.mark.week(2)
def test_pick_representatives_exact_count_when_clusters_empty():
    X = rand(n=50, seed=5)
    idx, _ = pick_representatives(X, 20, seed=0)
    assert len(idx) == 20 and len(set(idx.tolist())) == 20
