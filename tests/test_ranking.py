"""후보 생성·랭킹 · 2팀 자동 채점:  pytest tests/test_ranking.py -v"""
import itertools

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ranking.deepfm import fm_interaction
from ranking.live import apply_rules
from ranking.two_tower import inbatch_softmax_loss, masked_mean


# ① 마스크 평균 ──────────────────────────────────────────
def test_masked_mean_ignores_padding():
    x = torch.tensor([[[1., 1.], [3., 3.], [100., 100.]]])
    m = torch.tensor([[1., 1., 0.]])
    assert torch.allclose(masked_mean(x, m), torch.tensor([[2., 2.]]))


def test_masked_mean_empty_history_is_zero():
    x = torch.randn(2, 4, 3)
    m = torch.zeros(2, 4)
    out = masked_mean(x, m)
    assert out.shape == (2, 3) and torch.allclose(out, torch.zeros(2, 3))


# ② in-batch softmax 손실 ───────────────────────────────
def _ref_loss(uv, iv, y, logq, temp):
    B = len(y)
    total = 0.0
    for i in range(B):
        logits = []
        for j in range(B):
            if j != i and y[j] == y[i]:
                continue
            logits.append(float(uv[i] @ iv[j]) / temp - float(logq[y[j]]))
        pos = float(uv[i] @ iv[i]) / temp - float(logq[y[i]])
        total += -(pos - np.log(np.exp(logits).sum()))
    return total / B


def test_inbatch_loss_matches_reference():
    g = torch.Generator().manual_seed(0)
    uv = F.normalize(torch.randn(6, 8, generator=g), dim=-1)
    iv = F.normalize(torch.randn(6, 8, generator=g), dim=-1)
    y = torch.tensor([0, 1, 2, 3, 4, 5])
    logq = torch.log(torch.tensor([.3, .2, .2, .1, .1, .1]))
    got = float(inbatch_softmax_loss(uv, iv, y, logq, 0.1))
    assert abs(got - _ref_loss(uv, iv, y, logq, 0.1)) < 1e-4


def test_inbatch_loss_masks_duplicate_items():
    g = torch.Generator().manual_seed(1)
    uv = F.normalize(torch.randn(5, 8, generator=g), dim=-1)
    iv = F.normalize(torch.randn(5, 8, generator=g), dim=-1)
    y = torch.tensor([2, 2, 0, 1, 2])   # 상품 2가 세 번 → 서로를 음성으로 쓰면 안 됨
    logq = torch.zeros(3)
    got = float(inbatch_softmax_loss(uv, iv, y, logq, 0.05))
    assert abs(got - _ref_loss(uv, iv, y, logq, 0.05)) < 1e-3


# ③ FM 2차항 ─────────────────────────────────────────────
@pytest.mark.week(2)
def test_fm_equals_pairwise_sum():
    e = torch.randn(4, 5, 3)
    brute = torch.stack([sum((e[b, i] * e[b, j]).sum() for i, j in itertools.combinations(range(5), 2))
                         for b in range(4)]).unsqueeze(1)
    out = fm_interaction(e)
    assert out.shape == (4, 1) and torch.allclose(out, brute, atol=1e-5)


# ④ 정렬 규칙 ────────────────────────────────────────────
@pytest.mark.week(2)
def test_rules_exclude_picked_and_cap_category():
    ids = [f"i{j}" for j in range(10)]
    cats = ["T"] * 6 + ["S"] * 4
    scores = np.arange(10, 0, -1, dtype=float)   # i0이 가장 높음
    out = apply_rules(scores, ids, cats, exclude=["i0"], k=5, max_per_cat=3)
    assert "i0" not in out
    assert out == ["i1", "i2", "i3", "i6", "i7"]


@pytest.mark.week(2)
def test_rules_fill_when_category_cap_too_tight():
    ids = [f"i{j}" for j in range(6)]
    cats = ["T"] * 6
    out = apply_rules(np.arange(6, 0, -1, dtype=float), ids, cats, exclude=[], k=4, max_per_cat=2)
    assert out == ["i0", "i1", "i2", "i3"], "제한 때문에 못 채우면 점수순으로 보충"
    assert len(set(out)) == 4
