"""전환 분석 · 6팀 자동 채점:  pytest tests/test_experiment.py -v"""
import numpy as np
import pytest

from experiment.ab_test import boot_ci
from experiment.interleaving import team_draft, win_rate_ci, winner


# ① Team-Draft interleaving ─────────────────────────────
def test_team_draft_basic_properties():
    a = [f"a{i}" for i in range(12)]
    b = [f"b{i}" for i in range(12)]
    out = team_draft(a, b, 12, np.random.default_rng(0))
    items = [i for i, _ in out]
    assert len(out) == 12 and len(set(items)) == 12
    assert sum(s == "A" for _, s in out) == 6, "라운드마다 한 번씩 → 6:6"
    for i, s in out:
        assert (i in a) if s == "A" else (i in b)


def test_team_draft_keeps_each_teams_order():
    a = [f"a{i}" for i in range(12)]
    b = [f"b{i}" for i in range(12)]
    out = team_draft(a, b, 12, np.random.default_rng(1))
    assert [i for i, s in out if s == "A"] == a[:6]
    assert [i for i, s in out if s == "B"] == b[:6]


def test_team_draft_shared_items_not_duplicated():
    a = ["x", "y", "a1", "a2", "a3", "a4"]
    b = ["x", "y", "b1", "b2", "b3", "b4"]
    out = team_draft(a, b, 6, np.random.default_rng(2))
    items = [i for i, _ in out]
    assert len(items) == 6 and len(set(items)) == 6 and {"x", "y"} <= set(items)


def test_team_draft_short_lists():
    out = team_draft(["a1"], ["b1", "b2", "b3"], 12, np.random.default_rng(3))
    assert sorted(i for i, _ in out) == ["a1", "b1", "b2", "b3"]


def test_team_draft_first_pick_is_random():
    firsts = {team_draft(["a"], ["b"], 2, np.random.default_rng(s))[0][1] for s in range(20)}
    assert firsts == {"A", "B"}


# ② 승자 판정 ────────────────────────────────────────────
def test_winner():
    assert winner(["A", "B", "B"]) == "B"
    assert winner(["A", "A", "both"]) == "A"
    assert winner(["A", "B"]) == "tie"
    assert winner([]) == "tie"
    assert winner(["both", "both"]) == "tie"


# ③ 승률 신뢰구간 ───────────────────────────────────────
@pytest.mark.week(2)
def test_win_rate_ci():
    r, lo, hi = win_rate_ci(70, 30)
    assert abs(r - 0.7) < 1e-9 and lo < 0.7 < hi and lo > 0.5
    r, lo, hi = win_rate_ci(52, 48)
    assert lo < 0.5 < hi
    assert np.isnan(win_rate_ci(0, 0)[0])


# ④ 부트스트랩 ───────────────────────────────────────────
@pytest.mark.week(2)
def test_boot_ci():
    rng = np.random.default_rng(0)
    x = rng.normal(5, 1, 400)
    lo, hi = boot_ci(x, 1000, np.random.default_rng(1))
    assert lo < x.mean() < hi
    assert 0.12 < hi - lo < 0.28, "표준오차 0.05 → 95% 구간 폭 약 0.2"
