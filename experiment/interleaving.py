"""[전환 분석 · 6팀] Team-Draft Interleaving — 한 화면에 A안·B안을 섞어 보여 주고 클릭으로 승자를 가림

참고: Radlinski, Kurup, Joachims (CIKM 2008) 의 Team-Draft 방식,
      Chapelle et al. (ACM TOIS 2012) 의 대규모 검증.

200명을 100:100으로 나누는 대신, 한 사람에게 두 안을 모두 보여 주므로 적은 인원으로도 차이를 잡아냅니다.
"""
import numpy as np


def team_draft(list_a, list_b, k, rng):
    """A·B 추천 목록을 Team-Draft 방식으로 섞어 k개를 만든다.
    반환: [(item_id, source)], source는 그 상품을 '넣은' 팀 "A" 또는 "B".

    규칙
      - 매 라운드 동전을 던져 먼저 고를 팀을 정하고, 두 팀이 한 번씩 고른다.
      - 각 팀은 자기 목록에서 '아직 화면에 없는' 가장 위 상품을 고른다.
      - k개가 차거나 두 목록이 모두 바닥나면 멈춘다.
      - 한 팀 목록이 바닥나면 다른 팀이 계속 고른다.
    rng: np.random.Generator (재현을 위해 밖에서 시드를 정해 넘김)"""
    # TODO(6팀): Team-Draft interleaving
    lists = {"A": list_a, "B": list_b}
    ptr = {"A": 0, "B": 0}      # 각 팀이 자기 목록에서 어디까지 봤나
    shown = set()               # 이미 화면에 들어간 상품
    out = []

    def next_new(team):
        """team 목록에서 아직 화면에 없는 가장 위 상품. 없으면 None."""
        lst = lists[team]
        while ptr[team] < len(lst) and lst[ptr[team]] in shown:
            ptr[team] += 1      # 이미 나온 상품(공통 상품)은 건너뜀
        if ptr[team] < len(lst):
            item = lst[ptr[team]]
            ptr[team] += 1
            return item
        return None

    while len(out) < k:
        order = ["A", "B"] if rng.random() < 0.5 else ["B", "A"]   # 동전 던지기
        added = False
        for team in order:
            if len(out) >= k:
                break
            item = next_new(team)
            if item is None:                    # 내 목록이 바닥남 → 상대 팀이 대신 고름
                team = "B" if team == "A" else "A"
                item = next_new(team)
            if item is None:
                continue
            shown.add(item)
            out.append((item, team))
            added = True
        if not added:                           # 두 목록 다 바닥남
            break
    return out


def winner(sources_clicked):
    a = sources_clicked.count("A")
    b = sources_clicked.count("B")

    if a > b:
        return "A"
    elif b > a:
        return "B"
    else:
        return "tie"


def win_rate_ci(wins_b: int, wins_a: int, n_boot: int = 2000, seed: int = 42):
    """무승부를 뺀 학생 중 B가 이긴 비율과 부트스트랩 95% 신뢰구간.
    반환: (rate, lo, hi). 표본이 0이면 (nan, nan, nan)."""
    # 무승부는 전달되지 않으며, 각 승부를 0(A 승) 또는 1(B 승)로 표현한다.
    # 잘못된 인원수 / 부트스트랩 횟수는 조용히 보정하지 않고 명시적으로 알린다.
    for name, value in (("wins_b", wins_b), ("wins_a", wins_a)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"{name}은 0 이상의 정수여야 합니다.")
    if isinstance(n_boot, (bool, np.bool_)) or not isinstance(n_boot, (int, np.integer)) or n_boot <= 0:
        raise ValueError("n_boot는 양의 정수여야 합니다.")

    n = wins_b + wins_a
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))

    rate = float(wins_b / n)
    outcomes = np.concatenate((np.ones(wins_b, dtype=np.int8),
                               np.zeros(wins_a, dtype=np.int8)))
    rng = np.random.default_rng(seed)
    # 1회에 n개씩 복원추출하는 과정을 n_boot번 반복하여 승률 분포를 만든다.
    boot_rates = rng.choice(outcomes, size=(n_boot, n), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot_rates, [2.5, 97.5])
    return (rate, float(lo), float(hi))
