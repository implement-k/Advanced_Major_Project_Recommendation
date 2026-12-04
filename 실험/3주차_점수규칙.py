"""[3주차 · 멘토 제공 · 박태수] 두 점수 규칙의 검정력을 가상 실험으로 비교합니다.

    python 실험/3주차_점수규칙.py --both 0.46

가정: 학생 n명, 화면 12칸, 공통 상품 비율 both. B 전용 상품은 A 전용 상품보다 lift배 잘 눌립니다.
공통 상품은 품질 차이가 없다고 놓고, 어느 쪽이 넣었는지는 동전으로 정합니다.
칸의 값 = "B 우세"로 판정한 비율. lift 1.0 줄은 잘못 판정 비율입니다(A 우세 포함).
결과: 실험/결과_3주차_점수규칙.md
"""
import argparse

import numpy as np

from w3 import save
from experiment.interleaving import win_rate_ci


def one(rng, n, both, p, lift):
    """학생 n명의 (공통 제외, 넣은 쪽 점수) 승패 수."""
    n_both = rng.binomial(12, both, n)
    rest = 12 - n_both
    n_a = rng.binomial(rest, .5)
    n_b = rest - n_a
    click_a = rng.binomial(n_a, p)
    click_b = rng.binomial(n_b, min(1, p * lift))
    click_c = rng.binomial(n_both, p)
    c_to_a = rng.binomial(click_c, .5)
    c_to_b = click_c - c_to_a
    return (int((click_b > click_a).sum()), int((click_a > click_b).sum())), (int((click_b + c_to_b > click_a + c_to_a).sum()), int((click_a + c_to_a > click_b + c_to_b).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--both", type=float, default=0.46)
    ap.add_argument("--click", type=float, default=0.10, help="칸마다 누를 확률")
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    lines = ["| 학생 수 | lift | 공통 제외: 평균 승부 | 공통 제외: B 우세 | 공통 제외: 잘못/A 우세 | 넣은 쪽: 평균 승부 | 넣은 쪽: B 우세 | 넣은 쪽: 잘못/A 우세 |", "|---|---|---|---|---|---|---|---|"]
    for n in (50, 100, 200):
        for lift in (1.0, 1.25, 1.5, 2.0):
            acc = {0: [0, 0, 0], 1: [0, 0, 0]}
            for _ in range(a.reps):
                for k, (b, x) in enumerate(one(rng, n, a.both, a.click, lift)):
                    acc[k][0] += b + x
                    if b + x >= 20:
                        _, lo, hi = win_rate_ci(b, x, n_boot=500, seed=int(rng.integers(1 << 30)))
                        acc[k][1] += lo > .5
                        acc[k][2] += hi < .5
            f = lambda v: f"{v[0] / a.reps:.1f} | {v[1] / a.reps:.1%} | {v[2] / a.reps:.1%}"  # noqa: E731
            lines.append(f"| {n} | {lift} | {f(acc[0])} | {f(acc[1])} |")
    save("결과_3주차_점수규칙.md", "\n".join(lines) + f"\n\n공통 상품 비율 {a.both}, 칸별 클릭 확률 {a.click}, 반복 {a.reps}회, 승부 20명 미만은 판정 보류")


if __name__ == "__main__":
    main()
