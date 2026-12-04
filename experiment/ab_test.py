"""[전환 분석 · 6팀] A/B 실험 (오프라인 시뮬레이션) — 두 추천 결과의 차이가 우연인지 판단

    python -m experiment.ab_test artifacts/recs_ttA_test.parquet artifacts/recs_ttB_test.parquet
    python -m experiment.ab_test A.parquet B.parquet --metric recall --split test --boot 2000

두 가지 비교를 함께 보여줍니다.
  ① 그룹 분할 A/B : 사용자를 해시로 반씩 나눠 한쪽엔 A, 한쪽엔 B (실제 온라인 A/B와 같은 구조)
  ② 짝지은 비교    : 같은 사용자 전원에 A·B 둘 다 적용 (분산이 작아 차이가 더 선명)
각각 부트스트랩 95% 신뢰구간을 구해, 구간이 0을 포함하지 않으면 '의미 있는 차이'로 봅니다.
※ 실제 사용자에게 노출한 온라인 실험이 아니라 과거 로그 재현입니다. 발표 때 반드시 밝힐 것.
"""
import argparse
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from common.evaluate import per_user_scores  # noqa: E402
from common.interfaces import check_recs, truth  # noqa: E402


def boot_ci(x, n, rng):
    """배열 x의 평균에 대한 부트스트랩 95% 신뢰구간 (lo, hi). n = 반복 횟수."""
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return np.percentile(means, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--metric", default="ndcg", choices=["ndcg", "recall", "hit"])
    ap.add_argument("--k", type=int, default=C.K)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    rng = np.random.default_rng(C.SEED)

    gt = truth(a.split)
    ra, rb = pd.read_parquet(a.a), pd.read_parquet(a.b)
    check_recs(ra); check_recs(rb)
    sa = per_user_scores(ra, gt, a.k).set_index("user_id")[a.metric]
    sb = per_user_scores(rb, gt, a.k).set_index("user_id")[a.metric]
    na, nb = Path(a.a).stem.replace("recs_", ""), Path(a.b).stem.replace("recs_", "")

    # ① 그룹 분할: user_id 해시 → 재현 가능하고 두 모델과 무관한 무작위 배정
    grp_b = np.array([zlib.crc32(f"{C.SEED}:{u}".encode()) % 2 == 1 for u in sa.index])
    xa, xb = sa.values[~grp_b], sb.values[grp_b]
    diffs = rng.choice(xb, (a.boot, len(xb))).mean(1) - rng.choice(xa, (a.boot, len(xa))).mean(1)
    lo1, hi1 = np.percentile(diffs, [2.5, 97.5])

    # ② 짝지은 비교
    d = (sb - sa).values
    lo2, hi2 = boot_ci(d, a.boot, rng)

    m = f"{a.metric}@{a.k}"
    print(f"\n지표: {m}   split: {a.split}   부트스트랩 {a.boot}회\n")
    print(f"① 그룹 분할 A/B   A={na} ({len(xa):,}명) {xa.mean():.4f}   B={nb} ({len(xb):,}명) {xb.mean():.4f}")
    print(f"   차이(B−A) {xb.mean() - xa.mean():+.4f}   95% CI [{lo1:+.4f}, {hi1:+.4f}]   "
          f"{'의미 있음' if lo1 > 0 or hi1 < 0 else '우연일 수 있음'}")
    print(f"② 짝지은 비교     전원 {len(d):,}명   A {sa.mean():.4f}   B {sb.mean():.4f}")
    print(f"   차이(B−A) {d.mean():+.4f}   95% CI [{lo2:+.4f}, {hi2:+.4f}]   "
          f"{'의미 있음' if lo2 > 0 or hi2 < 0 else '우연일 수 있음'}")
    print(f"   B가 더 나은 사용자 {np.mean(d > 0):.1%} / 같음 {np.mean(d == 0):.1%} / A가 더 나은 사용자 {np.mean(d < 0):.1%}")


if __name__ == "__main__":
    main()
