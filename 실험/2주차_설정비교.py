"""[2주차 · 멘토 제공] 설정값 하나를 바꿔 가며 시드 3개로 학습·평가하고 평균과 범위를 표로 냅니다.

    python 실험/2주차_설정비교.py --param temp   --values 0.05 0.1 0.2     # 오영민
    python 실험/2주차_설정비교.py --param epochs --values 3 5 10          # 이어진

학생이 고칠 코드는 없습니다. 실행 → 표를 양식에 붙이기 → 숫자를 근거로 판단 3줄.
결과: 화면 출력 + 실험/결과_2주차_<param>.md
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C  # noqa: E402
from common.evaluate import evaluate  # noqa: E402
from common.interfaces import history_for  # noqa: E402

SEEDS = [42, 43, 44]


def train(param, value, seed, variant):
    argv = ["ranking.two_tower", "--variant", variant, "--split", "val", f"--{param}", str(value)]
    code = ("import sys, runpy, config; config.SEED = %d; sys.argv = %r; "
            "runpy.run_module('ranking.two_tower', run_name='__main__')" % (seed, argv))
    env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, check=True,
                   stdout=subprocess.DEVNULL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--param", required=True, choices=["temp", "epochs", "dim", "lr", "batch"])
    ap.add_argument("--values", nargs="+", required=True)
    ap.add_argument("--variant", default="A", choices=["A", "B"])
    a = ap.parse_args()

    sales = history_for("val")["item_id"].value_counts()
    rows = []
    for v in a.values:
        for s in SEEDS:
            print(f"  {a.param}={v}  seed={s} 학습 중...", flush=True)
            train(a.param, v, s, a.variant)
            recs = pd.read_parquet(C.ART_DIR / f"recs_tt{a.variant}_val.parquet")
            m = evaluate(recs, split="val", k=C.K)
            rows.append({a.param: v, "seed": s, "recall@12": m["recall@12"], "ndcg@12": m["ndcg@12"],
                         "coverage": m["coverage"], "평균판매수": recs["item_id"].map(sales).fillna(0).mean()})
    df = pd.DataFrame(rows)

    def fmt(g, c, d):
        return f"{g[c].mean():.{d}f} ({g[c].min():.{d}f}~{g[c].max():.{d}f})"
    lines = [f"| {a.param} | recall@12 | ndcg@12 | coverage | 평균 판매 수 |", "|---|---|---|---|---|"]
    for v, g in df.groupby(a.param, sort=False):
        lines.append(f"| {v} | {fmt(g, 'recall@12', 4)} | {fmt(g, 'ndcg@12', 4)} | {fmt(g, 'coverage', 3)} | {fmt(g, '평균판매수', 1)} |")
    table = "\n".join(lines)
    note = (f"시드 {SEEDS} 3번 평균 (괄호 = 최소~최대). 두 줄의 범위가 겹치면 '차이 없음'으로 봅니다.\n"
            f"고정 조건: variant {a.variant}, val, 나머지는 two_tower 기본값")
    print("\n" + table + "\n\n" + note)
    out = ROOT / "실험" / f"결과_2주차_{a.param}.md"
    out.write_text(table + "\n\n" + note + "\n", encoding="utf-8")
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
