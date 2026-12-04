"""HIST_LEN(1, 5, 20, 50) 학습·평가 실험.

과제에서 지정한 대로 validation split만 사용하고, HIST_LEN을 제외한
모든 학습 설정을 고정한다. 각 설정의 전체 지표와 평가 사용자의 이력 개수별
recall@12를 같이 저장한다.

실행:
    python '실험/홍연일_이력길이.py'

기존 학습 산출물만 다시 평가:
    python '실험/홍연일_이력길이.py' --skip-train

산출물:
    artifacts/hist_len/hist_{1,5,20,50}/  설정별 모델·추천·학습 기록
    artifacts/hist_len/results.csv        제출용 수치 표
    artifacts/hist_len/results.json       재현 정보를 포함한 결과
    artifacts/hist_len/results.md         마크다운 표
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config as C  # noqa: E402
from common.evaluate import evaluate, per_user_scores  # noqa: E402
from common.interfaces import history_for, truth  # noqa: E402

DEFAULT_HIST_VALUES = [1, 5, 20, 50]
SPLIT = "val"
VARIANT = "A"


def _history_group(n: int) -> str:
    if n == 0:
        return "0개"
    if n <= 4:
        return "1~4개"
    return "5개 이상"


def grouped_recall(recs: pd.DataFrame, k: int = C.K) -> dict[str, float | int | None]:
    """평가 사용자를 평가 직전 구매 이력 개수로 나누어 recall@k를 계산한다."""
    gt = truth(SPLIT)
    scores = per_user_scores(recs, gt, k)
    counts = history_for(SPLIT).groupby("user_id").size()
    scores["history_count"] = scores["user_id"].map(counts).fillna(0).astype(int)
    scores["history_group"] = scores["history_count"].map(_history_group)

    out: dict[str, float | int | None] = {}
    for group in ["0개", "1~4개", "5개 이상"]:
        values = scores.loc[scores["history_group"] == group, "recall"]
        key = {"0개": "0", "1~4개": "1_4", "5개 이상": "5_plus"}[group]
        out[f"n_hist_{key}"] = int(len(values))
        out[f"recall_hist_{key}"] = round(float(values.mean()), 4) if len(values) else None
    return out


def train_one(hist_len: int, output_dir: Path, args: argparse.Namespace) -> None:
    cmd = [
        sys.executable,
        "-m",
        "ranking.two_tower",
        "--variant",
        VARIANT,
        "--split",
        SPLIT,
        "--hist",
        str(hist_len),
        "--dim",
        str(args.dim),
        "--epochs",
        str(args.epochs),
        "--batch",
        str(args.batch),
        "--lr",
        str(args.lr),
        "--temp",
        str(args.temp),
        "--device",
        args.device,
        "--output-dir",
        str(output_dir),
    ]
    if args.threads is not None:
        cmd.extend(["--threads", str(args.threads)])

    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def _markdown_table(results: pd.DataFrame, k: int) -> str:
    def value(row: pd.Series, col: str) -> str:
        v = row[col]
        if pd.isna(v):
            return "-"
        return f"{float(v):.4f}"

    lines = [
        f"| HIST_LEN | recall@{k} | ndcg@{k} | coverage |",
        "|---:|---:|---:|---:|",
    ]
    for _, row in results.iterrows():
        lines.append(
            f"| {int(row['hist_len'])} | {value(row, f'recall@{k}')} | "
            f"{value(row, f'ndcg@{k}')} | {value(row, 'coverage')} |"
        )

    lines.extend([
        "",
        f"| HIST_LEN | 이력 0개 recall@{k} (n) | 이력 1~4개 recall@{k} (n) | "
        f"이력 5개 이상 recall@{k} (n) |",
        "|---:|---:|---:|---:|",
    ])
    for _, row in results.iterrows():
        lines.append(
            f"| {int(row['hist_len'])} | {value(row, 'recall_hist_0')} "
            f"({int(row['n_hist_0'])}) | {value(row, 'recall_hist_1_4')} "
            f"({int(row['n_hist_1_4'])}) | {value(row, 'recall_hist_5_plus')} "
            f"({int(row['n_hist_5_plus'])}) |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hist-values", type=int, nargs="+", default=DEFAULT_HIST_VALUES)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--k", type=int, default=C.K)
    ap.add_argument("--output-root", type=Path, default=C.ART_DIR / "hist_len")
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    if any(v < 1 for v in args.hist_values):
        ap.error("--hist-values는 모두 1 이상이어야 합니다")
    if len(set(args.hist_values)) != len(args.hist_values):
        ap.error("--hist-values에 중복이 있습니다")

    output_root = args.output_root if args.output_root.is_absolute() else ROOT / args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    rows = []

    for hist_len in args.hist_values:
        output_dir = output_root / f"hist_{hist_len}"
        rec_path = output_dir / f"recs_tt{VARIANT}_{SPLIT}.parquet"
        training_path = output_dir / "training.json"

        if not args.skip_train:
            train_one(hist_len, output_dir, args)
        if not rec_path.exists():
            raise FileNotFoundError(f"{rec_path} 없음: --skip-train을 빼고 먼저 학습하세요")

        recs = pd.read_parquet(rec_path)
        metrics = evaluate(recs, split=SPLIT, k=args.k)
        groups = grouped_recall(recs, k=args.k)
        training = json.loads(training_path.read_text(encoding="utf-8")) if training_path.exists() else {}
        rows.append({
            "hist_len": hist_len,
            f"recall@{args.k}": metrics[f"recall@{args.k}"],
            f"ndcg@{args.k}": metrics[f"ndcg@{args.k}"],
            "coverage": metrics["coverage"],
            **groups,
            "train_seconds": training.get("train_seconds"),
        })

    results = pd.DataFrame(rows).sort_values("hist_len").reset_index(drop=True)
    csv_path = output_root / "results.csv"
    json_path = output_root / "results.json"
    md_path = output_root / "results.md"
    results.to_csv(csv_path, index=False)
    payload = {
        "fixed_conditions": {
            "split": SPLIT,
            "variant": VARIANT,
            "seed": C.SEED,
            "dim": args.dim,
            "epochs": args.epochs,
            "batch": args.batch,
            "lr": args.lr,
            "temp": args.temp,
            "device": args.device,
            "threads": args.threads,
            "k": args.k,
        },
        "results": results.replace({np.nan: None}).to_dict(orient="records"),
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_markdown_table(results, args.k) + "\n", encoding="utf-8")

    print("\n=== 이력 길이 실험 결과 ===")
    print(results.to_string(index=False))
    print(f"\n저장: {csv_path}")
    print(f"저장: {json_path}")
    print(f"저장: {md_path}")


if __name__ == "__main__":
    main()
