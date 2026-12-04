#!/usr/bin/env python3
"""2팀 ③번: Two-Tower A안의 temperature 실험을 팀 공식 환경에서 재현한다.

프로젝트 루트에 이 파일을 실험/오영민_temperature.py로 저장한 뒤 실행:
    python 실험/오영민_temperature.py --hist 20 --threads 1

전제: requirements.txt 설치, tools/make_toy_data.py와 common.split 실행,
      ranking/two_tower.py가 --temp/--hist/--output-dir/--device/--threads를 지원.
실제 FAISS와 PyArrow를 사용하며, 가상 검색/입출력은 사용하지 않는다.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C  # noqa: E402
from common.evaluate import evaluate  # noqa: E402
from common.interfaces import history_for, truth  # noqa: E402

TEMPS = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0)


def mean_sales_per_slot(recs: pd.DataFrame, history: pd.DataFrame, k: int) -> float:
    """검증 직전(train) 기간의 상품별 구매 건수를 추천 상위 K 슬롯 전체에서 평균.

    구매 0건인 상품은 0으로 세며, 여러 사용자에게 반복 추천된 상품은 노출 슬롯마다 센다.
    """
    sales = history.groupby("item_id").size()
    top = recs.loc[recs["rank"].between(1, k), "item_id"]
    if len(top) == 0:
        raise ValueError("상위 K 추천 슬롯이 없습니다")
    return float(top.map(sales).fillna(0).mean())


def make_markdown(df: pd.DataFrame, metadata: dict) -> str:
    rows = [
        "# 2팀 ③번: Temperature 실험 결과 (실행 출력)",
        "",
        "> 이 문서는 공식 코드 실행으로 자동 생성되었습니다. 설정 선택 이유와 한계는 제출용 결과 보고서에 별도로 작성합니다.",
        "",
        f"- 데이터 fingerprint: `{metadata['fingerprint']}`",
        f"- 설정: A안, val, hist={metadata['hist']}, dim=64, epochs=5, batch=512, lr=0.003, logQ=ON, seed={metadata['seed']}, cpu, threads={metadata['threads']}",
        "",
        "| temp | recall@12 | ndcg@12 | coverage | 추천 상품 평균 판매 수 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in df.itertuples(index=False):
        rows.append(f"| {r[0]:.2f} | {r[1]:.4f} | {r[2]:.4f} | {r[3]:.4f} | {r[4]:.2f} |")
    best_r = df.loc[df["recall@12"].idxmax()]
    best_c = df.loc[df["coverage"].idxmax()]
    rows += [
        "",
        f"- Recall@12 최고: temp={best_r['temp']:.2f} ({best_r['recall@12']:.4f})",
        f"- Coverage 최고: temp={best_c['temp']:.2f} ({best_c['coverage']:.4f})",
        "- 아래 수치에 근거한 서비스 목적별 설정 선택과 원인 가설을 본인이 작성해 제출하세요.",
    ]
    return "\n".join(rows) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="2팀 ③번, temperature 6개 공식 재현")
    parser.add_argument("--hist", type=int, default=20, help="① 이력 길이 선택 결과를 반영 (기본 20)")
    parser.add_argument("--threads", type=int, default=1, help="CPU 및 FAISS 스레드 수 (Work 검증 조건=1)")
    parser.add_argument("--output", type=Path, default=C.ART_DIR / "ohym_temperature")
    args = parser.parse_args()
    if args.hist < 1 or args.threads < 1:
        parser.error("--hist, --threads는 양수여야 합니다")
    if C.K != 12:
        parser.error("현재 과제는 K=12를 요구합니다. config.K를 확인하세요")
    for path in (C.ITEMS, C.TRAIN, C.VAL):
        if not path.is_file():
            parser.error(f"데이터가 없습니다: {path}. 합성 데이터 생성과 common.split을 먼저 실행하세요")

    # 실제 의존성 검증: fake 모듈을 추가하지 않음.
    try:
        import faiss
        import pyarrow
        import torch
    except ImportError as exc:
        parser.error(f"공식 의존성을 설치해야 합니다: {exc}")

    source = ROOT / "ranking" / "two_tower.py"
    if not source.is_file():
        parser.error(f"공통 모델 코드 없음: {source}")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    data_meta_path = C.PROC_DIR / "split_meta.json"
    metadata = json.loads(data_meta_path.read_text(encoding="utf-8")) if data_meta_path.is_file() else {}
    fingerprint = (f"{metadata.get('version', '?')}-{metadata.get('fingerprint', '?')}")
    env = os.environ.copy()
    env.update({"OMP_NUM_THREADS": str(args.threads), "MKL_NUM_THREADS": str(args.threads),
                "OPENBLAS_NUM_THREADS": str(args.threads), "PYTHONHASHSEED": str(C.SEED)})

    provenance = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "faiss": getattr(faiss, "__version__", "installed"),
        "pyarrow": pyarrow.__version__,
        "fingerprint": fingerprint,
        "model_sha256": sha256(source.read_bytes()).hexdigest(),
        "seed": C.SEED,
        "hist": args.hist,
        "threads": args.threads,
        "variant": "A", "split": "val", "epochs": 5, "dim": 64,
        "batch": 512, "lr": 0.003, "logq": True,
        "n_evaluation_users": len(truth("val")),
    }
    (out / "run_metadata.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    history = history_for("val")  # 오직 train 로그만을 인기 계산에 사용

    results = []
    for temp in TEMPS:
        trial = out / f"temp_{temp:.2f}".replace(".", "p")
        trial.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "ranking.two_tower", "--variant", "A", "--split", "val",
               "--hist", str(args.hist), "--temp", str(temp), "--dim", "64",
               "--epochs", "5", "--batch", "512", "--lr", "0.003",
               "--device", "cpu", "--threads", str(args.threads), "--output-dir", str(trial)]
        log_path = trial / "train.log"
        print(f"[학습] temp={temp:.2f} → {log_path}", flush=True)
        with log_path.open("w", encoding="utf-8") as fh:
            completed = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh,
                                       stderr=subprocess.STDOUT, check=False)
        if completed.returncode != 0:
            raise RuntimeError(f"temp={temp:.2f} 학습 실패. 확인: {log_path}")
        rec_path = trial / "recs_ttA_val.parquet"
        if not rec_path.is_file():
            raise RuntimeError(f"학습 결과가 없습니다: {rec_path}")
        recs = pd.read_parquet(rec_path)
        metrics = evaluate(recs, split="val", k=12)
        if metrics["users_missing"]:
            raise RuntimeError(f"temp={temp:.2f}: 평가 사용자 {metrics['users_missing']}명 누락")
        results.append({
            "temp": temp,
            "recall@12": float(metrics["recall@12"]),
            "ndcg@12": float(metrics["ndcg@12"]),
            "coverage": float(metrics["coverage"]),
            "평균 판매 수": round(mean_sales_per_slot(recs, history, 12), 4),
        })
        print(results[-1], flush=True)

    df = pd.DataFrame(results)
    df.to_csv(out / "temperature_results.csv", index=False, encoding="utf-8-sig")
    (out / "temperature_results.md").write_text(make_markdown(df, provenance), encoding="utf-8")
    print("\n--- 실제 실험 결과 ---")
    print(df.to_string(index=False))
    print(f"\nCSV/Markdown/실행 로그 저장: {out}")


if __name__ == "__main__":
    main()
