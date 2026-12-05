"""2팀 ④: 실제 CLIP을 사용한 A/B dim × epochs 실험 (CPU 실행, val 전용).

처음 실행:
  python 실험/eojin_dim.py --prepare-data --prepare-clip
중단 후 재개:
  python 실험/eojin_dim.py --resume

기존 데이터/임베딩은 덮어쓰지 않습니다. 가짜 인코더는 사용하지 않습니다.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
import numpy as np
import pandas as pd
import torch

import config as C
from common.baseline import popular_items
from common.evaluate import evaluate
from common.interfaces import check_item_emb, history_for, load_items, to_recs, truth


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def execute(command, log_path=None):
    """같은 Python으로 실행하고 로그를 파일과 콘솔에 남깁니다."""
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    started = time.perf_counter()
    log = Path(log_path).open("w", encoding="utf-8") if log_path else None
    try:
        with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8") as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                if log:
                    log.write(line)
                    log.flush()
            if proc.wait():
                raise RuntimeError(f"실행 실패: {command}. 로그: {log_path}")
    finally:
        if log:
            log.close()
    return time.perf_counter() - started


def prepare_data():
    raw_files = [C.RAW_DIR / C.TX_FILE, C.RAW_DIR / C.ITEM_FILE]
    if not any(p.exists() for p in raw_files):
        execute([sys.executable, "tools/make_toy_data.py"])
    elif not all(p.exists() for p in raw_files):
        raise RuntimeError("원본 데이터가 일부만 있습니다. 기존 파일을 확인하세요.")
    required = [C.ITEMS, C.TRAIN, C.VAL, C.PROC_DIR / "split_meta.json"]
    if not all(p.exists() for p in required):
        execute([sys.executable, "-m", "common.split"])


def prepare_clip(batch, threads):
    """검색팀 클래스는 재사용하되, 미완성 l2norm은 호출하지 않습니다."""
    if C.ITEM_EMB.exists():
        check_item_emb(pd.read_parquet(C.ITEM_EMB))
        print(f"기존 CLIP 파일 사용: {C.ITEM_EMB}", flush=True)
        return
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    from search.clip_embed import _features, open_image

    torch.set_num_threads(threads)
    model_name = "openai/clip-vit-base-patch32"
    revision = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
    model = CLIPModel.from_pretrained(model_name, revision=revision).to("cpu").eval()
    processor = CLIPProcessor.from_pretrained(model_name, revision=revision, use_fast=False)
    print(f"CLIP 로드: {model_name} on cpu", flush=True)
    items = load_items()
    img_parts, txt_parts, has_image = [], [], []
    started = time.perf_counter()
    for s in range(0, len(items), batch):
        chunk = items.iloc[s:s + batch]
        images = [open_image(p) for p in chunk.image_path]
        ok = [im is not None for im in images]
        images = [im if im is not None else Image.new("RGB", (224, 224), (128, 128, 128))
                  for im in images]
        with torch.no_grad():
            image_inputs = processor(images=images, return_tensors="pt")
            text_inputs = processor(text=chunk.text.tolist(), return_tensors="pt", padding=True,
                                    truncation=True, max_length=77)
            img_parts.append(_features(model.get_image_features(**image_inputs)).float().numpy())
            txt_parts.append(_features(model.get_text_features(**text_inputs)).float().numpy())
        has_image.extend(ok)
        for im in images:
            im.close()
        print(f"CLIP {s + len(chunk)}/{len(items)} ({time.perf_counter() - started:.1f}s)", flush=True)
    img = np.concatenate(img_parts).astype("float32")
    txt = np.concatenate(txt_parts).astype("float32")
    img /= np.maximum(np.linalg.norm(img, axis=1, keepdims=True), 1e-12)
    txt /= np.maximum(np.linalg.norm(txt, axis=1, keepdims=True), 1e-12)
    img[~np.array(has_image)] = txt[~np.array(has_image)]
    out = pd.DataFrame({"item_id": items.item_id, "img_emb": list(img), "txt_emb": list(txt),
                        "has_image": has_image})
    check_item_emb(out)
    C.ART_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(C.ITEM_EMB, index=False)
    provenance = {
        "encoder": "real_clip", "model": model_name,
        "revision": getattr(model.config, "_commit_hash", None),
        "items_sha256": file_hash(C.ITEMS), "embedding_sha256": file_hash(C.ITEM_EMB),
        "items": len(items), "device": "cpu", "threads": threads,
        "extraction_seconds": time.perf_counter() - started,
    }
    C.ITEM_EMB.with_suffix(".json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"실제 CLIP 저장 완료: {C.ITEM_EMB}", flush=True)


def mean_sales(recs):
    """추천 노출 1건마다 train 기간 상품 판매 건수를 붙인 뒤 평균 (중복 노출 포함)."""
    sales = history_for("val").item_id.value_counts()
    return float(recs.loc[recs["rank"] <= C.K, "item_id"].map(sales).fillna(0).mean())


def collect_results(output):
    rows = []
    for path in sorted(output.glob("*/result.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        rows.append({k: v for k, v in row.items() if k != "signature"})
    return pd.DataFrame(rows)


def save_table(output):
    table = collect_results(output)
    if not table.empty:
        table = table.sort_values(["variant", "dim", "epochs"], na_position="first")
        table.to_json(output / "results.json", orient="records", force_ascii=False, indent=2)
        columns = ["variant", "dim", "epochs", "recall@12", "ndcg@12", "coverage", "train_seconds", "mean_train_sales"]
        print("\n" + table[columns].to_string(index=False), flush=True)


def main():
    invocation_start = time.perf_counter()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", choices=["A", "B"], default=["A", "B"])
    ap.add_argument("--dims", nargs="+", type=int, default=[16, 32, 64, 128])
    ap.add_argument("--epochs", nargs="+", type=int, default=[5, 15])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--clip-batch", type=int, default=16)
    ap.add_argument("--prepare-data", action="store_true")
    ap.add_argument("--prepare-clip", action="store_true")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--output", type=Path, default=C.ART_DIR / "eojin_dim")
    args = ap.parse_args()
    if min(args.dims + args.epochs + [args.threads, args.clip_batch]) < 1:
        ap.error("차원·학습 횟수·스레드·배치 크기는 양수여야 합니다")
    torch.set_num_threads(args.threads)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    if args.prepare_data:
        prepare_data()
    if args.prepare_clip:
        prepare_clip(args.clip_batch, args.threads)
    if args.prepare_only:
        return
    required = [C.ITEMS, C.TRAIN, C.VAL, C.PROC_DIR / "split_meta.json"]
    if not all(p.exists() for p in required):
        ap.error("데이터가 없습니다. 먼저 --prepare-data를 사용하세요")
    if "B" in args.variants and not C.ITEM_EMB.exists():
        ap.error("B안 CLIP 파일이 없습니다. --prepare-clip 또는 --variants A를 사용하세요")
    if "B" in args.variants:
        emb = pd.read_parquet(C.ITEM_EMB)
        check_item_emb(emb)
        if set(load_items().item_id) - set(emb.item_id):
            ap.error("일부 상품의 CLIP 벡터가 없습니다. 전체 상품의 임베딩이 필요합니다")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    versions = {p: importlib.metadata.version(p) for p in
                ["torch", "numpy", "pandas", "pyarrow", "faiss-cpu", "transformers"]}
    source_files = [Path(__file__), ROOT / "ranking/two_tower.py", ROOT / "common/evaluate.py",
                    ROOT / "common/baseline.py", ROOT / "common/interfaces.py", ROOT / "config.py"]
    shared = {
        "inputs": {str(p.relative_to(ROOT)): file_hash(p) for p in required},
        "source": {str(p.relative_to(ROOT)): file_hash(p) for p in source_files},
        "versions": versions, "python": sys.version, "platform": platform.platform(),
        "device": "cpu", "threads": args.threads, "seed": C.SEED,
        "batch": 512, "lr": 0.003, "temp": 0.05, "hist_len": 20, "split": "val",
        "split_meta": json.loads((C.PROC_DIR / "split_meta.json").read_text(encoding="utf-8")),
    }
    (output / "environment.json").write_text(json.dumps(shared, ensure_ascii=False, indent=2), encoding="utf-8")
    execute([sys.executable, "-m", "pip", "freeze"], output / "requirements-lock.txt")

    baseline_dir = output / "popular"
    baseline_dir.mkdir(exist_ok=True)
    started = time.perf_counter()
    top = popular_items(history_for("val"), n=C.K)
    users = sorted(truth("val"))
    recs = to_recs(users, [top] * len(users), [[float(C.K - i) for i in range(C.K)]] * len(users))
    recs.to_parquet(baseline_dir / "recs_pop_val.parquet", index=False)
    baseline = {"variant": "popular", "dim": None, "epochs": None, **evaluate(recs, "val", C.K),
                "mean_train_sales": mean_sales(recs), "train_seconds": None,
                "wall_seconds": time.perf_counter() - started, "device": "cpu", "threads": args.threads}
    (baseline_dir / "result.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    save_table(output)

    executed_models = reused_models = 0
    for variant in args.variants:
        for dim in args.dims:
            for epochs in args.epochs:
                run_dir = output / f"{variant}_d{dim}_e{epochs}"
                signature = {**shared, "variant": variant, "dim": dim, "epochs": epochs,
                             "clip_sha256": file_hash(C.ITEM_EMB) if variant == "B" else None}
                result_path = run_dir / "result.json"
                if result_path.exists():
                    previous = json.loads(result_path.read_text(encoding="utf-8"))
                    if args.resume and previous["signature"] == signature:
                        print(f"이미 완료: {run_dir.name}", flush=True)
                        reused_models += 1
                        continue
                    raise RuntimeError(f"기존 결과가 있습니다: {run_dir}. 같은 설정은 --resume, 새 실험은 --output을 사용하세요")
                run_dir.mkdir(exist_ok=True)
                print(f"\n=== {variant}: dim={dim}, epochs={epochs}, cpu, threads={args.threads} ===", flush=True)
                wall = execute([sys.executable, "-u", "-m", "ranking.two_tower", "--variant", variant,
                                "--split", "val", "--dim", str(dim), "--epochs", str(epochs),
                                "--device", "cpu", "--threads", str(args.threads), "--output-dir", str(run_dir)],
                               run_dir / "train.log")
                training = json.loads((run_dir / "training.json").read_text(encoding="utf-8"))
                recs = pd.read_parquet(run_dir / f"recs_tt{variant}_val.parquet")
                result = {"variant": variant, "dim": dim, "epochs": epochs, **evaluate(recs, "val", C.K),
                          "mean_train_sales": mean_sales(recs), "train_seconds": training["train_seconds"],
                          "wall_seconds": wall, "device": "cpu", "threads": args.threads, "signature": signature}
                result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                executed_models += 1
                save_table(output)
    summary = {"invocation_seconds": time.perf_counter() - invocation_start,
               "executed_models": executed_models, "reused_models": reused_models,
               "requested_variants": args.variants, "requested_dims": args.dims, "requested_epochs": args.epochs}
    (output / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"이번 실행 전체 시간: {summary['invocation_seconds']:.1f}s", flush=True)
    print(f"\n결과: {output / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
