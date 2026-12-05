"""[4주차 · 이어진] 적은 판매 묶음별 A·B 비교의 흔들림을 부트스트랩으로 잽니다.

    python 실험/이어진_4주차_부트스트랩.py

4주차_적은판매.py와 같은 조건(학습 10회, 온도 0.10, 번호 가림 0.5, 시드 42·43·44)으로 A·B를 학습하고,
묶음별로 '추천 12개 안에 들어간 정답의 비율'을 사용자 단위로 다시 뽑아(2,000번, 시드 42) 95% 구간을 냅니다.
같은 사용자끼리 비교한 B−A 차이의 95% 구간도 냅니다. (세 시드 평균을 한 사용자의 값으로 씀)

함께 내는 것: 추천 12개 중 각 묶음 상품이 차지하는 비율 — 모델이 판매 적은 상품을 아예 추천하는지 확인용.
결과: 묶음별 표, 부트스트랩 구간, 상세 적중 수를 실험/결과_4주차_*.md에 저장합니다.
모델·추천·사용자별 적중 수·JSON 집계는 artifacts/week4_이어진/ 아래 시드별로 보존합니다.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from w3 import C, LiveRecommender, SEEDS, fmt, history_for, save, truth
from common.baseline import popular_items

_spec = importlib.util.spec_from_file_location("lowsales", Path(__file__).with_name("4주차_적은판매.py"))
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)
BUCKETS, bucket_of, live_recs = L.BUCKETS, L.bucket_of, L.live_recs
NAMES = [b[0] for b in BUCKETS]


def per_user(recs, gt, sales, users):
    """사용자 × 묶음 (맞힌 정답 수, 정답 수) 배열."""
    hit = np.zeros((len(users), len(NAMES)))
    tot = np.zeros((len(users), len(NAMES)))
    for r, u in enumerate(users):
        rs = recs.get(u, set())
        for i in gt[u]:
            b = NAMES.index(bucket_of(int(sales.get(i, 0))))
            tot[r, b] += 1
            hit[r, b] += i in rs
    return hit, tot


def rec_share(recs, sales):
    """추천된 상품(중복 포함) 중 각 묶음 상품의 비율."""
    c = np.zeros(len(NAMES))
    for items in recs.values():
        for i in items:
            c[NAMES.index(bucket_of(int(sales.get(i, 0))))] += 1
    return c / c.sum()


def ci(point, samples):
    """점추정치는 원래 표본에서, 구간만 부트스트랩 표본에서 계산합니다."""
    return f"{point:.4f} [{np.percentile(samples, 2.5):.4f}~{np.percentile(samples, 97.5):.4f}]"


def train_isolated(variant, seed, args, directory):
    """원래 artifacts 모델을 덮어쓰지 않고 시드별 모델과 학습 로그를 보존합니다."""
    directory.mkdir(parents=True, exist_ok=True)
    run_config = {"variant": variant, "seed": seed, "epochs": args.epochs,
                  "temperature": args.temp, "id_drop": args.id_drop,
                  "split_fingerprint": json.loads((C.PROC_DIR / "split_meta.json").read_text(encoding="utf-8"))["fingerprint"]}
    manifest = directory / "run_config.json"
    if args.reuse_trained:
        if not manifest.exists() or json.loads(manifest.read_text(encoding="utf-8")) != run_config:
            raise ValueError(f"재사용할 모델의 학습 설정이 다르거나 기록이 없습니다: {directory}")
        for file in (f"tt{variant}_val.pt", f"recs_tt{variant}_val.parquet"):
            if not (directory / file).exists():
                raise FileNotFoundError(directory / file)
        return
    argv = ["ranking.two_tower", "--variant", variant, "--split", "val",
            "--temp", str(args.temp), "--epochs", str(args.epochs), "--id-drop", str(args.id_drop)]
    code = ("import sys,runpy,config; from pathlib import Path; "
            f"config.SEED={seed}; config.ART_DIR=Path({str(directory)!r}); "
            f"sys.argv={argv!r}; runpy.run_module('ranking.two_tower',run_name='__main__')")
    with (directory / "train.log").open("w", encoding="utf-8") as log:
        subprocess.run([sys.executable, "-u", "-c", code], cwd=C.ROOT,
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"),
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    manifest.write_text(json.dumps(run_config, ensure_ascii=False, indent=2), encoding="utf-8")


def overall(hit, tot):
    h, t = hit.sum(1), tot.sum(1)
    return {"micro_recall": float(h.sum() / t.sum()),
            "macro_recall": float(np.mean(h / t)),
            "total_hits": float(h.sum())}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--id-drop", type=float, default=0.5)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--artifact-dir", type=Path, default=C.ART_DIR / "week4_이어진")
    ap.add_argument("--reuse-trained", action="store_true", help="기록된 학습 설정이 같은 시드별 모델로 재집계")
    a = ap.parse_args()
    if a.n_boot < 1 or a.epochs < 1:
        ap.error("n-boot와 epochs는 1 이상이어야 합니다")
    started = time.perf_counter()
    a.artifact_dir = a.artifact_dir.resolve()
    a.artifact_dir.mkdir(parents=True, exist_ok=True)
    gt = truth("val")
    users = sorted(gt)
    sales = history_for("val")["item_id"].value_counts()
    item_share = np.zeros(len(NAMES))  # 전체 상품 2,000개 중 묶음 비율 (기준선)
    for i in pd.read_parquet(C.ITEMS)["item_id"]:
        item_share[NAMES.index(bucket_of(int(sales.get(i, 0))))] += 1
    item_share /= item_share.sum()

    H, T, S = {}, {}, {}
    records = []
    for v in "AB":
        for s in SEEDS:
            print(f"  variant={v} seed={s} {'저장 모델 집계' if a.reuse_trained else '학습 중'}...", flush=True)
            directory = a.artifact_dir / f"{v}_seed{s}"
            train_isolated(v, s, a, directory)
            r = pd.read_parquet(directory / f"recs_tt{v}_val.parquet")
            r = r[r["rank"] <= C.K].groupby("user_id")["item_id"].agg(set).to_dict()
            lv = live_recs(LiveRecommender(v, "val", path=directory / f"tt{v}_val.pt"))
            for k, recs in (("일반", r), ("실사용", lv)):
                h, t = per_user(recs, gt, sales, users)
                H.setdefault((v, k), []).append(h)
                T[(v, k)] = t
                S.setdefault((v, k), []).append(rec_share(recs, sales))
                records.append({"variant": v, "seed": s, "condition": k,
                                "hits": h.sum(0).astype(int).tolist(),
                                "totals": t.sum(0).astype(int).tolist(),
                                "bucket_recall": (h.sum(0) / t.sum(0)).tolist(),
                                "recommendation_share": S[(v, k)][-1].tolist(),
                                "users_with_recs": len(recs), **overall(h, t)})
                np.savez_compressed(directory / f"{'normal' if k == '일반' else 'live'}_counts.npz", hits=h, totals=t)
            print(f"  variant={v} seed={s} 완료 ({time.perf_counter() - started:.1f}초 경과)", flush=True)

    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(users), size=(a.n_boot, len(users)))
    tot = T[("A", "일반")]
    lines = [f"### 묶음별 비율과 95% 부트스트랩 구간 (사용자 {a.n_boot:,}번 재추출, 세 시드 평균)", "",
             "| 묶음 | 정답 수 | 정답 가진 사용자 | 조건 | A | B | B−A (같은 사용자) |", "|---|---|---|---|---|---|---|"]
    for b, name in enumerate(NAMES):
        for k in ("일반", "실사용"):
            hA = np.mean(H[("A", k)], 0)[:, b]
            hB = np.mean(H[("B", k)], 0)[:, b]
            t = tot[:, b]
            den = t[idx].sum(1)
            valid = den > 0
            bA, bB = hA[idx].sum(1)[valid] / den[valid], hB[idx].sum(1)[valid] / den[valid]
            pA, pB = hA.sum() / t.sum(), hB.sum() / t.sum()
            lines.append(f"| {name} | {int(t.sum()):,} | {int((t > 0).sum()):,} | {k} | {ci(pA, bA)} | {ci(pB, bB)} | {ci(pB - pA, bB - bA)} |")

    lines += ["", "### 추천 12개 중 각 묶음 상품이 차지하는 비율 (세 시드 평균)", "",
              "| 묶음 | 전체 상품 중 비율 | A 일반 | B 일반 | A 실사용 | B 실사용 |", "|---|---|---|---|---|---|"]
    for b, name in enumerate(NAMES):
        cells = [f"{np.mean(S[(v, k)], 0)[b]:.3f}" for k in ("일반", "실사용") for v in "AB"]
        lines.append(f"| {name} | {item_share[b]:.3f} | " + " | ".join(cells) + " |")
    note = (f"val, 학습 {a.epochs}회, 온도 {a.temp}, 번호 가림 {a.id_drop}, 시드 {SEEDS}. 부트스트랩 {a.n_boot}번(시드 42).\n"
            "점추정치 = 원래 표본의 적중 수 / 정답 수. 구간 = 2.5~97.5 백분위. B−A 구간이 0을 포함하면 '차이를 확인하지 못함'.\n"
            "세 학습 시드를 평균한 뒤 사용자만 재추출했으므로 구간은 학습 시드의 불확실성 전체를 포함하지 않습니다.\n"
            "학습 판매 0건은 이 표본의 학습 기간에서 관측되지 않았다는 뜻이며 실제 신상품 출시를 뜻하지 않습니다.")
    save("결과_4주차_적은판매_부트스트랩.md", "\n".join(lines) + "\n\n" + note)

    mentor = ["| 정답 상품의 학습 판매 수 | 정답 수 | A 일반 | B 일반 | A 실사용 | B 실사용 |", "|---|---|---|---|---|---|"]
    for b, name in enumerate(NAMES):
        cells = [fmt([r["bucket_recall"][b] for r in records if r["variant"] == v and r["condition"] == k])
                 for k in ("일반", "실사용") for v in "AB"]
        mentor.append(f"| {name} | {int(tot[:, b].sum()):,} | " + " | ".join(cells) + " |")
    save("결과_4주차_적은판매.md", "\n".join(mentor) + "\n\n" +
         f"멘토 스크립트와 같은 학습·추천·집계 함수를 사용. 시드 {SEEDS} 평균 (최소~최대). "
         f"val, 학습 {a.epochs}회, 온도 {a.temp}, 번호 가림 {a.id_drop}.")

    baseline_items = set(popular_items(history_for("val"), n=C.K))
    baseline = {u: baseline_items for u in users}
    bh, bt = per_user(baseline, gt, sales, users)
    extra = ["### 시드별 실제 적중 개수", "", "| 모델 | 시드 | 조건 | 0건 | 1~9건 | 10~49건 | 50건 이상 | 사용자 평균 Recall@12 | 전체 정답 기준 비율 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in records:
        extra.append(f"| {r['variant']} | {r['seed']} | {r['condition']} | " + " | ".join(map(str, r["hits"])) +
                     f" | {r['macro_recall']:.6f} | {r['micro_recall']:.6f} |")
    extra += ["", "### 인기순 기준선", "",
              f"최근 학습 7일 인기 12개. 묶음별 적중 수: {bh.sum(0).astype(int).tolist()}.",
              f"묶음별 적중 비율: {(bh.sum(0) / bt.sum(0)).tolist()}.",
              f"사용자 평균 Recall@12: {overall(bh, bt)['macro_recall']:.6f}.", "",
              "### 사용자 평균 Recall@12 차이의 95% 구간", "",
              "| 조건 | A | B | B−A | A−인기순 | B−인기순 |", "|---|---|---|---|---|---|"]
    pop_user = bh.sum(1) / bt.sum(1)
    for k in ("일반", "실사용"):
        ua = np.mean(H[("A", k)], 0).sum(1) / tot.sum(1)
        ub = np.mean(H[("B", k)], 0).sum(1) / tot.sum(1)
        samples = [x[idx].mean(1) for x in (ua, ub, ub - ua, ua - pop_user, ub - pop_user)]
        points = [x.mean() for x in (ua, ub, ub - ua, ua - pop_user, ub - pop_user)]
        extra.append(f"| {k} | " + " | ".join(ci(p, x) for p, x in zip(points, samples)) + " |")
    save("결과_4주차_이어진_상세.md", "\n".join(extra) + "\n\n" + note)
    meta = json.loads((C.PROC_DIR / "split_meta.json").read_text(encoding="utf-8"))
    summary = {"split": meta, "settings": {"epochs": a.epochs, "temperature": a.temp,
               "id_drop": a.id_drop, "seeds": SEEDS, "bootstrap_samples": a.n_boot,
               "bootstrap_seed": 42}, "buckets": NAMES, "records": records,
               "baseline": {**overall(bh, bt), "hits": bh.sum(0).astype(int).tolist()},
               "elapsed_seconds": time.perf_counter() - started}
    (a.artifact_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"상세 데이터: {a.artifact_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
