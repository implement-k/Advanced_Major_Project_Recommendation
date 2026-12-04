"""Cross-check the official sweep and summarize the three-epoch grid."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
GRID = ROOT / "grid"
METRICS = ["recall@12", "ndcg@12", "coverage", "mean_sales", "live_recall@12",
           "distinct_items", "top10_share"]
PRECISION = [4, 4, 3, 1, 4, 0, 2]
LIVE = "live_recall@12"


def fmt(column, precision):
    values = np.asarray(column, float)
    return f"{values.mean():.{precision}f} ({values.min():.{precision}f}~{values.max():.{precision}f})"


def main():
    by_epoch = []
    for epochs in (3, 5, 10):
        results = pd.read_csv(EVIDENCE / f"B{epochs}/seed_metrics.csv", float_precision="round_trip")
        table = (GRID / f"B{epochs}/실험/결과_3주차_temp_B.md").read_text()
        assert len(results) == 9
        for temp, rows in results.groupby("temp"):
            assert rows.seed.tolist() == [42, 43, 44]
            assert len(rows) == 3 and rows.epochs.eq(epochs).all()
            assert rows.variant.eq("B").all() and rows.id_drop.eq(0.5).all()
            cells = " | ".join(fmt(rows[m], d) for m, d in zip(METRICS, PRECISION))
            assert f"| {temp} | {cells} |" in table
        by_epoch.append(results)
    all_runs = pd.concat(by_epoch, ignore_index=True)
    assert len(all_runs) == 27
    assert not all_runs.duplicated(["epochs", "temp", "seed"]).any()
    assert np.isfinite(all_runs[METRICS].to_numpy()).all()
    official = (GRID / "B5_original/실험/결과_3주차_temp_B.md").read_bytes()
    audit = (GRID / "B5/실험/결과_3주차_temp_B.md").read_bytes()
    assert official == audit
    all_runs.to_csv(EVIDENCE / "seed_metrics.csv", index=False)

    grouped = all_runs.groupby(["epochs", "temp"], sort=True)
    stats = grouped[METRICS].agg(["mean", "min", "max"])
    stats.columns = [f"{metric}_{stat}" for metric, stat in stats.columns]
    leader = stats.loc[stats[f"{LIVE}_mean"].idxmax()]
    shortlist = stats[
        stats[f"{LIVE}_min"].le(leader[f"{LIVE}_max"])
        & stats[f"{LIVE}_max"].ge(leader[f"{LIVE}_min"])
    ]
    ranked = shortlist.reset_index().sort_values(
        ["distinct_items_mean", "top10_share_mean", "epochs", "temp"],
        ascending=[False, True, True, True],
    )
    selected = ranked.iloc[0]
    stats.to_csv(EVIDENCE / "joint_grid.csv")
    ranked.to_csv(EVIDENCE / "joint_shortlist.csv", index=False)
    table = [
        "| 학습 횟수 | 온도 | 일반 Recall@12 | NDCG@12 | Coverage | 평균 판매 수 | 실사용 Recall@12 | 서로 다른 상품 | 상위 10개 비율 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (epochs, temp), rows in grouped:
        cells = " | ".join(fmt(rows[m], d) for m, d in zip(METRICS, PRECISION))
        table.append(f"| {epochs} | {temp:.2f} | {cells} |")
    (EVIDENCE / "joint_grid.md").write_text("\n".join(table) + "\n")
    epoch_slice = all_runs[all_runs.temp.eq(0.05)]
    assert len(epoch_slice) == 9
    epoch_table = [table[0], table[1], *(row for row in table[2:] if " | 0.05 | " in row)]
    (EVIDENCE / "epochs_at_default_temp.md").write_text("\n".join(epoch_table) + "\n")
    result = {
        "official_and_audit_table_identical": True,
        "distinct_grid_runs": len(all_runs),
        "live_recall_leader": {"epochs": int(leader.name[0]), "temp": float(leader.name[1])},
        "selected": {"epochs": int(selected.epochs), "temp": float(selected.temp)},
        "shortlist": [[int(row.epochs), float(row.temp)] for row in ranked.itertuples()],
        "selected_stats": selected.to_dict(),
    }
    (EVIDENCE / "joint_decision.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
