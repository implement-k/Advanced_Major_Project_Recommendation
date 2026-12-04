"""Check aggregates against unchanged mentor output and compare paired seed results."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def fmt(values, digits):
    return f"{values.mean():.{digits}f} ({values.min():.{digits}f}~{values.max():.{digits}f})"


def read_results(tag, variant):
    result_dir = ROOT / "evidence" / tag
    conditions = json.loads((result_dir / "conditions.json").read_text())
    data = pd.read_csv(result_dir / "seed_metrics.csv", float_precision="round_trip")
    table = (ROOT / f"sweeps/{tag}/실험/결과_4주차_인기섞기_{variant}.md").read_text()
    assert len(data) == 12 and set(data.alpha) == {0, 0.5, 1, 2}
    assert data[["variant", "split", "epochs", "temp", "id_drop"]].drop_duplicates().to_records(index=False).tolist() == [
        (variant, "val", 10, 0.1, 0.5)
    ]
    suffix = [f"{colour}_matches" for colour in conditions["available_color_trials"]]
    columns = ["live_recall_at_12", "distinct_items", "top10_share"]
    for alpha, d in data.groupby("alpha", sort=True):
        assert list(d.seed) == [42, 43, 44]
        assert d["users_recommended"].eq(conditions["users_with_history"]).all()
        assert d["users_evaluated"].eq(conditions["all_validation_users"]).all()
        cells = [f"{alpha:g}"]
        cells += [fmt(d[c], n) for c, n in zip(columns, (4, 0, 2))]
        cells += [f"{d[c].mean():.1f}" for c in suffix]
        assert "| " + " | ".join(cells) + " |" in table
    baseline = conditions["official_popularity_baseline"]["recall_at_12"]
    assert f"| 인기순 (모두 같은 12개) | {baseline:.4f} |" in table
    for seed in (42, 43, 44):
        command = json.loads((result_dir / f"seed_{seed}.json").read_text())
        log = (result_dir / f"seed_{seed}.log").read_text()
        assert command["exit_code"] == 0 and command["config"]["seed"] == seed
        assert f"variant {variant}" in log
        assert sum(1 for line in log.splitlines() if line.startswith("epoch ")) == 10
    return data, conditions


def main():
    a, a_conditions = read_results("A_capture", "A")
    b, b_conditions = read_results("B_check", "B")
    assert a_conditions == b_conditions
    original_a = ROOT / "sweeps/A_original/실험/결과_4주차_인기섞기_A.md"
    captured_a = ROOT / "sweeps/A_capture/실험/결과_4주차_인기섞기_A.md"
    assert original_a.read_bytes() == captured_a.read_bytes()
    last = a.loc[a.seed.eq(44)].iloc[0]
    for name, column in (("ttA_val.pt", "model_sha256"), ("recs_ttA_val.parquet", "recommendations_sha256")):
        with (ROOT / "sweeps/A_original/artifacts" / name).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == last[column]
    print("Last-seed A model and recommendation hashes match.")
    table = pd.concat([a, b], ignore_index=True)
    baseline = a_conditions["official_popularity_baseline"]["recall_at_12"]
    for variant, v in table.groupby("variant"):
        r = v.pivot(index="seed", columns="alpha", values="live_recall_at_12")
        print(f"variant {variant} | baseline={baseline:.4f}")
        print("Recall by seed:")
        print(r.to_string())
        print("Recall difference vs alpha=0 (same seed):")
        print(r.sub(r[0], axis=0).to_string())
        print("Recall difference vs official popularity baseline:")
        print((r - baseline).to_string())
        print(v.pivot(index="seed", columns="alpha", values="distinct_items").to_string())
        print(v.groupby("alpha")[["live_recall_at_12", "distinct_items", "top10_share"]].agg(["mean", "min", "max"]).to_string())
    keep = ["variant", "split", "seed", "alpha", "epochs", "temp", "id_drop", "live_recall_at_12",
            "distinct_items", "top10_share", "black_matches", "white_matches", "users_recommended", "users_evaluated"]
    table.reindex(columns=keep).sort_values(["variant", "alpha", "seed"]).to_csv(
        ROOT / "evidence/seed_metrics.csv", index=False
    )
    print("PASS: 24 rows, all aggregates verified; A official output reproduced byte-for-byte.")


if __name__ == "__main__":
    main()
