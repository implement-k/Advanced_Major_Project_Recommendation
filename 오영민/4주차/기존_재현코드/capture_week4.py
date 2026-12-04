"""Capture seed-level results while running the unchanged Week 4 mentor script."""
import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mentor_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    project, output = args.project.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = project / "실험/4주차_인기섞기.py"
    source_digest = sha256(source)
    sys.path[:0] = [str(source.parent), str(project)]
    spec = importlib.util.spec_from_file_location("mentor_week4", source)
    mentor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mentor)
    import w3

    items, colours = mentor.labels()
    onboarding = mentor.onboarding()
    picks = {colour: [i for i in onboarding if colours[i] == colour][:5] for colour in ("black", "white")}
    picks = {colour: selected for colour, selected in picks.items() if len(selected) == 5}
    gt = mentor.truth("val")
    e_users = set(gt) & set(mentor.history_for("val")["user_id"])
    original_train = mentor.train
    original_variety = mentor.variety
    original_live = mentor.live_recall
    original_evaluate = mentor.evaluate
    run_subprocess = subprocess.run
    records = []
    state = {}
    baseline = {}

    def capture_train(variant, split, seed, **settings):
        state.clear()
        state.update(variant=variant, split=split, seed=seed, **settings)
        stem = output / f"seed_{seed}"

        def capture_child(argv, **kwargs):
            assert kwargs["stdout"] == subprocess.DEVNULL
            command = dict(argv=argv, config=state.copy(), cwd=str(kwargs["cwd"]))
            try:
                with stem.with_suffix(".log").open("w", encoding="utf-8") as log:
                    result = run_subprocess(argv, **{**kwargs, "stdout": log, "stderr": subprocess.STDOUT})
                command["exit_code"] = result.returncode
                return result
            except subprocess.CalledProcessError as exc:
                command["exit_code"] = exc.returncode
                raise
            finally:
                stem.with_suffix(".json").write_text(json.dumps(command, indent=2) + "\n", encoding="utf-8")

        with patch.object(w3.subprocess, "run", side_effect=capture_child):
            original_train(variant, split, seed, **settings)
        model = mentor.C.ART_DIR / f"tt{variant}_{split}.pt"
        recommendations = mentor.C.ART_DIR / f"recs_tt{variant}_{split}.parquet"
        recs = pd.read_parquet(recommendations)
        assert set(recs["user_id"]) == set(gt)
        assert len(recs) == len(gt) * mentor.C.K
        assert not recs.duplicated(["user_id", "item_id"]).any()
        state["model_sha256"] = sha256(model)
        state["recommendations_sha256"] = sha256(recommendations)

    def capture_variety(rec, pop, alpha):
        distinct, top = original_variety(rec, pop, alpha)
        state.update(alpha=alpha, distinct_items=distinct, top10_share=top)
        return distinct, top

    def capture_evaluate(recs, **kwargs):
        result = original_evaluate(recs, **kwargs)
        users = set(recs["user_id"])
        assert len(recs) == len(users) * mentor.C.K
        assert not recs.duplicated(["user_id", "item_id"]).any()
        assert recs.groupby("user_id")["rank"].agg(set).map(lambda r: r == set(range(1, mentor.C.K + 1))).all()
        if users == set(gt):
            baseline.update(recall_at_12=float(result["recall@12"]), users=len(users))
        else:
            assert users == e_users
        return result

    def capture_live(rec, pop, alpha, split="val"):
        assert state["alpha"] == alpha and split == "val"
        recall = original_live(rec, pop, alpha, split)
        metrics = {f"{colour}_matches": sum(colours[i] == colour for i in mentor.recommend(rec, selected, pop, alpha))
                   for colour, selected in picks.items()}
        records.append({**state, **metrics, "live_recall_at_12": recall,
                        "users_recommended": len(e_users), "users_evaluated": len(gt)})
        pd.DataFrame(records).to_csv(output / "seed_metrics.csv", index=False)
        return recall

    mentor.train = capture_train
    mentor.variety = capture_variety
    mentor.live_recall = capture_live
    mentor.evaluate = capture_evaluate
    sys.argv = [str(source), *args.mentor_args]
    mentor.main()
    assert sha256(source) == source_digest
    assert baseline
    result = pd.DataFrame(records)
    assert len(result) == len(w3.SEEDS) * result.alpha.nunique()
    assert set(result.seed) == set(w3.SEEDS)
    assert not result.duplicated(["seed", "alpha"]).any()
    assert np.isfinite(result[["live_recall_at_12", "distinct_items", "top10_share"]]).all().all()
    (output / "conditions.json").write_text(json.dumps({
        "official_popularity_baseline": baseline,
        "users_with_history": len(e_users),
        "all_validation_users": len(gt),
        "onboarding_count": len(onboarding),
        "available_color_trials": list(picks),
        "onboarding_sha256": sha256(mentor.C.ART_DIR / "onboarding_items.parquet"),
        "mentor_source_sha256": source_digest,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
