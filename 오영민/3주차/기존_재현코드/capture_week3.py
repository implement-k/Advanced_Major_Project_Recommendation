"""Run an unchanged Week 3 comparison and capture its per-seed evidence."""
import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch


def digest(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("comparison_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    project = args.project.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = project / "실험/3주차_설정비교.py"
    original_source_hash = digest(source)
    os.chdir(project)
    sys.path.insert(0, str(project))
    sys.path.insert(0, str(source.parent))
    import pandas as pd
    import w3

    spec = importlib.util.spec_from_file_location("mentor_compare", source)
    mentor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mentor)
    original_train = mentor.train
    original_evaluate = mentor.evaluate
    original_variety = mentor.variety
    original_live_recall = w3.live_recall
    subprocess_run = subprocess.run
    records = []
    state = {}
    sales = w3.history_for("val")["item_id"].value_counts()

    def capture_train(variant, split, seed, **settings):
        state.clear()
        state.update(variant=variant, split=split, seed=seed, **settings)
        key = f"{variant}_t{settings['temp']:.2f}_e{settings['epochs']}_s{seed}"
        run = output / key
        run.mkdir(exist_ok=False)
        state["run"] = key

        def preserve_output(argv, **kwargs):
            assert kwargs.get("stdout") == subprocess.DEVNULL
            with (run / "train.log").open("w", encoding="utf-8") as log:
                result = subprocess_run(argv, **{**kwargs, "stdout": log, "stderr": subprocess.STDOUT})
            (run / "command.json").write_text(
                json.dumps({"argv": argv, "cwd": str(project), "exit_code": result.returncode,
                            "settings": state}, ensure_ascii=False, indent=2) + "\n"
            )
            return result

        with patch.object(w3.subprocess, "run", side_effect=preserve_output):
            original_train(variant, split, seed, **settings)
        for stem, suffix in (("tt", "pt"), ("recs_tt", "parquet")):
            file = w3.C.ART_DIR / f"{stem}{variant}_{split}.{suffix}"
            shutil.copy2(file, run / file.name)
            state[f"{stem}_sha256"] = digest(file)
        recs = pd.read_parquet(run / f"recs_tt{variant}_{split}.parquet")
        assert len(recs) == len(w3.truth(split)) * w3.C.K
        expected_ranks = set(range(1, w3.C.K + 1))
        assert recs.groupby("user_id")["rank"].agg(set).map(lambda ranks: ranks == expected_ranks).all()
        assert not recs.duplicated(["user_id", "item_id"]).any()
        state["mean_sales"] = float(recs["item_id"].map(sales).fillna(0).mean())
        state["recommendation_rows"] = len(recs)

    def capture_evaluate(*a, **kw):
        metrics = original_evaluate(*a, **kw)
        assert metrics["users_missing"] == 0
        state.update({k: float(metrics[k]) for k in ("recall@12", "ndcg@12", "coverage")})
        return metrics

    def capture_variety(*a, **kw):
        distinct, top10 = original_variety(*a, **kw)
        state.update(distinct_items=int(distinct), top10_share=float(top10))
        return distinct, top10

    def capture_live(*a, **kw):
        recall = original_live_recall(*a, **kw)
        state["live_recall@12"] = float(recall)
        records.append(dict(state))
        pd.DataFrame(records).to_csv(output / "seed_metrics.csv", index=False)
        return recall

    mentor.train = capture_train
    mentor.evaluate = capture_evaluate
    mentor.variety = capture_variety
    w3.live_recall = capture_live
    sys.argv = [str(source), *args.comparison_args]
    with (output / "mentor_stdout.log").open("w", encoding="utf-8", buffering=1) as log:
        with contextlib.redirect_stdout(log):
            mentor.main()
    assert digest(source) == original_source_hash
    assert len(records) == 9, len(records)
    (output / "source_sha256.txt").write_text(original_source_hash + "\n")
    print(f"Completed {len(records)} runs in {output}", flush=True)


if __name__ == "__main__":
    main()
