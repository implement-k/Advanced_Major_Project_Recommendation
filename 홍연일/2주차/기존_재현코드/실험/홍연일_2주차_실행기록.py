"""공유된 모델·추천 명령 실행 및 실제 출력 기록용 보조 도구."""
from __future__ import annotations

import hashlib
import importlib.metadata
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C
from common.interfaces import check_item_emb
from ranking.live import LiveRecommender


def run(command: list[str], log: Path) -> str:
    print("RUN", " ".join(command), flush=True)
    completed = subprocess.run(command, cwd=ROOT, env=os.environ.copy(),
                               text=True, capture_output=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(completed.stdout + completed.stderr, encoding="utf-8")
    print(completed.stdout, end="", flush=True)
    if completed.returncode:
        print(completed.stderr, file=sys.stderr, flush=True)
        raise RuntimeError(f"exit={completed.returncode}: {command}")
    return completed.stdout


def main() -> None:
    torch.set_num_threads(4)
    artifacts = C.ART_DIR
    labels = pd.read_csv(C.RAW_DIR / C.ITEM_FILE, dtype={C.ITEM_ID_COL: str})
    labels = labels.rename(columns={C.ITEM_ID_COL: "item_id"})
    items = pd.read_parquet(C.ITEMS)
    meta = items.merge(labels[["item_id", "prod_name", "product_type_name", "colour_group_name"]],
                       on="item_id", validate="one_to_one").set_index("item_id")
    onboarding = pd.read_parquet(artifacts / "onboarding_items.parquet")
    available = meta.loc[onboarding.item_id].sort_index()
    assert len(available) == 60 and available.index.is_unique

    cases = [
        {"name": "빨강 5개", "criterion": "color", "value": "Red",
         "picked": available.index[available.colour_group_name.eq("Red")].tolist()[:5]},
        {"name": "상의 카테고리 5개", "criterion": "category", "value": "Garment Upper body",
         "picked": available.index[available.category.eq("Garment Upper body")].tolist()[:5]},
        {"name": "하의 카테고리 5개", "criterion": "category", "value": "Garment Lower body",
         "picked": available.index[available.category.eq("Garment Lower body")].tolist()[:5]},
        {"name": "신발 카테고리 5개", "criterion": "category", "value": "Shoes",
         "picked": available.index[available.category.eq("Shoes")].tolist()[:5]},
    ]
    mixed, used_colors = [], set()
    for category in ["Garment Upper body", "Garment Lower body", "Shoes", "Accessories", "Underwear"]:
        candidates = available[available.category.eq(category)
                               & ~available.colour_group_name.isin(used_colors)]
        iid = candidates.index[0]
        mixed.append(iid)
        used_colors.add(str(meta.loc[iid, "colour_group_name"]))
    cases.append({"name": "색·카테고리 혼합 5개", "criterion": "mixed", "value": None, "picked": mixed})
    assert all(len(c["picked"]) == len(set(c["picked"])) == 5 for c in cases)
    (artifacts / "scenarios.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")

    embeddings = pd.read_parquet(C.ITEM_EMB)
    check_item_emb(embeddings)
    assert set(embeddings.item_id) == set(meta.index)
    for field in ["img_emb", "txt_emb"]:
        vectors = np.stack(embeddings[field])
        assert vectors.shape == (len(meta), 512) and np.isfinite(vectors).all()
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)

    environment = {
        "python": sys.version.split()[0],
        "packages": {name: importlib.metadata.version(name) for name in
                     ["torch", "transformers", "numpy", "pandas", "pyarrow", "pillow"]},
        "model": "openai/clip-vit-base-patch32", "encoder": "real CLIP, not FakeEncoder",
        "embedding_rows": len(embeddings), "embedding_dim": 512,
        "image_missing": int((~embeddings.has_image).sum()),
        "split": json.loads((C.PROC_DIR / "split_meta.json").read_text()),
        "conditions": {"hist": 20, "dim": 64, "epochs": 5, "batch": 512,
                       "lr": 0.003, "temp": 0.05, "logq": True, "threads": 4,
                       "seeds": [42, 43, 44], "team_final_settings_received": False},
        "sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in [ROOT / "ranking/two_tower.py", ROOT / "ranking/live.py",
                                ROOT / "search/clip_embed.py", C.ITEM_EMB]},
    }
    ref = ROOT / "hf-cache/hub/models--openai--clip-vit-base-patch32/refs/main"
    if ref.exists():
        environment["clip_revision"] = ref.read_text().strip()
    (artifacts / "environment.json").write_text(json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8")

    rows, details, recommendations = [], [], {}
    for seed in [42, 43, 44]:
        output = artifacts if seed == 42 else artifacts / f"seed_{seed}"
        output.mkdir(parents=True, exist_ok=True)
        args = ["--variant", "B", "--split", "test", "--device", "cpu", "--threads", "4",
                "--output-dir", str(output)]
        if seed == 42:
            command = [sys.executable, "-u", "-m", "ranking.two_tower", *args]
        else:
            override = f"import config as C; C.SEED={seed}; from ranking.two_tower import main; main()"
            command = [sys.executable, "-u", "-c", override, *args]
        run(command, artifacts / f"train_B_seed{seed}.log")
        metadata = json.loads((output / "training.json").read_text())
        assert metadata["seed"] == seed and metadata["variant"] == "B"
        assert metadata["hist_len"] == 20 and metadata["logq_enabled"]
        (artifacts / f"training_B_seed{seed}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        previous = C.ART_DIR
        C.ART_DIR = output
        try:
            recommender = LiveRecommender("B")
        finally:
            C.ART_DIR = previous
        recommendations[seed] = []
        for number, case in enumerate(cases, 1):
            predicted = recommender.recommend_from_items(case["picked"], k=12)
            if seed == 42:
                command = [sys.executable, "-u", "-m", "ranking.live", "--variant", "B",
                           "--items", *case["picked"]]
                stdout = run(command, artifacts / f"live_case_{number}_seed42.log")
                cli = [line.split()[1] for line in stdout.splitlines()
                       if len(line.split()) == 2 and line.split()[0].isdigit()]
                assert cli == predicted, (case["name"], cli, predicted)
            chosen = meta.loc[predicted]
            excluded = len(set(predicted) & set(case["picked"]))
            category_counts = chosen.category.value_counts().to_dict()
            assert len(predicted) == len(set(predicted)) == 12 and excluded == 0
            assert max(category_counts.values()) <= 4
            if case["criterion"] == "color":
                match = int(chosen.colour_group_name.eq(case["value"]).sum())
            elif case["criterion"] == "category":
                match = int(chosen.category.eq(case["value"]).sum())
            else:
                match = None
            overlap = 12 if seed == 42 else len(set(predicted) & set(recommendations[42][number-1]))
            rows.append({"seed": seed, "case": number, "scenario": case["name"],
                         "recommended": len(predicted), "selected_overlap": excluded,
                         "category_count": len(category_counts), "max_per_category": max(category_counts.values()),
                         "color_count": int(chosen.colour_group_name.nunique()),
                         "input_attribute_match": match, "overlap_with_seed42": overlap,
                         "category_distribution": category_counts})
            recommendations[seed].append(predicted)
            for source, ids in [("picked", case["picked"]), ("recommended", predicted)]:
                for rank, iid in enumerate(ids, 1):
                    item = meta.loc[iid]
                    details.append({"seed": seed, "case": number, "scenario": case["name"],
                                    "source": source, "rank": rank, "item_id": iid,
                                    "color": str(item.colour_group_name), "type": str(item.product_type_name),
                                    "category": str(item.category), "image_path": str(item.image_path)})
            print("CASE", seed, number, rows[-1], flush=True)

    pairwise = [{"first": i+1, "second": j+1,
                 "common": len(set(recommendations[42][i]) & set(recommendations[42][j]))}
                for i, j in itertools.combinations(range(5), 2)]
    payload = {"scenarios": cases, "results": rows, "recommendations": recommendations,
               "pairwise_seed42": pairwise,
               "unique_recommendations_seed42": len(set(sum(recommendations[42], [])))}
    (artifacts / "scenario_results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(rows).drop(columns="category_distribution").to_csv(artifacts / "scenario_summary.csv", index=False)
    pd.DataFrame(details).to_csv(artifacts / "recommendation_details.csv", index=False)

    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 10)
    titlefont = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 13)
    short = {"Garment Upper body": "UPPER", "Garment Lower body": "LOWER", "Shoes": "SHOES",
             "Accessories": "ACC", "Underwear": "UNDER"}
    sheet = Image.new("RGB", (17*100, 5*132), "white")
    draw = ImageDraw.Draw(sheet)
    for i, case in enumerate(cases):
        ids = case["picked"] + recommendations[42][i]
        draw.text((5, i*132), f"Case {i+1}: 5 picked | 12 recommended", font=titlefont, fill="black")
        for j, iid in enumerate(ids):
            item = meta.loc[iid];x=j*100+4;y=i*132+20
            with Image.open(ROOT / item.image_path) as original:
                sheet.paste(original.convert("RGB").resize((64,64)), (x,y))
            draw.text((x,y+66), iid, font=font, fill="black")
            draw.text((x,y+78), str(item.colour_group_name), font=font, fill="black")
            draw.text((x,y+90), short.get(item.category,str(item.category)), font=font, fill="black")
        draw.line([(500,i*132+18),(500,(i+1)*132-4)],fill="red",width=2)
    sheet.save(artifacts / "scenario_grid_seed42.png")
    print("COMPLETE", str(artifacts / "scenario_results.json"), flush=True)


if __name__ == "__main__":
    main()
