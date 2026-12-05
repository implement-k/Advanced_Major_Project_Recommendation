"""현재 표본의 규모·구조·분할·정답 수를 재계산합니다. 원본 데이터는 변경하지 않습니다."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from common.split import fingerprint, load_transactions, split


def verify_clip():
    """로컬 캐시에 있는 CLIP으로 세 사진을 다시 인코딩합니다. 다운로드하지 않습니다."""
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    name = "openai/clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(name, local_files_only=True).eval()
    processor = CLIPProcessor.from_pretrained(name, local_files_only=True)
    items = pd.read_parquet(C.ITEMS).iloc[[0, 1000, 1999]]
    emb = pd.read_parquet(C.ITEM_EMB).set_index("item_id")
    images = [Image.open(C.ROOT / path).convert("RGB") for path in items.image_path]
    with torch.no_grad():
        out = model.get_image_features(**processor(images=images, return_tensors="pt"))
        out = out if hasattr(out, "shape") else out.pooler_output
        fresh = torch.nn.functional.normalize(out, dim=-1).numpy()
    stored = np.stack(emb.loc[items.item_id].img_emb)
    assert np.allclose(fresh, stored, atol=1e-5)
    result = {"sample_items": items.item_id.tolist(), "images": 3,
              "source": "local cached " + name,
              "cosine_similarity": np.sum(fresh * stored, axis=1).astype(float).tolist(),
              "max_absolute_error": float(np.abs(fresh - stored).max())}
    for image in images:
        image.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-clip", action="store_true", help="로컬 CLIP 캐시로 사진 3개도 재검증")
    args = parser.parse_args()
    tx = pd.read_csv(C.RAW_DIR / C.TX_FILE, dtype={"customer_id": str, "article_id": str})
    articles = pd.read_csv(C.RAW_DIR / C.ITEM_FILE, dtype={"article_id": str})
    items = pd.read_parquet(C.ITEMS)
    splits = {s: pd.read_parquet(C.PROC_DIR / f"{s}.parquet") for s in ("train", "val", "test")}
    rebuilt = split(load_transactions())[:3]
    for (name, stored), fresh in zip(splits.items(), rebuilt):
        pd.testing.assert_frame_equal(stored.reset_index(drop=True), fresh.reset_index(drop=True))
    meta = json.loads((C.PROC_DIR / "split_meta.json").read_text(encoding="utf-8"))
    assert fingerprint(*rebuilt) == meta["fingerprint"]
    for frame in splits.values():
        assert set(frame.item_id) <= set(items.item_id)
    emb = pd.read_parquet(C.ITEM_EMB)
    E = np.stack(emb.img_emb)
    assert set(emb.item_id) == set(items.item_id)
    assert E.shape == (len(items), C.EMB_DIM)
    assert np.isfinite(E).all()
    assert np.allclose(np.linalg.norm(E, axis=1), 1, atol=1e-3)
    sales = splits["train"].item_id.value_counts()
    counts = items.item_id.map(sales).fillna(0).astype(int)
    intervals = [(0, 0), (1, 9), (10, 49), (50, np.inf)]
    val = splits["val"]
    unique_truth = val.drop_duplicates(["user_id", "item_id"])
    truth_sales = unique_truth.item_id.map(sales).fillna(0)
    last = splits["train"].sort_values("ts").groupby("user_id").tail(5)
    repeat = unique_truth.merge(last[["user_id", "item_id"]].drop_duplicates(), on=["user_id", "item_id"])
    result = {
        "raw": {"transaction_rows": len(tx), "users": tx.customer_id.nunique(),
                "items": tx.article_id.nunique(), "article_rows": len(articles),
                "transaction_columns": tx.columns.tolist(), "article_columns": articles.columns.tolist(),
                "missing_transaction_values": tx.isna().sum().to_dict(),
                "article_missing_detail_desc": int(articles.detail_desc.isna().sum()),
                "groups": articles.product_group_name.value_counts().to_dict(),
                "product_types": articles.product_type_name.nunique(), "colors": articles.colour_group_name.nunique()},
        "processed_columns": {c: str(t) for c, t in items.dtypes.items()},
        "split_fingerprint": meta["version"] + "-" + meta["fingerprint"],
        "split_rebuild_matches": True,
        "splits": {name: {"rows": len(frame), "users": frame.user_id.nunique(),
                          "items": frame.item_id.nunique(), "start": str(frame.ts.min().date()),
                          "end": str(frame.ts.max().date()),
                          "unique_user_item_pairs": len(frame.drop_duplicates(["user_id", "item_id"]))}
                   for name, frame in splits.items()},
        "val_users_without_training": len(set(val.user_id) - set(splits["train"].user_id)),
        "train_rows_per_user_mean": len(splits["train"]) / splits["train"].user_id.nunique(),
        "train_rows_per_user_median": float(splits["train"].groupby("user_id").size().median()),
        "bucket_items": [int(counts.between(lo, hi).sum()) for lo, hi in intervals],
        "bucket_truth": [int(truth_sales.between(lo, hi).sum()) for lo, hi in intervals],
        "val_truth_repeated_in_last5": len(repeat),
        "images_exist": sum((C.ROOT / p).exists() for p in items.image_path),
        "embedding": {"shape": list(E.shape), "columns": emb.columns.tolist(),
                      "image_norm_min": float(np.linalg.norm(E, axis=1).min()),
                      "image_norm_max": float(np.linalg.norm(E, axis=1).max())},
    }
    out = C.ART_DIR / "week4_이어진" / "data_profile.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.verify_clip:
        (out.parent / "clip_check.json").write_text(
            json.dumps(verify_clip(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
