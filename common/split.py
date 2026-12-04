"""공통 데이터 분할 — 세 팀이 각자 실행해도 결과가 똑같습니다.

    python -m common.split

결과: data/processed/{items,train,val,test}.parquet + split_meta.json
마지막에 출력되는 지문(fingerprint)을 세 팀이 비교해 같은 분할인지 확인합니다.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402


def load_transactions() -> pd.DataFrame:
    path = C.RAW_DIR / C.TX_FILE
    df = pd.read_csv(path, usecols=list(C.TX_COLS), dtype={"customer_id": str, "article_id": str})
    df = df.rename(columns=C.TX_COLS)
    df["ts"] = pd.to_datetime(df["ts"])
    return df


def load_items() -> pd.DataFrame:
    df = pd.read_csv(C.RAW_DIR / C.ITEM_FILE, dtype={C.ITEM_ID_COL: str})
    df = df.rename(columns={C.ITEM_ID_COL: "item_id"})
    text = df[C.ITEM_TEXT_COLS].fillna("").astype(str).agg(". ".join, axis=1)
    out = pd.DataFrame({
        "item_id": df["item_id"],
        "text": text.str.slice(0, 300),
        "category": df[C.ITEM_CATEGORY_COL].fillna("unknown").astype(str),
    })
    out["image_path"] = [str(C.image_path(i).relative_to(C.ROOT)) for i in out["item_id"]]
    out["has_image"] = [C.image_path(i).exists() for i in out["item_id"]]
    return out


def split(tx: pd.DataFrame):
    end = tx["ts"].max().normalize()
    start = end - pd.Timedelta(weeks=C.LAST_WEEKS) + pd.Timedelta(days=1)
    tx = tx[tx["ts"] >= start]

    # 사용자 표본: 정렬된 ID 목록에서 고정 시드로 뽑으므로 누가 돌려도 같음
    if C.SAMPLE_USERS:
        users = np.sort(tx["user_id"].unique())
        rng = np.random.default_rng(C.SEED)
        n = min(C.SAMPLE_USERS, len(users))
        keep = set(rng.choice(users, size=n, replace=False))
        tx = tx[tx["user_id"].isin(keep)]

    test_start = end - pd.Timedelta(days=C.TEST_DAYS - 1)
    val_start = test_start - pd.Timedelta(days=C.VAL_DAYS)
    tx = tx.sort_values(["ts", "user_id", "item_id"]).reset_index(drop=True)
    train = tx[tx["ts"] < val_start]
    val = tx[(tx["ts"] >= val_start) & (tx["ts"] < test_start)]
    test = tx[tx["ts"] >= test_start]
    return train, val, test, {"start": start, "val_start": val_start, "test_start": test_start, "end": end}


def fingerprint(*dfs) -> str:
    h = hashlib.md5()
    for df in dfs:
        h.update(pd.util.hash_pandas_object(df[["user_id", "item_id"]], index=False).values.tobytes())
    return h.hexdigest()[:10]


def main():
    C.PROC_DIR.mkdir(parents=True, exist_ok=True)
    tx = load_transactions()
    train, val, test, dates = split(tx)

    items = load_items()
    used = set(train["item_id"]) | set(val["item_id"]) | set(test["item_id"])
    items = items[items["item_id"].isin(used)].sort_values("item_id").reset_index(drop=True)

    items.to_parquet(C.ITEMS, index=False)
    train.to_parquet(C.TRAIN, index=False)
    val.to_parquet(C.VAL, index=False)
    test.to_parquet(C.TEST, index=False)

    seen = set(train["item_id"]) | set(val["item_id"])  # test 직전까지 팔린 상품
    meta = {
        "version": C.SPLIT_VERSION,
        "fingerprint": fingerprint(train, val, test),
        "dates": {k: str(v.date()) for k, v in dates.items()},
        "rows": {"train": len(train), "val": len(val), "test": len(test)},
        "users": {"train": train.user_id.nunique(), "val": val.user_id.nunique(), "test": test.user_id.nunique()},
        "items": len(items),
        "items_with_image": int(items["has_image"].sum()),
        "cold_items_in_test": int(test.loc[~test["item_id"].isin(seen), "item_id"].nunique()),
    }
    (C.PROC_DIR / "split_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"\n지문(fingerprint) = {meta['version']}-{meta['fingerprint']}  ← 세 팀이 이 값을 비교하세요")


if __name__ == "__main__":
    main()
