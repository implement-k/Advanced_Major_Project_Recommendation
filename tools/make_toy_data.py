"""가짜 데이터 생성 — 실제 데이터가 정해지기 전에 전체 파이프라인을 돌려 보기 위한 것.

    python tools/make_toy_data.py

H&M 데이터와 같은 파일 이름·컬럼으로 data/raw/ 아래에 만듭니다.
  - 상품 1,500개, 15개 '스타일 군집'. 같은 군집 상품은 이미지 색이 비슷함
  - 사용자는 좋아하는 군집 2개에서 주로 삼
  - 마지막 2주에 신상품이 풀려서 '판매 기록 없는 상품(콜드스타트)'이 생김
→ 이미지 정보(CLIP)를 쓰면 신상품 추천이 좋아지는 구조라 A/B 차이를 확인할 수 있습니다.
실제 데이터로 바꿀 때는 이 스크립트를 쓰지 않고 data/raw/에 원본을 넣으면 됩니다.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

N_ITEMS, N_CLUSTERS, N_USERS, DAYS = 1500, 15, 4000, 84
GROUPS = ["Garment Upper body", "Garment Lower body", "Shoes", "Accessories", "Underwear"]
TYPES = ["T-shirt", "Sweater", "Trousers", "Dress", "Sneakers", "Bag", "Socks", "Jacket"]
COLOURS = ["Black", "White", "Red", "Blue", "Green", "Beige", "Grey", "Pink", "Yellow", "Navy",
           "Brown", "Orange", "Purple", "Khaki", "Turquoise"]


def main():
    rng = np.random.default_rng(0)
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)

    palette = rng.integers(30, 225, size=(N_CLUSTERS, 3))
    cluster = rng.integers(0, N_CLUSTERS, N_ITEMS)
    release = np.where(rng.random(N_ITEMS) < 0.12, rng.integers(DAYS - 14, DAYS, N_ITEMS), 0)  # 12%는 신상품
    item_ids = [f"{100000000 + i * 7:010d}" for i in range(N_ITEMS)]

    arts = pd.DataFrame({
        "article_id": item_ids,
        "prod_name": [f"Item {i}" for i in range(N_ITEMS)],
        "product_type_name": rng.choice(TYPES, N_ITEMS),
        "product_group_name": rng.choice(GROUPS, N_ITEMS),
        "colour_group_name": [COLOURS[c] for c in cluster],
        "detail_desc": [f"{COLOURS[c].lower()} style collection {c}" for c in cluster],
    })
    arts.to_csv(C.RAW_DIR / C.ITEM_FILE, index=False)

    for iid, c in zip(item_ids, cluster):
        base = palette[c] + rng.normal(0, 18, 3)
        px = np.clip(base + rng.normal(0, 25, (64, 64, 3)), 0, 255).astype("uint8")
        p = C.image_path(iid)
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(px).save(p, quality=85)

    users = [f"u{u:06d}" for u in range(N_USERS)]
    likes = np.stack([rng.choice(N_CLUSTERS, 2, replace=False) for _ in users])
    by_cluster = [np.where(cluster == c)[0] for c in range(N_CLUSTERS)]
    pop = rng.pareto(1.5, N_ITEMS) + 1  # 상품별 인기 편차
    start = pd.Timestamp("2020-06-30")

    rows = []
    for u, uid in enumerate(users):
        n_buy = rng.poisson(9) + 1
        days = np.sort(rng.integers(0, DAYS, n_buy))
        for d in days:
            if rng.random() < 0.8:
                pool = by_cluster[rng.choice(likes[u])]
            else:
                pool = np.arange(N_ITEMS)
            pool = pool[release[pool] <= d]
            if len(pool) == 0:
                continue
            w = pop[pool] * np.where(release[pool] > 0, 4.0, 1.0)  # 신상품은 잘 팔림
            it = rng.choice(pool, p=w / w.sum())
            rows.append((start + pd.Timedelta(days=int(d)), uid, item_ids[it], round(float(rng.uniform(0.01, 0.1)), 4), 2))
    tx = pd.DataFrame(rows, columns=["t_dat", "customer_id", "article_id", "price", "sales_channel_id"])
    tx["t_dat"] = tx["t_dat"].dt.strftime("%Y-%m-%d")
    tx.to_csv(C.RAW_DIR / C.TX_FILE, index=False)
    print(f"가짜 데이터 생성: 상품 {N_ITEMS:,}, 사용자 {N_USERS:,}, 구매 {len(tx):,}건 → {C.RAW_DIR}")


if __name__ == "__main__":
    main()
