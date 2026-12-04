# Kaggle Notebook의 셀 하나에 이 내용을 붙여 넣고 실행합니다. 인터넷과 GPU는 필요 없습니다.
# 결과: /kaggle/working/hm_sample_2000.zip  (같은 데이터면 누가 돌려도 같은 표본)
import glob
import os
import zipfile

import pandas as pd

N = 2000
WEEKS = 12
GROUPS = ["Garment Upper body", "Garment Lower body", "Garment Full body", "Shoes", "Accessories", "Underwear"]
BASE = os.environ.get("HM_INPUT", "/kaggle/input")
OUT = os.environ.get("HM_OUTPUT", "/kaggle/working")

found = glob.glob(os.path.join(BASE, "**", "articles.csv"), recursive=True)
assert found, "입력 데이터가 없습니다. 오른쪽 Input에서 H&M 대회 데이터를 추가하세요."
SRC = os.path.dirname(found[0])
TX = os.path.join(SRC, "transactions_train.csv")
print("입력 폴더:", SRC)

arts = pd.read_csv(found[0], dtype={"article_id": str})
last = max(c["t_dat"].max() for c in pd.read_csv(TX, usecols=["t_dat"], chunksize=3_000_000))
start = (pd.Timestamp(last).normalize() - pd.Timedelta(weeks=WEEKS) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
parts = []
for c in pd.read_csv(TX, usecols=["t_dat", "customer_id", "article_id", "price"], dtype={"customer_id": str, "article_id": str}, chunksize=3_000_000):
    parts.append(c[c["t_dat"] >= start])
tx = pd.concat(parts, ignore_index=True)
print("최근 구매:", len(tx))

mask = arts["product_group_name"].isin(GROUPS)
use = arts[mask] if mask.any() else arts
sales = tx[tx["article_id"].isin(set(use["article_id"]))]["article_id"].value_counts().rename("n").reset_index()
sales = sales.sort_values(["n", "article_id"], ascending=[False, True])

keep = []
for i in sales["article_id"]:
    if len(keep) == N:
        break
    if os.path.exists(os.path.join(SRC, "images", i[:3], i + ".jpg")):
        keep.append(i)
ks = set(keep)
os.makedirs(OUT, exist_ok=True)
a = os.path.join(OUT, "articles.csv")
t = os.path.join(OUT, "transactions_train.csv")
arts[arts["article_id"].isin(ks)].to_csv(a, index=False)
tx[tx["article_id"].isin(ks)].to_csv(t, index=False)

path = os.path.join(OUT, f"hm_sample_{N}.zip")
with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
    z.write(a, "articles.csv")
    z.write(t, "transactions_train.csv")
    for i in keep:
        z.write(os.path.join(SRC, "images", i[:3], i + ".jpg"), f"images/{i[:3]}/{i}.jpg")
os.remove(a)
os.remove(t)
print(f"완료: 상품 {len(keep):,}개, 구매 {int(tx['article_id'].isin(ks).sum()):,}건, 파일 {os.path.getsize(path) / 1e6:.0f}MB")
print("오른쪽 Output에서", os.path.basename(path), "을 내려받으세요.")
