"""팀 간 약속(인터페이스) — 파일 형식과 함수 형태를 여기서 한 번만 정의합니다.

형식을 바꾸려면 세 팀 연락 담당 모두 확인 후 이 파일을 수정하고 공지합니다.

[파일 형식]
  items.parquet     : item_id(str), text(str), category(str), image_path(str), has_image(bool)
  train/val/test    : user_id(str), item_id(str), ts(datetime), price(float)
  item_emb.parquet  : item_id(str), img_emb(list[float32] 512, L2정규화), txt_emb(같음), has_image(bool)
  recs_*.parquet    : user_id(str), item_id(str), rank(int, 1부터), score(float)

[함수 형태]
  search_similar(item_id, k=10)      -> [(item_id, score), ...]      # 검색팀
  recommend(user_id, k=12)           -> [item_id, ...]                # 추천팀 (Recommender 클래스)
  evaluate(recs_df, split="test", k) -> {"recall":..., "ndcg":..., ...}  # 실험팀
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

REC_COLS = ["user_id", "item_id", "rank", "score"]


# ── 읽기 도우미 ─────────────────────────────────────────────
def load_split(name: str) -> pd.DataFrame:
    path = {"train": C.TRAIN, "val": C.VAL, "test": C.TEST}[name]
    if not path.exists():
        raise FileNotFoundError(f"{path} 없음 → 먼저 `python -m common.split` 실행")
    return pd.read_parquet(path)


def load_items() -> pd.DataFrame:
    return pd.read_parquet(C.ITEMS)


def history_for(split: str) -> pd.DataFrame:
    """평가 split 직전까지의 기록 (학습에 써도 되는 범위).
    val 평가 → train,  test 평가 → train + val.  이 규칙을 어기면 데이터 누수입니다."""
    if split == "val":
        return load_split("train")
    return pd.concat([load_split("train"), load_split("val")], ignore_index=True)


def truth(split: str) -> dict:
    """사용자별 정답 상품 집합 {user_id: {item_id, ...}}."""
    df = load_split(split)
    return df.groupby("user_id")["item_id"].agg(set).to_dict()


def load_item_emb(kind: str = "img"):
    """검색팀 임베딩 → (item_ids 배열, float32 행렬[N, 512])."""
    df = pd.read_parquet(C.ITEM_EMB)
    check_item_emb(df)
    mat = np.stack(df[f"{kind}_emb"].to_numpy()).astype("float32")
    return df["item_id"].to_numpy(), mat


# ── 형식 검사 (받는 쪽이 바로 확인) ─────────────────────────────
def check_item_emb(df: pd.DataFrame):
    need = {"item_id", "img_emb", "txt_emb"}
    assert need <= set(df.columns), f"item_emb 컬럼 부족: {need - set(df.columns)}"
    v = np.asarray(df["img_emb"].iloc[0], dtype="float32")
    assert v.shape == (C.EMB_DIM,), f"임베딩 차원 {v.shape} ≠ {C.EMB_DIM}"
    assert abs(np.linalg.norm(v) - 1) < 1e-3, "임베딩이 L2 정규화되지 않았습니다"
    assert df["item_id"].is_unique, "item_id 중복"


def check_recs(df: pd.DataFrame):
    assert set(REC_COLS) <= set(df.columns), f"recs 컬럼 부족: {set(REC_COLS) - set(df.columns)}"
    assert df["rank"].min() == 1, "rank는 1부터 시작"
    dup = df.duplicated(["user_id", "item_id"]).sum()
    assert dup == 0, f"한 사용자에게 같은 상품이 {dup}번 중복 추천됨"


def to_recs(user_ids, item_lists, score_lists=None) -> pd.DataFrame:
    """[user], [[items]] → recs DataFrame (공통 형식)."""
    rows = []
    for i, (u, items) in enumerate(zip(user_ids, item_lists)):
        scores = score_lists[i] if score_lists is not None else [None] * len(items)
        rows += [(u, it, r + 1, s) for r, (it, s) in enumerate(zip(items, scores))]
    df = pd.DataFrame(rows, columns=REC_COLS)
    df["score"] = df["score"].astype(float)
    return df


def save_recs(df: pd.DataFrame, name: str) -> Path:
    check_recs(df)
    C.ART_DIR.mkdir(parents=True, exist_ok=True)
    path = C.ART_DIR / f"recs_{name}.parquet"
    df.to_parquet(path, index=False)
    print(f"저장: {path}  (사용자 {df.user_id.nunique():,}명)")
    return path


class Recommender:
    """recs_*.parquet 하나를 recommend(user_id, k) 함수로 감싼 것 (실험팀 데모·평가용)."""

    def __init__(self, name: str, fallback: "Recommender | None" = None):
        df = pd.read_parquet(C.ART_DIR / f"recs_{name}.parquet").sort_values(["user_id", "rank"])
        self.name = name
        self.table = df.groupby("user_id")["item_id"].agg(list).to_dict()
        self.fallback = fallback
        self.default = df.groupby("item_id").size().sort_values(ascending=False).index.tolist()

    def recommend(self, user_id: str, k: int = C.K) -> list:
        if user_id in self.table:
            return self.table[user_id][:k]
        if self.fallback:
            return self.fallback.recommend(user_id, k)
        return self.default[:k]
