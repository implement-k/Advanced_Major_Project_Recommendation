"""[후보 생성·랭킹 · 2팀] 실사용 추천 — 200명 학생이 고른 상품 5개로 바로 추천 12개

    python -m ranking.live --variant B --items 0100000007 0100000014 0100000021

학생은 이 쇼핑몰 구매 이력이 없으므로 '처음 보는 사용자' 칸 + 고른 상품들을 이력으로 써서
Two-Tower 사용자 벡터를 만들고, 전체 상품과 비교해 후보를 뽑은 뒤 정렬 규칙을 적용합니다.
필요: `python -m ranking.two_tower --variant A|B --split test` 로 저장된 artifacts/tt{A|B}_test.pt

6팀 서버는 이렇게 씁니다:
    from ranking.live import LiveRecommender
    rec = LiveRecommender("B")
    rec.recommend_from_items(["0100000007", ...], k=12)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from common.interfaces import load_items  # noqa: E402
from ranking.two_tower import HIST_LEN, ItemTower, UserTower  # noqa: E402


def apply_rules(scores, item_ids, categories, exclude, k=C.K, max_per_cat=4):
    """정렬 규칙 — 점수 높은 순으로 고르되
      ① exclude(학생이 이미 고른 상품)는 빼고
      ② 같은 카테고리는 max_per_cat개까지만 (한 종류로 도배 방지)
      ③ k개가 차면 멈춤.  카테고리 제한 때문에 k개를 못 채우면 남은 상품으로 점수순 보충.
    scores: [N] 넘파이 배열, item_ids/categories: 길이 N 목록. 반환: item_id 목록(길이 k)."""
    # TODO(2팀, 2주차): 정렬 규칙 구현
    order = np.argsort(-scores)
    exclude = set(exclude)

    selected = []
    selected_set = set()
    category_counts = {}

    # 1차: 이미 고른 상품 제외 + 카테고리 개수 제한
    for idx in order:
        item_id = item_ids[idx]
        category = categories[idx]

        if item_id in exclude:
            continue

        if category_counts.get(category, 0) >= max_per_cat:
            continue

        selected.append(item_id)
        selected_set.add(item_id)
        category_counts[category] = category_counts.get(category, 0) + 1

        if len(selected) == k:
            return selected

    # 2차: 카테고리 제한 때문에 부족하면 점수순으로 보충
    for idx in order:
        item_id = item_ids[idx]

        if item_id in exclude or item_id in selected_set:
            continue

        selected.append(item_id)
        selected_set.add(item_id)

        if len(selected) == k:
            break

    return selected


class LiveRecommender:
    def __init__(self, variant: str = "B", split: str = "test", path=None):
        ck = torch.load(path or C.ART_DIR / f"tt{variant}_{split}.pt", weights_only=False)
        self.item_ids = list(ck["item_ids"])
        self.pos = {iid: i for i, iid in enumerate(self.item_ids)}
        clip = np.zeros((len(self.item_ids), C.EMB_DIM), np.float32) if variant == "B" else None
        it = ItemTower(len(self.item_ids), ck["dim"], clip)
        self.ut = UserTower(ck["n_users"], ck["dim"], it)
        self.ut.load_state_dict(ck["state"])
        self.ut.eval()
        self.unk = ck["n_users"]
        with torch.no_grad():
            self.IV = it(torch.arange(len(self.item_ids))).numpy()
        cat = load_items().set_index("item_id")["category"]
        self.cats = [cat.get(i, "unknown") for i in self.item_ids]
        self.variant = variant

    def user_vector(self, picked):
        idx = [self.pos[i] for i in picked if i in self.pos][-HIST_LEN:]
        H = torch.zeros(1, HIST_LEN, dtype=torch.long); M = torch.zeros(1, HIST_LEN)
        if idx:
            H[0, -len(idx):] = torch.tensor(idx); M[0, -len(idx):] = 1
        with torch.no_grad():
            return self.ut(torch.tensor([self.unk]), H, M)[0].numpy()

    def recommend_from_items(self, picked, k: int = C.K):
        scores = self.IV @ self.user_vector(picked)
        return apply_rules(scores, self.item_ids, self.cats, exclude=picked, k=k)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="B", choices=["A", "B"])
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--k", type=int, default=C.K)
    a = ap.parse_args()
    for r, iid in enumerate(LiveRecommender(a.variant).recommend_from_items(a.items, a.k), 1):
        print(r, iid)
