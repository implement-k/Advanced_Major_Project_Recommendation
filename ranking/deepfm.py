"""[후보 생성·랭킹 · 2팀] DeepFM 재정렬 (Guo et al., IJCAI 2017) — Two-Tower 후보 200개를 다시 줄 세웁니다.

필요한 것 (같은 variant로 두 번 돌린 Two-Tower 결과)
    python -m ranking.two_tower --variant A --split val
    python -m ranking.two_tower --variant A --split test
실행
    python -m ranking.deepfm --variant A           # A안 후보 재정렬
    python -m ranking.deepfm --variant B --clip    # B안 후보 + CLIP 유사도 특성

학습/적용 방식 (누수 없음)
  - 학습: val 기간 후보(train으로 만든 후보) 중 실제 val에 산 것 = 1, 나머지 = 0
  - 점검: val 사용자 20%를 빼 두고 재정렬 전·후 지표 비교 (출력에 표시)
  - 적용: test 후보(train+val로 만든 후보)를 재정렬 → artifacts/recs_dfm{A|B}_test.parquet
"""
import argparse
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from common.evaluate import per_user_scores  # noqa: E402
from common.interfaces import history_for, load_item_emb, load_items, save_recs, truth  # noqa: E402

FIELDS = ["user", "item", "category", "tt_rank", "item_pop", "user_act", "repeat"]


def fm_interaction(e):
    """FM 2차 상호작용. e: [B, F, k] 필드별 임베딩 → [B, 1].
    모든 필드 쌍 (i<j) 의 내적 <e_i, e_j> 의 합과 같습니다."""
    # TODO(2팀, 2주차): FM 2차항을 O(F·k)로 계산
    return 0.5 * ((e.sum(1) ** 2) - (e ** 2).sum(1)).sum(1, keepdim=True)


class DeepFM(nn.Module):
    def __init__(self, field_sizes, n_dense, k=8, hidden=(128, 64)):
        super().__init__()
        self.offsets = torch.tensor(np.concatenate([[0], np.cumsum(field_sizes)[:-1]]), dtype=torch.long)
        total = int(sum(field_sizes))
        self.w1 = nn.Embedding(total, 1)            # 1차항 (선형)
        self.v = nn.Embedding(total, k)             # 2차항 (FM 상호작용) + DNN 공유 임베딩
        nn.init.normal_(self.v.weight, std=0.01); nn.init.zeros_(self.w1.weight)
        self.dense_lin = nn.Linear(n_dense, 1)
        layers, d = [], len(field_sizes) * k + n_dense
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.1)]; d = h
        self.dnn = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, xs, xd):
        idx = xs + self.offsets.to(xs.device)
        first = self.w1(idx).sum(1) + self.dense_lin(xd)
        e = self.v(idx)                                           # [B, F, k]
        fm = fm_interaction(e)
        deep = self.dnn(torch.cat([e.flatten(1), xd], 1))
        return (first + fm + deep).squeeze(1)


def bucket(x, edges):
    return np.digitize(x, edges).astype(np.int64)


def features(cands, split, maps, clip=None):
    """후보 표 → (희소 특성 index 행렬, 밀집 특성 행렬)."""
    hist = history_for(split)
    end = hist["ts"].max()
    recent = hist[hist["ts"] > end - pd.Timedelta(days=7)]
    pop = recent["item_id"].value_counts()
    act = hist["user_id"].value_counts()
    bought = set(zip(hist["user_id"], hist["item_id"]))

    df = cands.copy()
    df["user"] = df["user_id"].map(maps["user"]).fillna(0).astype(np.int64)
    df["item"] = df["item_id"].map(maps["item"]).fillna(0).astype(np.int64)
    df["category"] = df["item_id"].map(maps["item_cat"]).fillna(0).astype(np.int64)
    df["tt_rank"] = bucket(df["rank"].to_numpy(), [1, 2, 3, 5, 8, 12, 20, 35, 60, 100, 150])
    df["item_pop"] = bucket(np.log1p(df["item_id"].map(pop).fillna(0).to_numpy()), np.linspace(0, 6, 13))
    df["user_act"] = bucket(np.log1p(df["user_id"].map(act).fillna(0).to_numpy()), np.linspace(0, 5, 11))
    df["repeat"] = [int((u, i) in bought) for u, i in zip(df["user_id"], df["item_id"])]
    dense = [df["score"].to_numpy(np.float32)]
    if clip is not None:  # 사용자가 산 상품들의 평균 CLIP 벡터와 후보 상품의 코사인 유사도
        e_pos, E = clip
        um = {}
        for u, g in hist.groupby("user_id")["item_id"]:
            rows = [e_pos[i] for i in g.tail(20) if i in e_pos]
            if rows:
                v = E[rows].mean(0); um[u] = v / (np.linalg.norm(v) + 1e-9)
        zero = np.zeros(E.shape[1], np.float32)
        dense.append(np.array([float(um.get(u, zero) @ E[e_pos[i]]) if i in e_pos else 0.0
                               for u, i in zip(df["user_id"], df["item_id"])], np.float32))
    return df[FIELDS].to_numpy(np.int64), np.stack(dense, 1)


def label(cands, split):
    gt = truth(split)
    return np.array([i in gt.get(u, ()) for u, i in zip(cands["user_id"], cands["item_id"])], np.float32)


def rerank(model, cands, xs, xd, dev):
    model.eval()
    with torch.no_grad():
        p = torch.cat([model(torch.from_numpy(xs[s:s + 65536]).to(dev), torch.from_numpy(xd[s:s + 65536]).to(dev)).cpu()
                       for s in range(0, len(xs), 65536)]).numpy()
    out = cands[["user_id", "item_id"]].copy()
    out["score"] = p
    out = out.sort_values(["user_id", "score"], ascending=[True, False])
    out["rank"] = out.groupby("user_id").cumcount() + 1
    return out[out["rank"] <= C.K][["user_id", "item_id", "rank", "score"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="A", choices=["A", "B"])
    ap.add_argument("--clip", action="store_true", help="CLIP 유사도 특성 추가 (B안 권장)")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--neg", type=int, default=30, help="사용자당 음성 샘플 수")
    a = ap.parse_args()
    torch.manual_seed(C.SEED); rng = np.random.default_rng(C.SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    items = load_items()
    cats = {c: i + 1 for i, c in enumerate(sorted(items["category"].unique()))}
    users = sorted(set(history_for("test")["user_id"]))
    maps = {"user": {u: i + 1 for i, u in enumerate(users)},
            "item": {it: i + 1 for i, it in enumerate(items["item_id"])},
            "item_cat": dict(zip(items["item_id"], items["category"].map(cats)))}
    sizes = [len(users) + 1, len(items) + 1, len(cats) + 1, 12, 14, 12, 2]
    clip = None
    if a.clip:
        e_ids, E = load_item_emb("img")
        clip = ({iid: i for i, iid in enumerate(e_ids)}, E)

    cv = pd.read_parquet(C.ART_DIR / f"cands_tt{a.variant}_val.parquet")
    hold = {u for u in cv["user_id"].unique() if zlib.crc32(u.encode()) % 5 == 0}  # val 사용자 20% 점검용
    xs, xd = features(cv, "val", maps, clip)
    y = label(cv, "val")
    tr = ~cv["user_id"].isin(hold).to_numpy()
    pos = np.where(tr & (y == 1))[0]
    neg_all = np.where(tr & (y == 0))[0]
    neg = rng.choice(neg_all, min(len(neg_all), a.neg * cv.loc[tr, "user_id"].nunique()), replace=False)
    idx = rng.permutation(np.concatenate([pos, neg]))
    print(f"학습 행 {len(idx):,} (양성 {len(pos):,}) | 후보 안 정답 비율 {y.mean():.4f} | 특성 {FIELDS} + 밀집 {xd.shape[1]}개")

    model = DeepFM(sizes, xd.shape[1]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-6)
    lossf = nn.BCEWithLogitsLoss()
    for ep in range(a.epochs):
        model.train(); tot = 0
        for s in range(0, len(idx), 1024):
            b = idx[s:s + 1024]
            logit = model(torch.from_numpy(xs[b]).to(dev), torch.from_numpy(xd[b]).to(dev))
            loss = lossf(logit, torch.from_numpy(y[b]).to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        print(f"epoch {ep + 1}/{a.epochs}  loss {tot / len(idx):.4f}")

    # 점검: 빼 둔 val 사용자에서 재정렬 전(Two-Tower 순서) vs 후(DeepFM)
    hm = ~tr
    gt_h = {u: s for u, s in truth("val").items() if u in hold}
    before = cv[hm & (cv["rank"] <= C.K).to_numpy()]
    after = rerank(model, cv[hm].reset_index(drop=True), xs[hm], xd[hm], dev)
    b, f = per_user_scores(before, gt_h, C.K), per_user_scores(after, gt_h, C.K)
    print(f"[점검 val 20% 사용자 {len(gt_h)}명]  ndcg@{C.K}: Two-Tower {b.ndcg.mean():.4f} → DeepFM {f.ndcg.mean():.4f} | "
          f"recall@{C.K}: {b.recall.mean():.4f} → {f.recall.mean():.4f}")

    ct = pd.read_parquet(C.ART_DIR / f"cands_tt{a.variant}_test.parquet")
    xs_t, xd_t = features(ct, "test", maps, clip)
    save_recs(rerank(model, ct, xs_t, xd_t, dev), f"dfm{a.variant}{'c' if a.clip else ''}_test")


if __name__ == "__main__":
    main()
