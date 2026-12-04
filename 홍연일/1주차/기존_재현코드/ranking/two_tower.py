"""[후보 생성·랭킹 · 2팀] Two-Tower 후보 생성 (Yi et al., RecSys 2019 방식: in-batch softmax + logQ 보정)

    python -m ranking.two_tower --variant A --split val     # A안: 상품 ID만
    python -m ranking.two_tower --variant A --split val --hist 5  # ① 이력 길이 실험
    python -m ranking.two_tower --variant A --split val --no-logq  # ② logQ 실험
    python -m ranking.two_tower --variant A --split val --temp 0.1  # ③ Temperature 실험
    python -m ranking.two_tower --variant B --split val     # B안: 상품 ID + CLIP 이미지 벡터
    python -m ranking.two_tower --variant A --split test    # 최종 평가용 (train+val로 재학습)

결과
  artifacts/cands_tt{A|B}_{split}.parquet   후보 Top-200  → DeepFM 입력
  artifacts/recs_tt{A|B}_{split}.parquet    상위 K개     → 바로 평가 가능

A안과 B안의 차이는 '상품 타워에 CLIP 벡터를 더하느냐' 하나뿐입니다. (A/B 실험의 핵심 조건)
검색팀 임베딩이 오기 전에는 A안만 돌리면 됩니다.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from common.interfaces import check_recs, history_for, load_item_emb, load_items, to_recs, truth  # noqa: E402

HIST_LEN = 20


def masked_mean(x, mask):
    """x: [B, L, d] 이력 상품 벡터, mask: [B, L] (1=실제 상품, 0=패딩) → [B, d] 평균.
    패딩 칸은 평균에 넣지 않습니다. 이력이 하나도 없는 사용자는 0벡터."""
    weights = mask.to(dtype=x.dtype).unsqueeze(-1)
    return (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)


def inbatch_softmax_loss(uv, iv, y, logq, temp):
    """in-batch softmax 손실 (Yi et al. 2019).
    uv, iv: [B, d] 정규화된 사용자·정답상품 벡터. 배치의 다른 사용자의 정답 상품을 '음성'으로 씁니다.
    y: [B] 정답 상품 index, logq: [N] 상품별 log 등장확률, temp: 온도."""
    logits = uv @ iv.T / temp - logq[y].unsqueeze(0)
    targets = torch.arange(len(y), device=y.device)
    duplicates = y[:, None].eq(y[None, :])
    duplicates.fill_diagonal_(False)
    logits = logits.masked_fill(duplicates, -1e9)
    return F.cross_entropy(logits, targets)


class ItemTower(nn.Module):
    def __init__(self, n_items, dim, clip=None):
        super().__init__()
        self.id_emb = nn.Embedding(n_items, dim)
        nn.init.normal_(self.id_emb.weight, std=0.05)
        self.clip = None
        if clip is not None:  # B안: 고정된 CLIP 벡터를 학습 가능한 선형층으로 투영해 더함
            self.register_buffer("clip_feat", torch.from_numpy(clip))
            self.clip = nn.Linear(clip.shape[1], dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))

    def base(self, idx):
        x = self.id_emb(idx)
        if self.clip is not None:
            x = x + self.clip(self.clip_feat[idx])
        return x

    def forward(self, idx):
        return F.normalize(self.mlp(self.base(idx)), dim=-1)


class UserTower(nn.Module):
    """사용자 = 사용자 ID 임베딩 + 최근 구매 상품들의 평균 (상품 표현은 ItemTower.base 공유)."""

    def __init__(self, n_users, dim, item_tower):
        super().__init__()
        self.id_emb = nn.Embedding(n_users + 1, dim)  # 마지막 칸 = 처음 보는 사용자
        nn.init.normal_(self.id_emb.weight, std=0.05)
        self.items = item_tower
        self.mlp = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU(), nn.Linear(dim, dim))

    def forward(self, uidx, hist, hist_mask):
        h = masked_mean(self.items.base(hist), hist_mask)
        return F.normalize(self.mlp(torch.cat([self.id_emb(uidx), h], -1)), dim=-1)


def build_history(df, item_pos, users, hist_len=HIST_LEN):
    """사용자별 최근 hist_len개 구매(상품 index). 패딩=0, mask로 구분."""
    df = df.sort_values("ts")
    lists = df.groupby("user_id")["item_id"].agg(lambda s: [item_pos[i] for i in s][-hist_len:]).to_dict()
    H = np.zeros((len(users), hist_len), dtype=np.int64)
    M = np.zeros((len(users), hist_len), dtype=np.float32)
    for r, u in enumerate(users):
        h = lists.get(u, [])
        if h:
            H[r, -len(h):] = h
            M[r, -len(h):] = 1
    return H, M


def train_examples(hist_df, item_pos, user_pos, hist_len=HIST_LEN):
    """학습 예시: (사용자, 그 시점 이전 최근 구매들, 정답 상품). 미래 정보가 섞이지 않게 시간순으로 만듦."""
    hist_df = hist_df.sort_values(["user_id", "ts"])
    U, H, M, Y = [], [], [], []
    for u, g in hist_df.groupby("user_id", sort=False):
        seq = [item_pos[i] for i in g["item_id"]]
        for t in range(len(seq)):
            prev = seq[max(0, t - hist_len):t]
            row = np.zeros(hist_len, np.int64); m = np.zeros(hist_len, np.float32)
            if prev:
                row[-len(prev):] = prev; m[-len(prev):] = 1
            U.append(user_pos[u]); H.append(row); M.append(m); Y.append(seq[t])
    return (torch.tensor(U), torch.from_numpy(np.stack(H)), torch.from_numpy(np.stack(M)), torch.tensor(Y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="A", choices=["A", "B"])
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--temp", type=float, default=0.05, help="③ softmax temperature")
    ap.add_argument("--hist", type=int, default=HIST_LEN, help="① 사용할 최근 구매 최대 개수")
    ap.add_argument("--no-logq", action="store_true", help="② logQ 보정 없이 학습")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--threads", type=int, default=None, help="CPU 스레드 수 (실험 간 고정)")
    ap.add_argument("--output-dir", type=Path, default=C.ART_DIR, help="실험별 산출물 보존 경로")
    a = ap.parse_args()
    if a.hist < 1:
        ap.error("--hist는 1 이상이어야 합니다")
    if a.temp <= 0:
        ap.error("--temp는 양수여야 합니다")
    if a.threads is not None:
        if a.threads < 1: ap.error("--threads는 1 이상이어야 합니다")
        torch.set_num_threads(a.threads)
    torch.manual_seed(C.SEED); np.random.seed(C.SEED)
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    if dev == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA를 사용할 수 없습니다. --device cpu를 사용하세요")

    items = load_items()
    item_ids = items["item_id"].to_numpy()
    item_pos = {iid: i for i, iid in enumerate(item_ids)}
    hist = history_for(a.split)          # 평가 split 직전까지만 사용 (누수 방지)
    users_train = np.sort(hist["user_id"].unique())
    user_pos = {u: i for i, u in enumerate(users_train)}

    clip = None
    if a.variant == "B":
        e_ids, E = load_item_emb("img")
        e_pos = {iid: i for i, iid in enumerate(e_ids)}
        clip = np.zeros((len(item_ids), E.shape[1]), np.float32)
        hit = [(i, e_pos[iid]) for i, iid in enumerate(item_ids) if iid in e_pos]
        clip[[i for i, _ in hit]] = E[[j for _, j in hit]]
        print(f"B안: CLIP 벡터 연결 {len(hit):,}/{len(item_ids):,}개")

    it = ItemTower(len(item_ids), a.dim, clip).to(dev)
    ut = UserTower(len(users_train), a.dim, it).to(dev)
    opt = torch.optim.Adam(ut.parameters(), lr=a.lr)  # ut가 it를 포함

    U, H, M, Y = train_examples(hist, item_pos, user_pos, hist_len=a.hist)
    # logQ 보정: 인기 상품은 배치에 자주 등장해 '음성'으로 과하게 벌받음 → 등장 확률로 보정
    freq = np.bincount(Y.numpy(), minlength=len(item_ids)) + 1
    logq = torch.log(torch.tensor(freq / freq.sum(), dtype=torch.float32, device=dev))
    if a.no_logq:
        logq = torch.zeros_like(logq)
    print(f"logQ 보정: {'OFF' if a.no_logq else 'ON'} | HIST_LEN={a.hist} | TEMP={a.temp}")
    print(f"학습 예시 {len(Y):,}개 | 사용자 {len(users_train):,} | 상품 {len(item_ids):,} | variant {a.variant} | {dev}")

    if dev == "cuda":
        torch.cuda.synchronize()
    train_start = time.perf_counter()
    epoch_losses = []
    for ep in range(a.epochs):
        perm = torch.randperm(len(Y)); tot = 0; t0 = time.time()
        for s in range(0, len(Y), a.batch):
            b = perm[s: s + a.batch]
            u, h, m, y = U[b].to(dev), H[b].to(dev), M[b].to(dev), Y[b].to(dev)
            loss = inbatch_softmax_loss(ut(u, h, m), it(y), y, logq, a.temp)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        if dev == "cuda":
            torch.cuda.synchronize()
        epoch_losses.append(tot / len(Y))
        print(f"epoch {ep + 1}/{a.epochs}  loss {tot / len(Y):.4f}  ({time.time() - t0:.1f}s)", flush=True)
    train_seconds = time.perf_counter() - train_start

    # ── 모델 저장 (실사용 추천 ranking/live.py가 불러 씀) ──
    a.output_dir.mkdir(parents=True, exist_ok=True)
    name = f"tt{a.variant}{'_nologq' if a.no_logq else ''}_{a.split}"
    torch.save({"state": ut.state_dict(), "item_ids": item_ids, "n_users": len(users_train), "dim": a.dim,
                "variant": a.variant, "hist_len": a.hist, "temp": a.temp, "logq_enabled": not a.no_logq},
               a.output_dir / f"{name}.pt")

    # ── 후보 생성: 평가 대상 사용자 전원 ──
    ut.eval()
    eval_users = sorted(truth(a.split))
    H_e, M_e = build_history(hist, item_pos, eval_users, hist_len=a.hist)
    unk = len(users_train)
    U_e = torch.tensor([user_pos.get(u, unk) for u in eval_users])
    with torch.no_grad():
        IV = it(torch.arange(len(item_ids), device=dev)).cpu().numpy().astype("float32")
        UV = ut(U_e.to(dev), torch.from_numpy(H_e).to(dev), torch.from_numpy(M_e).to(dev)).cpu().numpy().astype("float32")
    # PyTorch 내적 검색으로 FAISS와의 OpenMP 충돌을 피한다.
    iv = torch.from_numpy(IV)
    D, I = [], []
    for start in range(0, len(UV), 256):
        uv = torch.from_numpy(UV[start:start + 256])
        scores, indices = torch.topk(uv @ iv.T, k=min(C.CANDIDATES, len(IV)), dim=1)
        D.append(scores.numpy()); I.append(indices.numpy())
    D, I = np.concatenate(D), np.concatenate(I)

    cands = to_recs(eval_users, [[item_ids[j] for j in row] for row in I], D.tolist())
    cands.to_parquet(a.output_dir / f"cands_{name}.parquet", index=False)
    print(f"후보 저장: cands_{name}.parquet (사용자당 {C.CANDIDATES}개)")
    recs = cands[cands["rank"] <= C.K]
    check_recs(recs)
    rec_path = a.output_dir / f"recs_{name}.parquet"
    recs.to_parquet(rec_path, index=False)
    print(f"저장: {rec_path}  (사용자 {recs.user_id.nunique():,}명)")
    metrics = {"variant": a.variant, "split": a.split, "dim": a.dim, "epochs": a.epochs,
               "batch": a.batch, "lr": a.lr, "temp": a.temp, "hist_len": a.hist, "logq_enabled": not a.no_logq,
               "seed": C.SEED, "device": dev, "threads": torch.get_num_threads(), "retrieval_backend": "torch",
               "train_examples": len(Y), "train_seconds": train_seconds, "epoch_losses": epoch_losses}
    (a.output_dir / "training.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"학습 시간: {train_seconds:.3f}s", flush=True)


if __name__ == "__main__":
    main()
