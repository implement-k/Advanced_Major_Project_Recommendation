"""[검색 · 3팀] 상품 이미지·텍스트 → CLIP 임베딩 → artifacts/item_emb.parquet (추천팀에 전달)

    # Colab GPU에서 실제 CLIP
    python -m search.clip_embed --batch 128

    # 네트워크·GPU 없이 파이프라인만 확인 (이미지 색 기반 가짜 인코더)
    python -m search.clip_embed --fake

우선순위: 검색 튜닝보다 이 파일(item_emb.parquet)을 먼저 추천팀에 넘기는 것.
처음엔 --limit 200 으로 샘플만 뽑아 형식부터 맞추고, 그 다음 전량을 돌리세요.
"""
import argparse
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from common.interfaces import check_item_emb, load_items  # noqa: E402


def l2norm(x: np.ndarray) -> np.ndarray:
    """각 행을 길이 1로 정규화 → 내적이 곧 코사인 유사도가 됨. 0벡터는 0으로 남겨 둠 (나눗셈 0 방지). float32 반환."""
    # TODO(3팀): 행별 L2 정규화
    # HINT: np.linalg.norm(x, axis=1, keepdims=True) 로 행 길이를 구하고, 아주 작은 값(1e-12) 아래로는 자릅니다.
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, 1e-12)).astype("float32")


def open_image(rel_path: str):
    p = C.ROOT / rel_path
    try:
        return Image.open(p).convert("RGB")
    except Exception:  # 깨지거나 없는 이미지 → 회색 대체, has_image=False로 표시
        return None


def _features(out):
    """transformers 4.x는 텐서를, 5.x는 출력 객체(pooler_output=투영된 512차원)를 돌려줍니다."""
    return out if hasattr(out, "shape") else out.pooler_output


class ClipEncoder:
    """Hugging Face transformers의 CLIP (기본 openai/clip-vit-base-patch32, 512차원)."""

    def __init__(self, model_name: str):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(model_name).to(self.dev).eval()
        self.proc = CLIPProcessor.from_pretrained(model_name)
        print(f"CLIP 로드: {model_name} on {self.dev}")

    def images(self, imgs):
        with self.torch.no_grad():
            x = self.proc(images=imgs, return_tensors="pt").to(self.dev)
            return _features(self.model.get_image_features(**x)).float().cpu().numpy()

    def texts(self, texts):
        with self.torch.no_grad():
            x = self.proc(text=texts, return_tensors="pt", padding=True, truncation=True, max_length=77).to(self.dev)
            return _features(self.model.get_text_features(**x)).float().cpu().numpy()


class FakeEncoder:
    """CLIP 없이 파이프라인을 시험하는 대용품. 이미지의 8x8 축소 픽셀을 고정 랜덤 투영 → 512차원.
    '비슷한 이미지 → 비슷한 벡터' 성질만 흉내 냅니다. 결과 해석에 쓰지 말고 형식 확인용으로만."""

    def __init__(self):
        rng = np.random.default_rng(C.SEED)
        self.P_img = rng.normal(size=(8 * 8 * 3, C.EMB_DIM)).astype("float32")
        self.P_txt = rng.normal(size=(4096, C.EMB_DIM)).astype("float32")

    def images(self, imgs):
        x = np.stack([np.asarray(im.resize((8, 8)), dtype="float32").ravel() / 255.0 - 0.5 for im in imgs])
        return x @ self.P_img

    def texts(self, texts):
        out = np.zeros((len(texts), C.EMB_DIM), dtype="float32")
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i] += self.P_txt[zlib.crc32(w.encode()) % 4096]
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None, help="앞에서 N개만 (샘플 확인용)")
    ap.add_argument("--fake", action="store_true", help="CLIP 대신 가짜 인코더")
    a = ap.parse_args()

    items = load_items()
    if a.limit:
        items = items.head(a.limit)
    enc = FakeEncoder() if a.fake else ClipEncoder(a.model)

    img_vecs, txt_vecs, has_img = [], [], []
    t0 = time.time()
    for s in range(0, len(items), a.batch):
        chunk = items.iloc[s: s + a.batch]
        imgs = [open_image(p) for p in chunk["image_path"]]
        ok = [im is not None for im in imgs]
        imgs = [im if im is not None else Image.new("RGB", (224, 224), (128, 128, 128)) for im in imgs]
        img_vecs.append(enc.images(imgs))
        txt_vecs.append(enc.texts(chunk["text"].tolist()))
        has_img += ok
        done = s + len(chunk)
        print(f"\r{done:,}/{len(items):,}  ({done / max(time.time() - t0, 1e-6):.0f}개/초)", end="")
    print()

    img = l2norm(np.concatenate(img_vecs))
    txt = l2norm(np.concatenate(txt_vecs))
    no_img = ~np.array(has_img)
    img[no_img] = txt[no_img]  # 이미지가 없으면 텍스트 벡터로 대체 (같은 공간이라 가능)

    out = pd.DataFrame({"item_id": items["item_id"].values, "img_emb": list(img), "txt_emb": list(txt),
                        "has_image": ~no_img})
    check_item_emb(out)
    C.ART_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(C.ITEM_EMB, index=False)
    print(f"저장: {C.ITEM_EMB}  상품 {len(out):,}개, 이미지 없음 {no_img.sum():,}개, {'가짜' if a.fake else a.model}")


if __name__ == "__main__":
    main()
