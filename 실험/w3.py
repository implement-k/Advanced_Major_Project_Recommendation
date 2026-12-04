"""[3주차 · 멘토 제공] 3주차 실험 스크립트가 함께 쓰는 함수. 고칠 필요가 없습니다."""
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as C  # noqa: E402
from common.evaluate import evaluate  # noqa: E402
from common.interfaces import history_for, load_items, truth  # noqa: E402
from experiment.simulate_live import colour  # noqa: E402
from ranking.live import LiveRecommender  # noqa: E402

SEEDS = [42, 43, 44]


def train(variant, split="val", seed=C.SEED, temp=0.05, epochs=5, id_drop=0.5):
    argv = ["ranking.two_tower", "--variant", variant, "--split", split, "--temp", str(temp), "--epochs", str(epochs), "--id-drop", str(id_drop)]
    code = "import sys, runpy, config; config.SEED = %d; sys.argv = %r; runpy.run_module('ranking.two_tower', run_name='__main__')" % (seed, argv)
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=dict(os.environ), check=True, stdout=subprocess.DEVNULL)


def live_recall(rec, split="val"):
    """실사용 조건 recall@12: 사용자 번호 없이 최근 구매 5개만 주고 추천합니다."""
    gt = truth(split)
    h = history_for(split).sort_values("ts")
    last = h.groupby("user_id")["item_id"].agg(lambda s: list(s)[-5:]).to_dict()
    rows = []
    for u in gt:
        p = last.get(u)
        if not p:
            continue
        s = rec.IV @ rec.user_vector(p)
        for i in p:
            if i in rec.pos:
                s[rec.pos[i]] = -9
        for r, j in enumerate(np.argsort(-s)[: C.K], 1):
            rows.append((u, rec.item_ids[j], r, float(s[j])))
    d = pd.DataFrame(rows, columns=["user_id", "item_id", "rank", "score"])
    return float(evaluate(d, split=split, k=C.K)["recall@12"])


def onboarding():
    return pd.read_parquet(C.ART_DIR / "onboarding_items.parquet")["item_id"].tolist()


def variety(rec, n=300, seed=7):
    """대표 상품 60개에서 5개를 무작위로 n번 골랐을 때 나온 서로 다른 상품 수와 상위 10개 비율."""
    ob, rng, c = onboarding(), np.random.default_rng(seed), Counter()
    for _ in range(n):
        c.update(rec.recommend_from_items([str(i) for i in rng.choice(ob, 5, replace=False)]))
    return len(c), sum(v for _, v in c.most_common(10)) / (n * C.K)


def labels():
    it = load_items().set_index("item_id")
    return it, {i: colour(t) for i, t in it["text"].items()}


def fmt(v, d=4):
    v = np.asarray(v, float)
    return f"{v.mean():.{d}f} ({v.min():.{d}f}~{v.max():.{d}f})"


def save(name, text):
    p = ROOT / "실험" / name
    p.write_text(text + "\n", encoding="utf-8")
    print("\n" + text + f"\n\n저장: {p}")
