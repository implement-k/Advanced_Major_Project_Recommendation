"""[전환 분석 · 6팀] 가상 학생으로 실사용 테스트 리허설 — 진짜 200명 전에 화면·로그·분석이 끝까지 도는지 확인

    python -m experiment.simulate_live --n 200
    python -m experiment.analyze_live --log artifacts/logs/sim_events.jsonl

가상 학생은 좋아하는 색 2가지를 갖고, 그 색 상품을 위주로 5개를 고른 뒤
추천 중 같은 색 상품을 높은 확률로 클릭합니다. (결과 수치는 리허설용이며 실제 결론이 아님)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402


def colour(text: str) -> str:
    """상품 설명에서 색 단어를 꺼냄 (H&M·가짜 데이터 모두 colour가 text에 포함됨)."""
    parts = [p.strip() for p in str(text).split(".")]
    return parts[2].lower() if len(parts) > 2 else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    import experiment.server as S
    S.LOG_PATH = C.ART_DIR / "logs" / "sim_events.jsonl"
    if S.LOG_PATH.exists():
        S.LOG_PATH.unlink()
    from fastapi.testclient import TestClient

    rng = np.random.default_rng(C.SEED)
    with TestClient(S.app) as cl:
        items = S.STATE["items"]
        ob = [it["item_id"] for it in cl.get("/api/onboarding").json()["items"]]
        ob_col = {i: colour(items.loc[i, "text"]) for i in ob}
        palette = sorted(set(ob_col.values()))
        for _ in range(a.n):
            likes = set(rng.choice(palette, 2, replace=False))
            pref = [i for i in ob if ob_col[i] in likes]
            other = [i for i in ob if ob_col[i] not in likes]
            picks = list(rng.choice(pref, min(4, len(pref)), replace=False)) if pref else []
            picks += list(rng.choice(other, 5 - len(picks), replace=False))
            anon = cl.post("/api/session").json()["anon_id"]
            recs = cl.post("/api/recommend", json={"anon_id": anon, "picks": picks}).json()["items"]
            for r in recs:
                p = 0.5 if colour(r["text"]) in likes else 0.05
                if rng.random() < p:
                    cl.post("/api/event", json={"anon_id": anon, "item_id": r["item_id"], "event": "click"})
                    if rng.random() < 0.4:
                        cl.post("/api/event", json={"anon_id": anon, "item_id": r["item_id"], "event": "like"})
    print(f"가상 학생 {a.n}명 완료 → {S.LOG_PATH}")


if __name__ == "__main__":
    main()
