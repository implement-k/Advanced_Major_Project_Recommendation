"""[전환 분석 · 6팀] 200명 실사용 테스트 결과 분석

    python -m experiment.analyze_live                       # artifacts/logs/events.jsonl
    python -m experiment.analyze_live --log 다른경로.jsonl --event like

전환 정의: 추천 상품의 클릭 또는 찜 (--event click | like | any, 기본 any)
주지표  : interleaving 승률 — 학생별로 A 출처 전환 vs B 출처 전환을 비교해 B가 이긴 학생 비율
보조지표: 출처별 전환율 (전환 수 / 노출 수), 전환이 일어난 평균 화면 위치
양쪽이 모두 추천한 상품(source=both)은 승부에서 빼고, 노출·전환 집계에는 별도로 표시합니다.
승부가 난 학생(무승부 제외)이 --min 명(기본 20)보다 적으면 신뢰구간을 믿을 수 없어 '표본 부족'으로 표시합니다.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402
from experiment.interleaving import win_rate_ci, winner  # noqa: E402

MIN_DECISIVE = 20   # 이보다 적은 승부로는 부트스트랩 구간이 너무 좁거나 들쭉날쭉해 판정하지 않음


def verdict(lo, hi, n_decisive, min_decisive=MIN_DECISIVE):
    if n_decisive < min_decisive:
        return f"표본 부족 (승부 {n_decisive}명 < {min_decisive}명, 판정 보류)"
    return "B안 우세" if lo > 0.5 else "A안 우세" if hi < 0.5 else "차이 없음 (50% 포함)"


def analyze(log: pd.DataFrame, conv: str = "any", min_decisive: int = MIN_DECISIVE):
    kinds = ["click", "like"] if conv == "any" else [conv]
    imp = log[log["event"] == "impression"]
    cv = log[log["event"].isin(kinds)].drop_duplicates(["anon_id", "item_id"])  # 한 상품은 한 번만 셈

    users = imp["anon_id"].unique()
    per_user = cv.groupby("anon_id")["source"].agg(list).reindex(users)
    res = per_user.apply(lambda s: winner(s) if isinstance(s, list) else "tie")
    wins_a, wins_b, ties = int((res == "A").sum()), int((res == "B").sum()), int((res == "tie").sum())
    rate, lo, hi = win_rate_ci(wins_b, wins_a)

    by_src = pd.DataFrame({"노출": imp.groupby("source").size(), "전환": cv.groupby("source").size()}).fillna(0).astype(int)
    by_src["전환율"] = (by_src["전환"] / by_src["노출"]).round(4)
    by_src["전환 평균 위치"] = cv.groupby("source")["position"].mean().round(2)
    return {"참여자": len(users), "전환한 참여자": int(cv["anon_id"].nunique()),
            "A 승": wins_a, "B 승": wins_b, "무승부": ties,
            "B 승률": rate, "95% CI": (lo, hi), "판정": verdict(lo, hi, wins_a + wins_b, min_decisive)}, by_src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(C.ART_DIR / "logs" / "events.jsonl"))
    ap.add_argument("--event", default="any", choices=["any", "click", "like"])
    ap.add_argument("--min", type=int, default=MIN_DECISIVE, help="판정에 필요한 최소 승부 학생 수")
    a = ap.parse_args()
    log = pd.read_json(a.log, lines=True)
    s, by_src = analyze(log, a.event, a.min)
    lo, hi = s["95% CI"]
    print(f"\n전환 = {'클릭 또는 찜' if a.event == 'any' else a.event}")
    print(f"참여자 {s['참여자']}명 (전환 1회 이상 {s['전환한 참여자']}명)")
    print(f"학생별 승부: A 승 {s['A 승']} · B 승 {s['B 승']} · 무승부 {s['무승부']}")
    print(f"B 승률 (무승부 제외) {s['B 승률']:.3f}   95% CI [{lo:.3f}, {hi:.3f}]   →  {s['판정']}")
    print("\n출처별 노출·전환\n" + by_src.to_string())


if __name__ == "__main__":
    main()
