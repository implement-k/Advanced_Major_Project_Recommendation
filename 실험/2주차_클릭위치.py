"""[2주차 · 나승빈] 리허설 로그에서 "추천 화면 몇 번째 칸을 주로 눌렀나" 세기

※ 가상 학생(simulate_live)은 칸 위치와 상관없이 색으로만 누르게 만들어져 있어 리허설 표는 거의 고르게 나옵니다.
  이 스크립트의 진짜 쓰임은 11/7 이후 실제 200명 로그입니다. 리허설은 "코드가 맞게 세는지" 확인용입니다.

    python -m experiment.simulate_live --n 200          # 가상 200명 리허설 → artifacts/logs/sim_events.jsonl
    python 실험/2주차_클릭위치.py                         # 칸별 클릭 수
    python 실험/2주차_클릭위치.py --log artifacts/logs/events.jsonl   # 실제 테스트 로그(11/7 이후)

로그 한 줄 예: {"anon_id": "...", "event": "click", "item_id": "0100000123", "position": 4, "source": "B"}
position은 1(맨 위 칸)~12(맨 아래 칸)입니다. 1주차 본인 실험의 가정("위 칸이 더 잘 눌린다")을 이 표로 확인합니다.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C  # noqa: E402


def count_by_position(lines, n_pos=12):
    """click 이벤트만 골라 position별 개수를 센다. 반환: 길이 n_pos 리스트."""
    counts = [0] * n_pos
    seen = set()                                    # 이미 센 (사람, 상품)
    for r in lines:
        p = r.get("position")
        if r.get("event") != "click" or p is None:
            continue
        if not 1 <= p <= n_pos:                     # 서버는 1~12만 찍음 → 밖이면 코드가 바뀐 것이므로 멈춤
            raise ValueError(f"position {p}: 1~{n_pos} 밖 (로그가 0부터 찍히는지, K가 바뀌었는지 확인)")
        key = (r.get("anon_id"), r.get("item_id"))
        if key in seen:                             # 같은 사람이 같은 상품을 또 누름(더블클릭) → 한 번만
            continue
        seen.add(key)
        counts[p - 1] += 1
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(C.ART_DIR / "logs" / "sim_events.jsonl"))
    a = ap.parse_args()
    lines = [json.loads(s) for s in open(a.log, encoding="utf-8") if s.strip()]
    counts = count_by_position(lines)
    total = sum(counts) or 1
    print(f"로그: {a.log}  (클릭 {sum(counts)}건)\n")
    print("| 칸 | 클릭 수 | 비율 |\n|---|---|---|")
    for i, c in enumerate(counts):
        print(f"| {i + 1}번째 | {c} | {c / total:.1%} |")
    top, bottom = sum(counts[:6]), sum(counts[6:])
    print(f"\n위 6칸 {top / total:.1%} · 아래 6칸 {bottom / total:.1%}")


if __name__ == "__main__":
    main()
