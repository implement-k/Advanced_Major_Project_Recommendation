"""팀별 빈칸 채점표 — 어느 팀이 몇 개 통과했는지 한눈에

    python tools/grade.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEAMS = [("검색 · 3팀", "tests/test_search.py"), ("후보 생성·랭킹 · 2팀", "tests/test_ranking.py"),
         ("전환 분석 · 6팀", "tests/test_experiment.py")]

print(f"{'팀':<18}{'통과':>6}{'이번 주':>6}{'다음 주':>6}")
for name, path in TEAMS:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header", "-rN", path], cwd=ROOT,
                       capture_output=True, text=True)
    last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    passed = int(last.split(" passed")[0].split()[-1]) if " passed" in last else 0
    failed = int(last.split(" failed")[0].split()[-1]) if " failed" in last else 0
    skipped = int(last.split(" skipped")[0].split()[-1]) if " skipped" in last else 0   # 아직 공개 안 된 주차
    print(f"{name:<18}{passed:>6}{passed + failed:>6}{skipped:>6}")
