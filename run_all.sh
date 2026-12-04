#!/usr/bin/env bash
# 전체 파이프라인 한 바퀴.  bash run_all.sh --toy  (가짜 데이터)  /  bash run_all.sh  (data/raw 실제 데이터)
#                        CLIP 모델을 받을 수 없는 환경이면 FAKE_CLIP=1 bash run_all.sh --toy
set -euo pipefail
cd "$(dirname "$0")"
[[ "${1:-}" == "--toy" ]] && python tools/make_toy_data.py
CLIP_FLAG=""; [[ "${FAKE_CLIP:-0}" == "1" || "${1:-}" == "--toy" ]] && CLIP_FLAG="--fake"

echo "== 공통: 분할 · 기준선 =="
python -m common.split
python -m common.baseline --split val
python -m common.baseline --split test

echo "== 검색팀: CLIP · FAISS =="
python -m search.clip_embed $CLIP_FLAG
python -m search.faiss_index --build
python -m search.onboarding --n 60

echo "== 추천팀: Two-Tower A/B · DeepFM =="
for v in A B; do for s in val test; do python -m ranking.two_tower --variant $v --split $s; done; done
python -m ranking.deepfm --variant A
python -m ranking.deepfm --variant B --clip

echo "== 실험팀: 평가 · A/B =="
python -m common.evaluate artifacts/recs_*_test.parquet --split test
python -m common.evaluate artifacts/cands_ttA_test.parquet artifacts/cands_ttB_test.parquet --split test --k 200
python -m experiment.ab_test artifacts/recs_ttA_test.parquet artifacts/recs_ttB_test.parquet
echo "== 실험팀: 200명 실사용 테스트 리허설 (가상 학생) =="
python -m experiment.simulate_live --n 200
python -m experiment.analyze_live --log artifacts/logs/sim_events.jsonl
echo "데모: uvicorn experiment.server:app --port 8000   (시연 /  ·  학생 테스트 화면 /test)"
