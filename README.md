# 멀티모달 추천 프로젝트

세 팀이 하나의 추천 파이프라인을 나눠 맡습니다. 이 저장소에는 1~4주차 과제와 실험 코드, 공통 규칙(분할·형식·평가)이 들어 있습니다.

| 역할 | 담당 팀 | 코드 폴더 |
|---|---|---|
| **검색** (데이터 전처리 · CLIP 추출 · FAISS 인덱스 · 검색 품질 점검) | 3팀 | `search/` |
| **후보 생성 · 랭킹** (학습 데이터 설계 · Two-Tower · DeepFM · 정렬) | 2팀 | `ranking/` |
| **전환 분석** (실험 설계 · A/B 테스트 · 200명 실사용 테스트) | 6팀 | `experiment/` |

```
공통 데이터 ──► 검색팀 CLIP + FAISS ──(item_emb.parquet)──► 추천팀 Two-Tower + DeepFM ──(recs_*.parquet)──► 실험팀 평가 · A/B · 데모
     └──────────────── common/split.py (각자 실행, 결과 동일) ────────────────┘
```

## 폴더

| 경로 | 담당 | 내용 |
|---|---|---|
| `config.py` | 공통 | 경로·컬럼 이름·분할 규칙. **데이터셋이 바뀌면 여기만 수정** |
| `common/split.py` | 공통 (관리: 실험팀) | 학습/검증/테스트 분할. 누가 돌려도 같은 결과 |
| `common/interfaces.py` | 공통 | 팀 간 파일 형식·함수 형태 정의와 형식 검사 |
| `common/evaluate.py` | 공통 (관리: 실험팀) | Recall·NDCG·커버리지·콜드스타트 지표 |
| `common/baseline.py` | 공통 | 인기순 추천 (모든 모델이 넘어야 할 기준선) |
| `search/clip_embed.py` | 검색팀 | 상품 이미지·텍스트 → CLIP 512차원 벡터 |
| `search/faiss_index.py` | 검색팀 | 유사 상품 검색, Flat vs HNSW 비교, 결과 이미지 격자 |
| `ranking/two_tower.py` | 추천팀 | Two-Tower 후보 생성 (A안: ID만 / B안: ID+CLIP) |
| `ranking/deepfm.py` | 추천팀 | DeepFM 재정렬 |
| `experiment/ab_test.py` | 실험팀 | A안 vs B안 비교 + 부트스트랩 신뢰구간 |
| `experiment/server.py` | 실험팀 | FastAPI 데모 서버 + 시연 화면 |
| `tools/make_toy_data.py` | 공통 | 실제 데이터 없이 전체를 돌려보는 가짜 데이터 |

## 주차별 과제

- [1주차 과제](과제/1주차.md)
- [2주차 과제](과제/2주차.md) · [제출 양식](과제/2주차_양식.md)
- [3주차 과제](과제/3주차.md) · [제출 양식](과제/3주차_양식.md)
- [4주차 과제](과제/4주차.md) · [제출 양식](과제/4주차_양식.md)

[권구현 주차별 제출물](권구현/README.md)

```bash
pytest tests -q                            # 전체 테스트
python tools/grade.py                     # 팀별 통과 현황표
pytest tests/test_search.py -v            # 3팀
pytest tests/test_ranking.py -v           # 2팀
pytest tests/test_experiment.py -v        # 6팀
```

실험 스크립트와 결과 문서는 `실험/` 폴더에 둡니다. 4주차 실험 전에 `python -m search.onboarding --n 60 --seed 42`로 첫 화면 상품을 준비할 수 있습니다. 팀에서 정한 시드가 있으면 `42`를 그 값으로 바꿉니다.

## 0. 설치

```bash
pip install -r requirements.txt
```
Colab이면 `!pip install -r requirements.txt` 후 런타임을 GPU로 바꿉니다. (CLIP 추출·학습이 빨라짐)

## 1. 가짜 데이터로 전체 한 바퀴

실제 데이터를 받기 전에도 전체 파이프라인을 확인할 수 있습니다.

```bash
bash run_all.sh --toy        # 가짜 데이터 생성 → 분할 → 전 팀 코드 → 평가 → A/B
uvicorn experiment.server:app --port 8000   # http://localhost:8000
```

가짜 데이터에서 나온 결과 예시 (테스트 기간, K=12):

| 모델 | recall@12 | ndcg@12 | 후보 200개 안 신상품 recall |
|---|---|---|---|
| 인기순 | 0.117 | 0.071 | — |
| Two-Tower A안 (ID만) | 0.141 | 0.088 | 0.07 |
| Two-Tower B안 (ID+CLIP) | 0.150 | 0.095 | **0.46** |
| DeepFM 재정렬 (B안 + CLIP 유사도) | 0.172 | 0.109 | — |

신상품(판매 기록 없는 상품) 후보 recall이 0.07 → 0.46으로 뛰는 것이 "CLIP을 왜 쓰는가"에 대한 답입니다.
가짜 데이터는 일부러 그런 구조로 만든 것이라, 실제 데이터에서 같은 차이가 나는지 확인하는 것이 이 과제의 핵심입니다.

## 2. 실제 데이터로 시작

1. 오늘 회의에서 데이터셋 확정 (기본값: Kaggle H&M Personalized Fashion Recommendations)
2. 원본을 `data/raw/`에 넣기: `transactions_train.csv`, `articles.csv`, `images/`
3. 다른 데이터셋이면 `config.py`의 파일명·컬럼 이름만 수정
4. **세 팀 모두** 각자 실행:
   ```bash
   python -m common.split
   ```
   마지막 줄의 `지문(fingerprint) = v1-xxxxxxxxxx` 값을 채널에 올려 세 팀이 같은지 확인합니다.
   같으면 같은 분할입니다. 이제 누구도 다른 팀을 기다리지 않습니다.

> 메모리가 부족하면 `config.py`의 `SAMPLE_USERS`, `LAST_WEEKS`를 줄이세요. 바꾸면 `SPLIT_VERSION`을 올리고 공지합니다.

## 3. 팀별 시작점

### 검색팀 — CLIP · FAISS
```bash
python -m search.clip_embed --limit 200      # ① 샘플로 형식 확인
python -m search.clip_embed --batch 128      # ② 전량 (GPU 권장) → artifacts/item_emb.parquet → 추천팀에 공유
python -m search.faiss_index --build
python -m search.faiss_index --query <item_id>
python -m search.faiss_index --bench         # Flat vs HNSW 속도·정확도
python -m search.faiss_index --grid 8        # artifacts/similar_grid.jpg 로 눈으로 품질 점검
```
- 우선순위: **임베딩 파일을 먼저 추천팀에 넘기고** 그 다음 검색 튜닝
- CLIP 모델을 못 받는 환경이면 `--fake`로 형식만 먼저 맞춰 둘 수 있습니다 (결과 해석엔 쓰지 말 것)
- 해볼 것: 이미지 벡터 vs 텍스트 벡터 검색 비교 (`--kind txt`), 더 큰 CLIP 모델

### 추천팀 — Two-Tower · DeepFM
```bash
python -m ranking.two_tower --variant A --split val     # 검색팀 결과 없이 바로 시작 가능 (= A/B의 A안)
python -m common.evaluate artifacts/recs_ttA_val.parquet --split val
python -m ranking.two_tower --variant B --split val     # 검색팀 item_emb.parquet 도착 후 (= B안)
python -m ranking.two_tower --variant A --split test    # 최종용: train+val로 재학습
python -m ranking.deepfm --variant A                    # val·test 후보가 모두 있어야 함
python -m ranking.deepfm --variant B --clip
```
- 후보 생성 자체의 성능은 `python -m common.evaluate artifacts/cands_ttA_val.parquet --split val --k 200`
- 튜닝은 **val**로만. test는 마지막에 한 번 (test로 튜닝하면 그 숫자는 믿을 수 없음)
- 해볼 것: `--dim`, `--temp`, `--epochs`, 사용자 타워에 특성 추가, logQ 보정 끄고 비교

### 실험팀 — 평가 · A/B · 데모
```bash
python -m common.baseline --split val && python -m common.baseline --split test
python -m common.evaluate artifacts/recs_*_test.parquet --split test
python -m experiment.ab_test artifacts/recs_ttA_test.parquet artifacts/recs_ttB_test.parquet
uvicorn experiment.server:app --reload --port 8000
```
- 다른 팀 결과가 없어도 인기순만으로 서버·평가·A/B 틀을 먼저 완성
- `split.py`, `evaluate.py` 관리 담당: 고치면 `SPLIT_VERSION`을 올리고 채널에 공지
- A/B 결과 읽는 법: ① 그룹 분할은 실제 온라인 A/B 구조라 분산이 크고, ② 짝지은 비교는 같은 사용자에 둘 다 적용해 차이가 더 선명합니다. 발표엔 둘 다 보여주고 "오프라인 재현"임을 밝히세요.

## 4. 규칙 (깨지면 병행이 무너짐)

1. **분할은 `common/split.py`로만.** 팀별로 따로 나누지 않습니다. 지문이 같은지 확인.
2. **파일 형식은 `common/interfaces.py`가 기준.** 바꿀 땐 세 팀 연락 담당 모두 확인 후 수정·공지.
3. **결과 파일 이름**: `artifacts/recs_<모델>_<split>.parquet` → 평가·A/B·서버가 자동으로 인식.
4. **학습에 쓰는 기간**: val 평가 → train만, test 평가 → train+val (`history_for()`가 처리). 미래 정보 사용 금지.
5. **시드 고정** (`config.SEED`), 실험마다 설정·지표를 한 줄씩 기록.
6. 큰 파일(`data/`, `artifacts/`)은 Git에 올리지 않고 공용 Drive로 공유.
