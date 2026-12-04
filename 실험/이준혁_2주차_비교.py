"""상품 CLIP 벡터: Flat vs HNSW. 실행: python 실험/이준혁_2주차_비교.py

1주차의 정규화 벡터 내적 검색/Flat 기준 recall/워밍업 후 중앙값 방법을
이어 사용한다. 서비스 조건에 맞춰 두 방식 모두 단건 검색하고 자신을 제외한다.
시드는 질의 표본과 삽입 순서를 바꾼다. CLIP 모델을 재학습하는 실험은 아니다.
"""
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C
from common.interfaces import load_item_emb
from search.faiss_index import make_index, topk_excluding_self

SEEDS = [42, 43, 44]
K = 10
N_QUERY = 500
REPEATS = 5


def retrieve(index, ids, X, positions):
    return [topk_excluding_self(index, ids, X[p], ids[p], K) for p in positions]


def main():
    faiss.omp_set_num_threads(1)
    ids, X = load_item_emb('img')
    X = np.ascontiguousarray(X, dtype=np.float32)
    assert len(ids) > K and len(set(ids)) == len(ids)
    assert np.isfinite(X).all()
    assert np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-3)
    source_hash = hashlib.sha256(C.ITEM_EMB.read_bytes()).hexdigest()
    print(f'Python {platform.python_version()}, FAISS {faiss.__version__}, NumPy {np.__version__}')
    print(f'N={len(ids)}, d={X.shape[1]}, k={K}, threads=1, queries={min(N_QUERY, len(ids))}, repeats={REPEATS}')
    print(f'input_sha256={source_hash}')
    print('Single query; exclude self; warm up 100; median of 5 passes; seeds change query sample and insertion order.')
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(ids))
        db_ids, db_X = ids[order], X[order]
        positions = rng.choice(len(ids), min(N_QUERY, len(ids)), replace=False)
        flat = make_index(db_X, 'flat')
        h16 = faiss.IndexHNSWFlat(X.shape[1], 16, faiss.METRIC_INNER_PRODUCT)
        h16.hnsw.efConstruction = 80
        h16.add(db_X)
        h32 = make_index(db_X, 'hnsw')
        configs = [('Flat', flat, None, None), ('HNSW M16 ef16', h16, 16, 16),
                   ('HNSW M16 ef64', h16, 16, 64), ('HNSW M32 ef64', h32, 32, 64)]
        truth = [set(i for i, _ in r) for r in retrieve(flat, db_ids, db_X, positions)]
        times = {name: [] for name, *_ in configs}
        outputs = {}
        for name, index, m, ef in configs:
            if ef is not None:
                index.hnsw.efSearch = ef
            retrieve(index, db_ids, db_X, positions[:100])
        # Rotate measurement order to reduce order-related timing bias.
        for repeat in range(REPEATS):
            offset = repeat % len(configs)
            for name, index, m, ef in configs[offset:] + configs[:offset]:
                if ef is not None:
                    index.hnsw.efSearch = ef
                start = time.perf_counter()
                out = retrieve(index, db_ids, db_X, positions)
                times[name].append((time.perf_counter() - start) * 1000 / len(positions))
                outputs[name] = out
        for name, index, m, ef in configs:
            out = outputs[name]
            assert all(len(r) == K and len({i for i, _ in r}) == K for r in out)
            assert all(db_ids[p] not in {i for i, _ in r} for p, r in zip(positions, out))
            recall = float(np.mean([len({i for i, _ in r} & t) / K for r, t in zip(out, truth)]))
            row = dict(seed=seed, method=name, M=m, efSearch=ef, recall_at_10=recall,
                       ms_per_query=float(np.median(times[name])), passes_ms_per_query=times[name],
                       index_bytes=int(len(faiss.serialize_index(index))))
            rows.append(row)
            print(f'{seed} | {name:16s} | recall={recall:.6f} | ms/query={row["ms_per_query"]:.6f}', flush=True)
    result = dict(n=len(ids), dim=X.shape[1], k=K, seeds=SEEDS, repeats=REPEATS,
                  input_sha256=source_hash, example_item_id=str(ids[0]), rows=rows)
    outdir = ROOT / '실행기록'
    outdir.mkdir(exist_ok=True)
    (outdir / '비교_원시결과.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['| 방식 | recall@10 평균 (최소~최대) | ms/질의 평균 (최소~최대) |', '|---|---|---|']
    for name, *_ in configs:
        subset = [r for r in rows if r['method'] == name]
        r = np.array([x['recall_at_10'] for x in subset])
        t = np.array([x['ms_per_query'] for x in subset])
        lines.append(f'| {name} | {r.mean():.6f} ({r.min():.6f}~{r.max():.6f}) | {t.mean():.6f} ({t.min():.6f}~{t.max():.6f}) |')
    table = '\n'.join(lines)
    (outdir / '비교_결과표.md').write_text(table + '\n', encoding='utf-8')
    print('\n' + table)
    print(f'Example query item_id: {ids[0]}')


if __name__ == '__main__':
    main()
