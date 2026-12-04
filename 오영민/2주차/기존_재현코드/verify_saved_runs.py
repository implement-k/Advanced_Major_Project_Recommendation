"""Reload each saved checkpoint; reproduce native FAISS output and metrics."""
import json
import os
import sys
from pathlib import Path
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
BASE=Path(__file__).resolve().parents[1]
ROOT=BASE/'work'
sys.path.insert(0,str(ROOT))
import faiss
import numpy as np
import pandas as pd
import torch
from common.interfaces import history_for,truth,load_items
from ranking.two_tower import ItemTower,UserTower,build_history

torch.set_num_threads(1)
faiss.omp_set_num_threads(1)
gt=truth('val');users=sorted(gt);hist=history_for('val')
user_pos={u:i for i,u in enumerate(np.sort(hist.user_id.unique()))}
sales=hist.item_id.value_counts()
checks=[]
for path in sorted((BASE/'evidence/runs').iterdir()):
    ck=torch.load(path/'ttA_val.pt',weights_only=False,map_location='cpu')
    assert ck['variant']=='A' and ck['hist_len']==20 and ck['dim']==64 and ck['logq_enabled']
    ids=ck['item_ids']; pos={v:i for i,v in enumerate(ids)}
    it=ItemTower(len(ids),ck['dim'])
    ut=UserTower(ck['n_users'],ck['dim'],it)
    ut.load_state_dict(ck['state']);ut.eval()
    H,M=build_history(hist,pos,users,hist_len=20)
    U=torch.tensor([user_pos.get(u,len(user_pos)) for u in users])
    with torch.no_grad():
        IV=it(torch.arange(len(ids))).numpy().astype('float32')
        UV=ut(U,torch.from_numpy(H),torch.from_numpy(M)).numpy().astype('float32')
    idx=faiss.IndexFlatIP(64);idx.add(IV);D,I=idx.search(UV,200)
    cands=pd.read_parquet(path/'cands_ttA_val.parquet').sort_values(['user_id','rank'])
    assert np.array_equal(cands.item_id.to_numpy().reshape(len(users),200),ids[I])
    assert np.array_equal(cands.score.to_numpy().reshape(len(users),200),D.astype(float))
    # Independent dense dot product check on 32 users; compare scores, allowing
    # float32 accumulation differences. This checks FAISS, never replaces it.
    dense=UV[:32]@IV.T
    selected=np.take_along_axis(dense,I[:32],axis=1)
    assert np.allclose(selected,D[:32],atol=2e-6,rtol=0)
    dense_top=np.argsort(-dense,axis=1)[:,:12]
    overlap=np.mean([len(set(x)&set(y))/12 for x,y in zip(dense_top,I[:32,:12])])
    assert overlap>0.99
    recs=pd.read_parquet(path/'recs_ttA_val.parquet').sort_values(['user_id','rank'])
    recalls=[];ndcgs=[]
    discounts=1/np.log2(np.arange(2,14))
    for u,g in recs.groupby('user_id',sort=True):
        hits=np.array([i in gt[u] for i in g.item_id],dtype=float)
        recalls.append(hits.sum()/len(gt[u]))
        ndcgs.append(float(hits@discounts)/discounts[:min(len(gt[u]),12)].sum())
    metrics=json.loads((path/'metrics.json').read_text())
    raw={'recall@12':float(np.mean(recalls)),'ndcg@12':float(np.mean(ndcgs)),
         'coverage':recs.item_id.nunique()/len(ids),
         'mean_sales':float(np.mean([sales.get(i,0) for i in recs.item_id]))}
    for k in ['recall@12','ndcg@12','coverage']:
        assert round(raw[k],4)==metrics[k]
    assert raw['mean_sales']==metrics['mean_sales']
    checks.append({'run':path.name,'checkpoint_to_faiss_exact':True,
                   'numpy_top12_overlap_32_users':overlap,
                   'independent_metrics_match':True,'unrounded_metrics':raw})
    print('PASS',path.name,raw,flush=True)
(BASE/'evidence/independent_verification.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n')
print('COMPLETE: 9 checkpoints and metric calculations independently verified')
