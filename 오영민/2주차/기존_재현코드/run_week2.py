"""Run unchanged mentor script, then repeat it with passive artifact/log capture."""
import hashlib
import importlib.metadata as md
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / 'work'
E = BASE / 'evidence'
ENV_KEYS = {'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1', 'OPENBLAS_NUM_THREADS':'1',
            'NUMEXPR_NUM_THREADS':'1', 'VECLIB_MAXIMUM_THREADS':'1',
            'PYTHONHASHSEED':'0', 'CUDA_VISIBLE_DEVICES':'', 'PYTHONUNBUFFERED':'1'}
# Set before importing NumPy/PyTorch and inherited by every training process.
os.environ.update(ENV_KEYS)
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import faiss
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import config as C
from common.evaluate import evaluate
from common.interfaces import check_recs, history_for, load_items, truth

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write_json(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')

def now():
    return datetime.now(timezone.utc).isoformat()

commands = []
native_run = subprocess.run
def run(args, log):
    rec = {'argv':args, 'cwd':str(ROOT), 'start_utc':now(), 'log':str(log.relative_to(BASE))}
    with log.open('w') as f:
        p = native_run(args, cwd=ROOT, env=dict(os.environ), stdout=f, stderr=subprocess.STDOUT)
    rec.update(exit_code=p.returncode, end_utc=now())
    commands.append(rec)
    write_json(E/'commands.json', commands)
    print(f'{log.name}: exit={p.returncode}', flush=True)
    if p.returncode:
        raise RuntimeError(f'Failed: {args}; see {log}')

def main():
    E.mkdir(exist_ok=True)
    (E/'logs').mkdir(exist_ok=True)
    packages = ['numpy','pandas','pyarrow','pillow','torch','transformers','faiss-cpu',
                'fastapi','uvicorn','httpx','pytest']
    env = {'python':sys.version, 'executable':sys.executable, 'platform':platform.platform(),
           'machine':platform.machine(), 'processor':platform.processor(), 'cpu_count':os.cpu_count(),
           'cpu_affinity':sorted(os.sched_getaffinity(0)), 'cuda_available':torch.cuda.is_available(),
           'torch_threads':torch.get_num_threads(), 'torch_interop_threads':torch.get_num_interop_threads(),
           'faiss_threads':faiss.omp_get_max_threads(), 'environment':ENV_KEYS,
           'versions':{p:md.version(p) for p in packages},
           'module_paths':{p:__import__(p).__file__ for p in ['numpy','pandas','pyarrow','torch','faiss']},
           'faiss_compile_options':faiss.get_compile_options(), 'torch_config':torch.__config__.show()}
    write_json(E/'environment.json',env)
    (E/'requirements-verified.txt').write_text('\n'.join(f'{p}=={md.version(p)}' for p in packages)+'\n')
    run([sys.executable,'-m','pip','freeze'],E/'requirements-resolved.txt')
    run([sys.executable,'-m','pip','check'],E/'logs/02_pip_check.log')
    if not C.TRAIN.exists():
        assert not (C.RAW_DIR/C.TX_FILE).exists(), 'Existing raw data must not be overwritten'
        run([sys.executable,'tools/make_toy_data.py'],E/'logs/03_make_toy_data.log')
        run([sys.executable,'-m','common.split'],E/'logs/04_split.log')
    run([sys.executable,'-m','pytest','tests/test_ranking.py','-v',f'--junitxml={E / "ranking_tests.xml"}'],E/'logs/05_ranking_tests.log')
    run([sys.executable,'-m','ranking.two_tower','--help'],E/'logs/06_two_tower_help.log')
    mentor = ROOT/'실험/2주차_설정비교.py'
    source_before = sha(mentor)
    source_hashes = {str(p.relative_to(ROOT)):sha(p) for p in ROOT.rglob('*.py')}
    data_hashes = {str(p.relative_to(ROOT)):sha(p) for p in (C.PROC_DIR).glob('*') if p.is_file()}
    data_hashes.update({str(p.relative_to(ROOT)):sha(p) for p in C.RAW_DIR.glob('*.csv')})
    write_json(E/'source_hashes.json',source_hashes)
    write_json(E/'data_hashes.json',data_hashes)
    shutil.copy2(C.PROC_DIR/'split_meta.json',E/'split_meta.json')
    mentor_args=[sys.executable,'실험/2주차_설정비교.py','--param','temp','--values','0.05','0.1','0.2']
    run(mentor_args,E/'logs/07_mentor_original.log')
    official_result=ROOT/'실험/결과_2주차_temp.md'
    shutil.copy2(official_result,E/'mentor_original_result.md')
    official_last=E/'official_last_run'
    official_last.mkdir()
    for p in C.ART_DIR.glob('*'):
        if p.is_file(): shutil.copy2(p,official_last/p.name)

    # Reuse the unchanged module's main/train. Only replace DEVNULL with a log
    # file and snapshot the files after each successful child process.
    spec=importlib.util.spec_from_file_location('mentor_week2',mentor)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    combinations=[(v,s) for v in ['0.05','0.1','0.2'] for s in module.SEEDS]
    rows=[]
    sales=history_for('val')['item_id'].value_counts()
    gt=truth('val')
    item_ids=set(load_items().item_id)
    def capture(args, **kwargs):
        v,s=combinations[len(rows)]
        target=E/'runs'/f'temp_{v}_seed_{s}'
        target.mkdir(parents=True)
        rec={'argv':args, 'cwd':str(kwargs['cwd']), 'start_utc':now(),
             'environment_overrides':{'KMP_DUPLICATE_LIB_OK':kwargs['env']['KMP_DUPLICATE_LIB_OK']},
             'inherited_environment':ENV_KEYS, 'temp':v,'seed':s}
        kwargs['stdout']=(target/'train.log').open('w')
        kwargs['stderr']=subprocess.STDOUT
        try:
            p=native_run(args, **kwargs)
        finally:
            kwargs['stdout'].close()
        rec.update(exit_code=p.returncode,end_utc=now())
        write_json(target/'command.json',rec)
        for name in ['training.json','ttA_val.pt','cands_ttA_val.parquet','recs_ttA_val.parquet']:
            shutil.copy2(C.ART_DIR/name,target/name)
        training=json.loads((target/'training.json').read_text())
        assert (training['seed'],training['temp'],training['hist_len'],training['epochs'],training['dim'],training['batch'],training['lr'],training['logq_enabled'],training['device'],training['threads']) == (s,float(v),20,5,64,512,0.003,True,'cpu',1)
        assert len(training['epoch_losses'])==5 and np.isfinite(training['epoch_losses']).all()
        text=(target/'train.log').read_text()
        assert sum(line.startswith('epoch ') for line in text.splitlines())==5
        assert f'TEMP={float(v)}' in text
        frames={}
        for prefix,n in [('cands',200),('recs',12)]:
            path=target/f'{prefix}_ttA_val.parquet'
            with path.open('rb') as f:
                assert f.read(4)==b'PAR1';f.seek(-4,2);assert f.read(4)==b'PAR1'
            df=pq.read_table(path).to_pandas()
            pd.testing.assert_frame_equal(df,pd.read_parquet(path,engine='pyarrow'))
            check_recs(df)
            assert set(df.user_id)==set(gt) and set(df.item_id)<=item_ids
            assert len(df)==len(gt)*n and df.groupby('user_id').size().eq(n).all()
            assert df.groupby('user_id')['rank'].apply(lambda x:list(x)==list(range(1,n+1))).all()
            assert np.isfinite(df.score).all()
            frames[prefix]=df
        pd.testing.assert_frame_equal(frames['cands'].query('rank<=12').reset_index(drop=True),frames['recs'])
        m=evaluate(frames['recs'],split='val',k=12)
        assert m['users_missing']==0
        sale_mean=float(frames['recs'].item_id.map(sales).fillna(0).mean())
        assert np.isfinite([m['recall@12'],m['ndcg@12'],m['coverage'],sale_mean]).all()
        write_json(target/'metrics.json',dict(m,mean_sales=sale_mean))
        row={'temp':v,'seed':s,'recall@12':m['recall@12'],'ndcg@12':m['ndcg@12'],
             'coverage':m['coverage'],'mean_sales':sale_mean,'users':m['users'],
             'users_missing':m['users_missing'],'train_seconds':training['train_seconds'],
             'artifact_dir':str(target.relative_to(BASE))}
        rows.append(row)
        pd.DataFrame(rows).to_csv(E/'seed_level_results.csv',index=False)
        print(f'Captured {v}/{s}: {m}',flush=True)
        return p
    module.subprocess.run=capture
    saved_argv=sys.argv[:]
    sys.argv=mentor_args[1:]
    try:
        module.main()
    finally:
        subprocess.run=native_run
        sys.argv=saved_argv
    assert len(rows)==9
    assert sha(mentor)==source_before
    assert official_result.read_bytes()==(E/'mentor_original_result.md').read_bytes(), 'Official and audit aggregate tables differ'
    for prefix in ['cands','recs']:
        pd.testing.assert_frame_equal(pd.read_parquet(official_last/f'{prefix}_ttA_val.parquet'),
                                      pd.read_parquet(E/'runs/temp_0.2_seed_44'/f'{prefix}_ttA_val.parquet'),check_exact=True)
    original=torch.load(official_last/'ttA_val.pt',weights_only=False,map_location='cpu')
    repeated=torch.load(E/'runs/temp_0.2_seed_44/ttA_val.pt',weights_only=False,map_location='cpu')
    assert all(torch.equal(x,repeated['state'][k]) for k,x in original['state'].items())
    assert all(sha(ROOT/p)==h for p,h in data_hashes.items())
    assert all(sha(ROOT/p)==h for p,h in source_hashes.items())
    write_json(E/'verification.json',{'status':'PASS','original_training_runs':9,'audit_training_runs':9,
               'audit_runs_checked':9,'aggregate_tables_identical':True,
               'last_run_recommendations_exactly_equal':True,'last_run_checkpoint_tensors_exactly_equal':True,
               'source_unchanged':True,'data_unchanged':True,'all_users_present':True,
               'users':len(gt),'candidates_per_user':200,'recommendations_per_user':12,'completed_utc':now()})
    print('COMPLETE: 18 real training runs, 9 audited combinations, matching mentor table',flush=True)

if __name__=='__main__':
    try:
        main()
    except Exception:
        import traceback
        (E/'failure_traceback.txt').write_text(traceback.format_exc())
        raise
