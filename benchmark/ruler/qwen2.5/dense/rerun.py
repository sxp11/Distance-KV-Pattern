"""Verified static-YaRN Dense rerun on the exact historical RULER prompts.

Commands: verify, smoke, run, status. `run` starts independent GPU workers selected by --gpus.
Historical results are never overwritten; completed samples are committed.
"""
import argparse
import fcntl
import hashlib
import json
import importlib.metadata
import os
from pathlib import Path
import runpy
import signal
import sqlite3
import subprocess
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[3]
RULER=PROJECT/'benchmark'/'ruler'/'scripts'
ROOT=Path(os.environ.get('QWEN_DENSE_RUN_DIR', str(PROJECT/'results'/'qwen25_dense_yarn')))
MODEL=Path(os.environ.get('QWEN25_MODEL_PATH', str(PROJECT/'models'/'Qwen2.5-7B-Instruct')))
OUT=ROOT/'results'/'dense_yarn_verified_v1'
LENGTHS=(131072,65536,32768,16384,8192,4096)
TASKS=('niah_single_1','niah_single_2','niah_single_3','niah_multikey_1','niah_multikey_2','niah_multikey_3','niah_multivalue','niah_multiquery','vt','cwe','fwe','qa_1','qa_2')
YARN={'factor':4.0,'original_max_position_embeddings':32768,'type':'yarn'}

def atomic_json(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
    tmp.replace(path)

def file_hash(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def budgets():
    import yaml
    tasks=yaml.safe_load((RULER/'synthetic.yaml').read_text())
    base=runpy.run_path(str(RULER/'data'/'synthetic'/'constants.py'))['TASKS']
    return {t:base[tasks[t]['task']]['tokens_to_generate'] for t in TASKS}

class Dense:
    def __init__(self):
        import torch,transformers,flash_attn
        from transformers import AutoConfig,AutoModelForCausalLM,AutoTokenizer
        from transformers.modeling_rope_utils import _compute_yarn_parameters
        assert transformers.__version__=='4.45.0'
        torch.manual_seed(42)
        self.tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
        cfg=AutoConfig.from_pretrained(MODEL,local_files_only=True)
        assert cfg.max_position_embeddings==32768
        assert cfg.rope_theta==1000000.0
        cfg.rope_scaling=dict(YARN)
        # Load explicitly: do not use pipeline(model=path, config=cfg).
        self.model=AutoModelForCausalLM.from_pretrained(
            MODEL,config=cfg,local_files_only=True,torch_dtype=torch.bfloat16,
            attn_implementation='flash_attention_2',low_cpu_mem_usage=True,
        ).to('cuda').eval()
        actual=self.model.config.rope_scaling
        assert actual.get('rope_type',actual.get('type'))=='yarn'
        assert actual['factor']==4.0
        assert self.model.config._attn_implementation=='flash_attention_2'
        rotary=self.model.model.rotary_emb
        assert rotary.rope_type=='yarn',rotary.rope_type
        expected,scale=_compute_yarn_parameters(self.model.config,torch.device('cpu'))
        torch.testing.assert_close(rotary.inv_freq.detach().float().cpu(),expected.float(),rtol=1e-6,atol=1e-10)
        assert abs(float(rotary.attention_scaling)-scale)<1e-10
        self.identity={
            'protocol':'qwen25_ruler_dense_verified_yarn_v1',
            'torch':torch.__version__,'transformers':transformers.__version__,
            'flash_attn':flash_attn.__version__,'cuda':torch.version.cuda,
            'gpu':torch.cuda.get_device_name(),'python':sys.version,
            'model_path':str(MODEL),'source_config_sha256':file_hash(MODEL/'config.json'),
            'tokenizer_sha256':file_hash(MODEL/'tokenizer.json'),
            'generation_config_sha256':file_hash(MODEL/'generation_config.json'),
            'weight_index_sha256':file_hash(MODEL/'model.safetensors.index.json'),
            'runner_sha256':file_hash(__file__),
            'effective_rope_scaling':dict(actual),'rotary_type':rotary.rope_type,
            'rotary_attention_scaling':float(rotary.attention_scaling),
            'rotary_inv_freq':rotary.inv_freq.detach().float().cpu().tolist(),
            'attention_backend':self.model.config._attn_implementation,
            'effective_model_config':self.model.config.to_dict(),
            'effective_generation_config':self.model.generation_config.to_dict(),
            'do_sample':False,'repetition_penalty':1.0,
        }

    def predict(self,prompt,max_new_tokens):
        import torch
        inputs=self.tokenizer(prompt,return_tensors='pt').to(self.model.device)
        count=inputs.input_ids.shape[-1]
        torch.cuda.synchronize()
        start=time.perf_counter()
        with torch.inference_mode():
            ids=self.model.generate(**inputs,max_new_tokens=max_new_tokens,
                do_sample=False,repetition_penalty=1.0,temperature=0.0,
                top_k=32,top_p=1.0,num_logits_to_keep=1)
        torch.cuda.synchronize()
        text=self.tokenizer.decode(ids[0,count:],skip_special_tokens=True,clean_up_tokenization_spaces=True)
        return text,{'input_tokens':count,'generated_tokens':ids.shape[-1]-count,
                     'generation_seconds':time.perf_counter()-start}

def score(directory):
    scorer=RULER/'eval'/'evaluate.py'
    subprocess.run([sys.executable,str(scorer),'--data_dir',str(directory),'--benchmark','synthetic'],check=True,
                   env={**os.environ,'PYTHONPATH':str(RULER)})

def task_run(llm,length,task):
    source=ROOT/'data'/str(length)/task/'test.jsonl'
    manifest=json.loads((ROOT/'data_manifest.json').read_text())
    relative=f'{length}/{task}/test.jsonl'
    expected=manifest[relative]['sha256']
    assert file_hash(source)==expected,'Frozen input hash mismatch'
    target=OUT/str(length)/task
    target.mkdir(parents=True,exist_ok=True)
    config={'model':llm.identity,'input_sha256':expected,'length':length,'task':task,'max_new_tokens':budgets()[task]}
    db=sqlite3.connect(target/'predictions.sqlite3',isolation_level=None)
    try:
        db.execute('PRAGMA synchronous=FULL')
        db.execute('PRAGMA locking_mode=EXCLUSIVE')
        db.execute('CREATE TABLE IF NOT EXISTS config (value TEXT NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS predictions (id INTEGER PRIMARY KEY, row TEXT NOT NULL)')
        serialized=json.dumps(config,sort_keys=True)
        existing=db.execute('SELECT value FROM config').fetchone()
        if existing is None: db.execute('INSERT INTO config VALUES (?)',(serialized,))
        elif existing[0]!=serialized: raise RuntimeError('Saved task configuration differs; refusing to mix runs')
        atomic_json(target/'run_config.json',config)
        done={x[0] for x in db.execute('SELECT id FROM predictions')}
        n=0
        with source.open(encoding='utf-8') as f:
            for number,line in enumerate(f):
                n+=1
                if number in done: continue
                item=json.loads(line)
                prompt=item['input']
                assert hashlib.sha256(prompt.encode()).hexdigest()==item['input_sha256']
                pred,timing=llm.predict(prompt,budgets()[task])
                assert timing['input_tokens']+budgets()[task]<=length,(length,task,timing)
                row={'index':item['index'],'input':'','pred':pred,'outputs':item['outputs'],
                     'others':item.get('others',{}),'truncation':item.get('truncation',-1),
                     'length':item.get('length',-1),'source_sample_number':number,
                     'input_sha256':item['input_sha256'],**timing}
                db.execute('INSERT INTO predictions VALUES (?,?)',(number,json.dumps(row,ensure_ascii=False)))
                done.add(number)
                atomic_json(target/'progress.json',{'saved':len(done),'expected':500,'length':length,'task':task,'last':timing})
                if len(done)%10==0: print(f'{length}/{task}: {len(done)}/500 saved',flush=True)
        assert n==500 and done==set(range(500))
        temp=target/f'{task}.jsonl.tmp'
        with temp.open('w',encoding='utf-8') as out:
            for row, in db.execute('SELECT row FROM predictions ORDER BY id'): out.write(row+'\n')
        temp.replace(target/f'{task}.jsonl')
        score(target)
        atomic_json(target/'complete.json',{'samples':500,'length':length,'task':task,'input_sha256':expected})
    finally: db.close()

def queue_db():
    db=sqlite3.connect(OUT/'queue.sqlite3',timeout=60,isolation_level=None)
    db.execute('CREATE TABLE IF NOT EXISTS tasks (length INTEGER,task TEXT,priority INTEGER,status TEXT,worker INTEGER,error TEXT,PRIMARY KEY(length,task))')
    return db

def worker(gpu):
    os.environ['CUDA_VISIBLE_DEVICES']=str(gpu)
    llm=Dense()
    atomic_json(OUT/f'worker{gpu}_runtime.json',llm.identity)
    db=queue_db()
    while True:
        db.execute('BEGIN IMMEDIATE')
        row=db.execute("SELECT length,task FROM tasks WHERE status='pending' ORDER BY priority LIMIT 1").fetchone()
        if row is None:
            db.execute('COMMIT');break
        length,task=row
        db.execute("UPDATE tasks SET status='running',worker=? WHERE length=? AND task=?",(gpu,length,task))
        db.execute('COMMIT')
        try:
            print('START',length,task,flush=True)
            task_run(llm,length,task)
            db.execute("UPDATE tasks SET status='complete' WHERE length=? AND task=?",(length,task))
        except BaseException:
            error=traceback.format_exc()
            db.execute("UPDATE tasks SET status='failed',error=? WHERE length=? AND task=?",(error,length,task))
            print(error,flush=True)
            raise
    db.close()

def run(gpus):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'manager.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        signature={
            'protocol':'qwen25_ruler_dense_verified_yarn_v1',
            'runner_sha256':file_hash(__file__),
            'input_manifest_sha256':file_hash(ROOT/'data_manifest.json'),
            'model_files':{name:file_hash(MODEL/name) for name in ('config.json','generation_config.json','tokenizer.json','model.safetensors.index.json')},
            'packages':{name:importlib.metadata.version(name) for name in ('torch','transformers','flash-attn','tokenizers','safetensors')},
            'yarn':YARN,'lengths':list(LENGTHS),'tasks':list(TASKS),'budgets':budgets(),
        }
        saved=OUT/'run_signature.json'
        if saved.exists() and json.loads(saved.read_text())!=signature:
            raise RuntimeError('Global run signature changed; refusing to mix old and new task results')
        atomic_json(saved,signature)
        db=queue_db()
        for i,(length,task) in enumerate((n,t) for n in LENGTHS for t in TASKS):
            done=(OUT/str(length)/task/'complete.json').is_file()
            db.execute('INSERT OR REPLACE INTO tasks VALUES (?,?,?,?,NULL,NULL)',(length,task,i,'complete' if done else 'pending'))
        logs=[];processes=[]
        def interrupted(signum, frame): raise SystemExit(128+signum)
        handlers={sig:signal.signal(sig,interrupted) for sig in (signal.SIGTERM,signal.SIGINT)}
        try:
            for gpu in range(gpus):
                log=(OUT/f'worker{gpu}.log').open('a',buffering=1)
                logs.append(log)
                processes.append(subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'worker','--gpu',str(gpu)],stdout=log,stderr=subprocess.STDOUT))
            rc=[p.wait() for p in processes]
        finally:
            for proc in processes:
                if proc.poll() is None:proc.terminate()
            for proc in processes:
                try:proc.wait(timeout=30)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
            for log in logs:log.close()
            for sig,handler in handlers.items():signal.signal(sig,handler)
        counts=dict(db.execute('SELECT status,COUNT(*) FROM tasks GROUP BY status'))
        atomic_json(OUT/'manager_summary.json',{'exit_codes':rc,'tasks':counts})
        if any(rc) or counts.get('complete',0)!=78: raise SystemExit(1)

def verify():
    import torch,flash_attn
    from flash_attn import flash_attn_func
    assert torch.cuda.device_count()==4
    checks=[]
    for gpu in range(4):
        torch.cuda.set_device(gpu)
        torch.manual_seed(42)
        q=torch.randn(1,64,28,128,device='cuda',dtype=torch.bfloat16)
        k=torch.randn(1,64,4,128,device='cuda',dtype=torch.bfloat16)
        v=torch.randn_like(k)
        actual=flash_attn_func(q,k,v,causal=True)
        ref=torch.nn.functional.scaled_dot_product_attention(q.transpose(1,2).float(),k.repeat_interleave(7,dim=2).transpose(1,2).float(),v.repeat_interleave(7,dim=2).transpose(1,2).float(),is_causal=True).transpose(1,2)
        torch.testing.assert_close(actual.float(),ref,rtol=.03,atol=.03)
        checks.append({'gpu':gpu,'name':torch.cuda.get_device_name(gpu),'gqa_max_abs_error':float((actual.float()-ref).abs().max())})
    atomic_json(ROOT/'checks'/'four_gpu_attention.json',checks)
    print(json.dumps(checks,indent=2),flush=True)

def smoke():
    llm=Dense()
    atomic_json(ROOT/'checks'/'loaded_model_runtime.json',llm.identity)
    results=[]
    for length,task in ((4096,'niah_single_1'),(4096,'niah_multikey_2'),(131072,'niah_single_2')):
        source=ROOT/'data'/str(length)/task/'test.jsonl'
        item=json.loads(source.open(encoding='utf-8').readline())
        pred,timing=llm.predict(item['input'],budgets()[task])
        assert timing['input_tokens']+budgets()[task]<=length
        results.append({'length':length,'task':task,'pred':pred,'outputs':item['outputs'],**timing})
        print('SMOKE',json.dumps(results[-1]),flush=True)
    atomic_json(ROOT/'checks'/'smoke_predictions.json',results)

def prepare_inputs(source_dir):
    """Freeze existing RULER test inputs; inference and scoring are unchanged."""
    manifest={}
    source_dir=Path(source_dir)
    for length in LENGTHS:
        for task in TASKS:
            source=source_dir/str(length)/task/'test.jsonl'
            target=ROOT/'data'/str(length)/task/'test.jsonl'
            target.parent.mkdir(parents=True,exist_ok=True)
            temp=target.with_suffix('.tmp')
            count=0
            with source.open(encoding='utf-8') as f,temp.open('w',encoding='utf-8',newline='\n') as out:
                for number,line in enumerate(f):
                    item=json.loads(line)
                    row={k:v for k,v in item.items() if k!='pred'}
                    row['source_sample_number']=number
                    row['input_sha256']=hashlib.sha256(item['input'].encode()).hexdigest()
                    out.write(json.dumps(row,ensure_ascii=False)+'\n')
                    count+=1
            assert count==500,(length,task,count)
            temp.replace(target)
            manifest[f'{length}/{task}/test.jsonl']={'sha256':file_hash(target),'rows':count,'bytes':target.stat().st_size}
    atomic_json(ROOT/'data_manifest.json',manifest)
    print('Prepared 78 frozen inputs / 39000 samples')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','verify','smoke','run','worker','status'])
    p.add_argument('--gpus',type=int,default=4)
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--input-dir',type=Path,default=PROJECT/'data'/'ruler'/'qwen2.5')
    args=p.parse_args()
    if args.command=='prepare': prepare_inputs(args.input_dir)
    elif args.command=='verify': verify()
    elif args.command=='smoke': smoke()
    elif args.command=='run':run(args.gpus)
    elif args.command=='worker':worker(args.gpu)
    elif args.command=='status':
        if not (OUT/'queue.sqlite3').exists(): print('Formal evaluation not started');return
        with queue_db() as db:
            print(json.dumps(dict(db.execute('SELECT status,COUNT(*) FROM tasks GROUP BY status'))))
            print(list(db.execute("SELECT length,task,worker FROM tasks WHERE status='running'")))

if __name__=='__main__':main()
