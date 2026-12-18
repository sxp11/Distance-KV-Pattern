"""Run one model/method short-input check using its own historical decode runner."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from release_paths import resolve_path
from launch import environment

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True,choices=['llama3.1','qwen2.5'])
    p.add_argument('--method',required=True,choices=['dense','distance_kv_pattern','duoattention','streamingllm','moa','kvzip'])
    p.add_argument('--model-path',required=True,type=Path)
    p.add_argument('--output-dir',required=True,type=Path)
    args=p.parse_args()
    import torch
    if not torch.cuda.is_available():p.error('CUDA GPU unavailable; this is not a CPU validation.')
    cfg=json.loads((args.model_path/'config.json').read_text())
    if args.method=='moa':
        if cfg.get('num_key_value_heads')!=cfg.get('num_attention_heads'):
            p.error('MoA requires the converted MHA model, not native GQA weights.')
        from flashinfer import moa_prefill,moa_decode
        assert callable(moa_prefill) and callable(moa_decode)
    elif cfg.get('num_key_value_heads')==cfg.get('num_attention_heads'):
        p.error('This Llama3.1/Qwen2.5 native-method check requires original GQA weights.')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    runner=ROOT/'efficiency'/args.model/args.method/'run.py'
    command=[sys.executable,str(runner),'--model-path',str(args.model_path),'--lengths','4096','--repetitions','1','--output-dir',str(args.output_dir)]
    if args.method=='distance_kv_pattern':
        model,pattern=('llama31_8b_128k','budget20_original_data_step0132.pt') if args.model=='llama3.1' else ('qwen25_7b_128k','budget20_step0080.pt')
        command+=['--pattern-path',str(ROOT/'distance_kv_pattern/models'/model/'patterns'/pattern)]
    with (args.output_dir/'run.log').open('w') as log:
        status=subprocess.call(command,cwd=ROOT,env=environment(),stdout=log,stderr=subprocess.STDOUT)
    result={'model':args.model,'method':args.method,'exit_code':status,'command':command,'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,'torch_cuda':torch.version.cuda,'success':False}
    if status==0:
        raw=args.output_dir/'raw.jsonl'
        rows=[json.loads(x) for x in raw.read_text().splitlines() if x.strip()] if raw.exists() else []
        result['success']=len(rows)==1 and rows[0]['kv_cache_bytes']>0 and rows[0]['elapsed_seconds']>0
        if rows:result['runner_metadata']=rows[0]
    (args.output_dir/'smoke_status.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'model':args.model,'method':args.method,'success':result['success'],'log':str(args.output_dir/'run.log')}))
    return 0 if result['success'] else 1
if __name__=='__main__':raise SystemExit(main())
