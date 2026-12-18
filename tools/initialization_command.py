"""Print or execute the original model-specific four-round initialization command."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
from launch import environment
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True,choices=['llama2_7b_32k','llama31_8b_128k','qwen25_7b_128k'])
    p.add_argument('--run',action='store_true',help='Without this option only print the command.')
    args=p.parse_args()
    config=ROOT/'.runtime_configs/distance_kv_pattern/models'/args.model/'configs/initialization.json'
    cfg=json.loads(config.read_text())
    manifests=[str(Path(cfg['manifest_root'])/value/f"n{cfg['needle_count']}"/template.lower()/f"round_{rnd:03d}.jsonl") for rnd in cfg['coverage_rounds'] for value in cfg['value_types'] for template in cfg['template_ids']]
    missing=[f for f in manifests if not Path(f).is_file()]
    if missing:p.error('Generate the model-specific manifests first; missing '+str(len(missing))+' files.')
    command=[sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node',str(cfg['world_size']),str(ROOT/'distance_kv_pattern/models'/args.model/'initialization/collect.py'),'--model-name-or-path',cfg['model_name_or_path'],'--manifest-paths',*manifests,'--output-dir',str(Path(cfg['active_artifact']).parent),'--value-types',*cfg['value_types'],'--needle-count',str(cfg['needle_count']),'--template-ids',*cfg['template_ids'],'--retrieval-k',str(cfg['retrieval_k']),'--top-q',str(cfg['top_q']),'--master-seed',str(cfg['master_seed']),'--torch-dtype',cfg['torch_dtype'],'--attn-implementation',cfg['attn_implementation']]
    print(shlex.join(command),flush=True)
    if args.run:return subprocess.call(command,cwd=ROOT,env=environment())
    return 0
if __name__=='__main__':raise SystemExit(main())
