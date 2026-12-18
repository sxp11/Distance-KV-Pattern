"""Resolve model and data paths in configuration files."""
import argparse
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from release_paths import resolve_path

def resolved(value):
    if isinstance(value,str): return resolve_path(value)
    if isinstance(value,list): return [resolved(v) for v in value]
    if isinstance(value,dict): return {k:resolved(v) for k,v in value.items()}
    return value

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',type=Path,default=ROOT/'.runtime_configs')
    args=p.parse_args()
    paths=list((ROOT/'distance_kv_pattern/models').glob('*/configs/*.json'))
    paths+=list((ROOT/'distance_kv_pattern/ablation/configs').rglob('*.json'))
    paths+=list((ROOT/'data').rglob('config*.json'))
    for source in paths:
        target=args.output_root/source.relative_to(ROOT)
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(json.dumps(resolved(json.loads(source.read_text())),indent=2)+'\n')
    # Original LongBench loads this shared map directly; create its runtime map in place.
    path=ROOT/'benchmark/LongBench/config/model2path.json'
    model_map={
      'Llama-3.1-8B-Instruct':resolve_path('models/Meta-Llama-3.1-8B-Instruct'),
      'Qwen2.5-7B-Instruct':resolve_path('models/Qwen2.5-7B-Instruct'),
      'llama2-32k-instruct':resolve_path('models/Llama-2-7B-32K-Instruct'),
    }
    path.write_text(json.dumps(model_map,indent=2)+'\n')
    print('Runtime configs:',args.output_root)
if __name__=='__main__':main()
