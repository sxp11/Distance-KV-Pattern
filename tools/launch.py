"""Launch an entrypoint with configured import paths."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]

def environment():
    env=os.environ.copy()
    additions=[ROOT,ROOT/'distance_kv_pattern/src',ROOT/'moa',
      ROOT/'duo_attention/src',ROOT/'duo_attention/upstream/duo-attention',
      ROOT/'duo_attention/dependencies/tensor_parallel/src',
      ROOT/'streaming_llm/src',ROOT/'streaming_llm/upstream/streaming-llm']
    env['PYTHONPATH']=os.pathsep.join(map(str,additions))+os.pathsep+env.get('PYTHONPATH','')
    return env

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cwd',type=Path,default=ROOT)
    p.add_argument('script',type=Path)
    p.add_argument('args',nargs=argparse.REMAINDER)
    args=p.parse_args()
    script=args.script if args.script.is_absolute() else ROOT/args.script
    if not script.is_file():p.error('Entrypoint is missing: '+str(script))
    argv=args.args[1:] if args.args[:1]==['--'] else args.args
    return subprocess.call([sys.executable,str(script),*argv],cwd=args.cwd,env=environment())
if __name__=='__main__':raise SystemExit(main())
