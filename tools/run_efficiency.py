"""Run one supplemental model/method in its installed environment."""
import argparse
from pathlib import Path
import subprocess
import sys
from launch import ROOT, environment

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',choices=('single','multi'),required=True)
    parser.add_argument('--model',choices=('llama3.1','qwen2.5'),required=True)
    parser.add_argument('--method',choices=('dense','distance_kv_pattern','streamingllm','duoattention','moa','kvzip','kvzip_context_dependent'),required=True)
    args,extra=parser.parse_known_args()
    if extra[:1]==['--']:extra=extra[1:]
    if args.experiment=='single':
        script=ROOT/'efficiency'/args.model/args.method/'run_e2e.py'
    else:
        script=ROOT/'efficiency/multi_request/run.py'
        extra=['--model',args.model,'--method',args.method,*extra]
    return subprocess.call([sys.executable,str(script),*extra],cwd=ROOT,env=environment())

if __name__=='__main__':raise SystemExit(main())
