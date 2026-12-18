"""Prepare benchmark task data."""
import argparse
import json
from pathlib import Path
import zipfile

LONG_TASKS=['narrativeqa','qasper','multifieldqa_en','multifieldqa_zh','hotpotqa','2wikimqa','musique','dureader','gov_report','qmsum','multi_news','vcsum','trec','triviaqa','samsum','lsht','passage_count','passage_retrieval_en','passage_retrieval_zh','lcc','repobench-p']
SC_TASKS=['scbench_repoqa','scbench_repoqa_and_kv','scbench_summary_with_needles','scbench_summary','scbench_prefix_suffix','scbench_kv','scbench_qa_chn','scbench_qa_eng','scbench_choice_eng','scbench_many_shot','scbench_mf','scbench_vt']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='benchmark',required=True)
    lb=sub.add_parser('longbench');lb.add_argument('--zip',type=Path,required=True);lb.add_argument('--output-dir',type=Path,required=True)
    sc=sub.add_parser('scbench');sc.add_argument('--revision',required=True);sc.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    if args.benchmark=='longbench':
        with zipfile.ZipFile(args.zip) as z:
            for task in LONG_TASKS:
                names=[n for n in z.namelist() if Path(n).name==task+'.jsonl']
                if len(names)!=1:raise ValueError('Expected exactly one original JSONL for '+task)
                target=args.output_dir/(task+'.jsonl')
                with target.open('xb') as out:out.write(z.read(names[0]))
    else:
        from datasets import load_dataset
        for task in SC_TASKS:
            target=args.output_dir/(task+'.jsonl')
            if target.exists():raise FileExistsError(target)
            dataset=load_dataset('microsoft/SCBench',task,split='test',revision=args.revision)
            with target.open('x',encoding='utf-8') as out:
                for row in dataset:out.write(json.dumps(row,ensure_ascii=False)+'\n')
        (args.output_dir/'DATA_SOURCE.json').write_text(json.dumps({'repository':'microsoft/SCBench','revision':args.revision,'split':'test','historical_revision_confirmed':False},indent=2)+'\n')
    print('Prepared task files:',args.output_dir)
if __name__=='__main__':main()
