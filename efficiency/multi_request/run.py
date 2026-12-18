"""Time fixed real SCBench samples with the original method searchers."""
from pathlib import Path
import argparse
import gc
import importlib
import inspect
import json
import os
import statistics
import sys

import torch
import transformers
from prepare_samples import prepare_example
from scbench_runtime import DATA_NAME_TO_MAX_NEW_TOKENS
from timing import QueryTimer

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
sys.path.insert(0,str(PROJECT))
from release_paths import resolve_path


def save(rows,out):
    with (out/'raw.jsonl').open('w') as target:
        for row in rows:
            target.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n')
    groups={}
    for row in rows:
        groups.setdefault((row['target_context_tokens'],row['query_number']),[]).append(row)
    result=[]
    for (length,query),items in sorted(groups.items()):
        result.append({'target_context_tokens':length,'query_number':query,'sample_id':items[0]['sample_id'],'task':items[0]['task'],'context_prefix_tokens':items[0]['context_prefix_tokens'],'repetitions':len(items),'aggregation':'median','cumulative_seconds':statistics.median(r['cumulative_seconds'] for r in items),'actual_output_tokens':statistics.median(r['actual_output_tokens'] for r in items),'cumulative_output_tokens':statistics.median(r['cumulative_output_tokens'] for r in items),'peak_allocated_bytes_through_query':statistics.median(r['peak_allocated_bytes_through_query'] for r in items)})
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',choices=('llama3.1','qwen2.5'),required=True)
    parser.add_argument('--method',choices=('dense','distance_kv_pattern','streamingllm','duoattention','moa','kvzip','kvzip_context_dependent'),required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--model-root',type=Path,default=None)
    parser.add_argument('--repetitions',type=int,default=3)
    parser.add_argument('--warmup-runs',type=int,default=1)
    parser.add_argument('--sample-limit',type=int,default=0)
    args=parser.parse_args()
    args.output_dir=args.output_dir.resolve()
    plan=json.loads((HERE/'prepared_samples.json').read_text())
    if plan['status']!='intact_samples_and_formatted_lengths_validated_no_truncation':
        raise RuntimeError('Samples must pass complete-prompt length validation first')
    if args.model_root is not None:
        os.environ['MODELS_ROOT']=str(args.model_root)
    os.environ['KVZIP_LLAMA31_MODEL_PATH']=resolve_path('models/Meta-Llama-3.1-8B-Instruct')
    os.environ['KVZIP_QWEN25_MODEL_PATH']=resolve_path('models/Qwen2.5-7B-Instruct')
    short='llama31' if args.model=='llama3.1' else 'qwen25'
    native=Path(resolve_path('models/'+('Meta-Llama-3.1-8B-Instruct' if short=='llama31' else 'Qwen2.5-7B-Instruct')))
    module=importlib.import_module(f'adapters.{short}.{args.method}')
    signature=inspect.signature(module.load_model)
    kwargs={}
    if 'model_name' in signature.parameters: kwargs['model_name']=str(native)
    if 'max_seq_length' in signature.parameters: kwargs['max_seq_length']=plan['max_model_sequence_length']
    if 'pattern_path' in signature.parameters:
        folder='llama31_8b_128k' if short=='llama31' else 'qwen25_7b_128k'
        pattern='budget20_original_data_step0132.pt' if short=='llama31' else 'budget20_step0080.pt'
        kwargs['pattern_path']=str(PROJECT/'distance_kv_pattern/models'/folder/'patterns'/pattern)
    if args.method.startswith('kvzip'):
        os.chdir(module.KVZIP_ROOT)
    searcher,tokenizer=module.load_model(**kwargs)
    timer=QueryTimer(searcher)
    model=searcher.model
    metadata={'model_id':args.model,'method':args.method,'gpu_name':torch.cuda.get_device_name(),'dtype':str(model.dtype),'torch_version':torch.__version__,'cuda_version':torch.version.cuda,'flow':'original project SCBench multi-turn/golden-context cache reuse','model_sequence_limit':plan['max_model_sequence_length']}
    metadata['transformers_version']=transformers.__version__
    args.output_dir.mkdir(parents=True,exist_ok=True)
    samples=plan['samples'][:args.sample_limit] if args.sample_limit else plan['samples']
    rows=[]
    try:
        for sample in samples:
            example=json.loads((HERE/sample['sample_file']).read_text(encoding='utf-8'))
            encoded,first_ids,query_start,lengths=prepare_example(example,sample['dataset'],tokenizer,plan['max_queries'])
            if lengths!=sample['formatted_lengths'][args.model]:
                raise RuntimeError('Current model tokenizer/formatted input differs from the fixed sample validation')
            encoded['prompts'][0]=first_ids
            cap=DATA_NAME_TO_MAX_NEW_TOKENS[sample['dataset']]
            for rep in range(-args.warmup_runs,args.repetitions):
                output,measurements=timer.run(encoded,query_start,cap)
                if rep>=0:
                    for turn in measurements['queries']:
                        rows.append({**metadata,'target_context_tokens':sample['target_context_tokens'],'task':sample['dataset'],'sample_id':sample['id'],'sample_line_index':sample['line_index'],'repetition':rep,**lengths,**{k:v for k,v in measurements.items() if k!='queries'},**turn})
                    save(rows,args.output_dir)
                    print('MULTI_REQUEST_REPETITION_COMPLETE',sample['target_context_tokens'],rep,flush=True)
                del output
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        timer.restore()


if __name__=='__main__':
    main()
