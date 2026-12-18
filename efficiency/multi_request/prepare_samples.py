"""Validate intact selected samples with original SCBench chat templates."""
from pathlib import Path
import argparse
import copy
import json
import os
import sys

from transformers import AutoTokenizer
from scbench_runtime import DATA_NAME_TO_MAX_NEW_TOKENS, create_multiturn_prompt, get_query_start

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
sys.path.insert(0,str(PROJECT))
from release_paths import resolve_path


def prepare_example(example,task,tokenizer,max_queries=5):
    example={**example,'multi_turns':example['multi_turns'][:max_queries]}
    encoded=create_multiturn_prompt(example,data_name=task,tok=tokenizer,use_chat_template=True,disable_golden_context=False)
    text=encoded['prompts'][0]
    ids=tokenizer.encode(text)
    start=get_query_start(task,example,text,ids,ids,tokenizer)
    later=[len(tokenizer.encode(prompt,add_special_tokens=False)) for prompt in encoded['prompts'][1:]]
    cap=DATA_NAME_TO_MAX_NEW_TOKENS[task]
    caps=[cap[encoded['task'][i]] if isinstance(cap,dict) else cap for i in range(len(encoded['prompts']))]
    return encoded,ids,start,{
        'raw_context_tokens':len(tokenizer.encode(str(example.get('context',example.get('input'))),add_special_tokens=False)),
        'context_prefix_tokens':start,
        'first_prompt_total_tokens':len(ids),
        'first_query_tokens':len(ids)-start,
        'later_prompt_tokens':later,
        'max_output_tokens_per_query':caps,
        'conservative_total_token_bound':len(ids)+sum(later)+sum(caps),
    }



def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--project-root',type=Path,default=HERE.parents[1])
    parser.add_argument('--data-root',type=Path,default=PROJECT/'data/scbench')
    parser.add_argument('--model-root',type=Path,default=None)
    args=parser.parse_args()
    plan=json.loads((HERE/'samples.json').read_text())
    if args.model_root is not None:
        os.environ['MODELS_ROOT']=str(args.model_root)
    tokenizers={model:AutoTokenizer.from_pretrained(resolve_path('models/'+name),local_files_only=True) for model,name in [('llama3.1','Meta-Llama-3.1-8B-Instruct'),('qwen2.5','Qwen2.5-7B-Instruct')]}
    selected_dir=HERE/'selected_samples'
    selected_dir.mkdir(exist_ok=True)
    for sample in plan['samples']:
        path=args.data_root/(sample['dataset']+'.jsonl')
        with path.open(encoding='utf-8') as source:
            example=next(json.loads(line) for index,line in enumerate(source) if index==sample['line_index'])
        if example.get('id',sample['line_index'])!=sample['id']:
            raise RuntimeError('Sample ID differs from fixed selection')
        sample['formatted_lengths']={}
        for model,tokenizer in tokenizers.items():
            encoded,ids,start,metadata=prepare_example(example,sample['dataset'],tokenizer,plan['max_queries'])
            if metadata['raw_context_tokens']!=sample['context_tokens'][model]:
                raise RuntimeError('Context token count differs from length statistics')
            if metadata['conservative_total_token_bound']>plan['max_model_sequence_length']:
                raise RuntimeError(f'Intact sample exceeds safe model context budget: {model}, {sample["id"]}, {metadata}')
            sample['formatted_lengths'][model]=metadata
        name=f'{sample["target_context_tokens"]}_{sample["dataset"]}_{sample["line_index"]}.json'
        (selected_dir/name).write_text(json.dumps(example,ensure_ascii=False)+'\n',encoding='utf-8')
        sample['sample_file']='selected_samples/'+name
    plan['status']='intact_samples_and_formatted_lengths_validated_no_truncation'
    (HERE/'prepared_samples.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(plan,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
