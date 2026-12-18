"""Timing additions for the original fixed-token efficiency workload."""
import json
from pathlib import Path
import statistics
import time

import torch


def continuation_tokens(input_ids, start, count):
    """Preserve the saved sequence; only extend a missing suffix deterministically."""
    available=input_ids[start:start+count]
    if available.numel()==count:
        return available
    missing=count-available.numel()
    return torch.cat((available,input_ids.repeat((missing+input_ids.numel()-1)//input_ids.numel())[:missing]))


class RequestTimer:
    def __init__(self):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.start=self.previous=time.perf_counter()
        self.stages={}
        self.prefix_peak=0
        self.prefix_reserved_peak=0

    def mark(self, stage):
        torch.cuda.synchronize()
        now=time.perf_counter()
        self.stages[stage+'_seconds']=now-self.previous
        self.previous=now

    def save_prefix_peak(self):
        self.prefix_peak=torch.cuda.max_memory_allocated()
        self.prefix_reserved_peak=torch.cuda.max_memory_reserved()

    def decode(self, step, tokens, checkpoints, cache_state):
        self.mark('decode_setup')
        start=time.perf_counter()
        points=set(checkpoints)
        records=[]
        for index,token in enumerate(tokens,1):
            step(token)
            if index in points:
                torch.cuda.synchronize()
                now=time.perf_counter()
                elapsed=now-start
                decode_peak=torch.cuda.max_memory_allocated()
                record={
                    **self.stages,
                    'measured_decode_tokens':index,
                    'decode_seconds':elapsed,
                    'elapsed_seconds':elapsed,
                    'decode_ms_per_token':elapsed*1000/index,
                    'end_to_end_seconds':now-self.start,
                    'decode_peak_allocated_bytes':decode_peak,
                    'full_pipeline_peak_allocated_bytes':max(self.prefix_peak,decode_peak),
                    'full_pipeline_peak_reserved_bytes':max(self.prefix_reserved_peak,torch.cuda.max_memory_reserved()),
                    'prefill_through_warmup_peak_allocated_bytes':self.prefix_peak,
                    'timing_mode':'synchronized_host_wall_time_fixed_token_forward',
                    'end_to_end_includes_warmup':True,
                    'end_to_end_excludes':'model loading, pattern/model initialization, file reading, input transfer, external compilation/preflight',
                    'checkpoint_observation_policy':'One continuous decode; later checkpoints include earlier checkpoint observation overhead.',
                    **cache_state(),
                }
                record['timing_accounting_residual_seconds']=record['end_to_end_seconds']-sum(self.stages.values())-elapsed
                records.append(record)
        if len(records)!=len(checkpoints):
            raise RuntimeError(f'Incomplete decode checkpoints: {len(records)} / {len(checkpoints)}')
        return records


def write_supplemental_results(records, output_dir):
    output_dir=Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    with (output_dir/'raw.jsonl').open('w') as out:
        for row in records:
            out.write(json.dumps(row,sort_keys=True)+'\n')
    groups={}
    for row in records:
        groups.setdefault((row['decode_start_length'],row['measured_decode_tokens']),[]).append(row)
    summaries=[]
    for (length,tokens),rows in sorted(groups.items()):
        summary={'decode_start_length':length,'measured_decode_tokens':tokens,'repetitions':len(rows),'aggregation':'median'}
        numeric_keys=set.intersection(*(set(k for k,v in row.items() if isinstance(v,(int,float)) and not isinstance(v,bool)) for row in rows))
        for key in sorted(numeric_keys-{'repetition','decode_start_length','measured_decode_tokens'}):
            summary[key]=statistics.median(row[key] for row in rows)
        for key in ('method','method_config','model_id','gpu_name','dtype','attention_backend','compression_accounting'):
            if key in rows[0]:
                summary[key]=rows[0][key]
        summaries.append(summary)
    (output_dir/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
