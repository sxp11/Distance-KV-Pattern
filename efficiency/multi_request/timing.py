"""Observe the original SCBench searcher without replacing its cache logic."""
import time
import torch


class QueryTimer:
    def __init__(self,searcher):
        self.searcher=searcher
        self.original={}
        self.records=[]
        self.start=None
        hooks=('_first_turn','_later_turn') if hasattr(searcher,'_first_turn') else ('_decode',)
        for name in hooks:
            original=getattr(searcher,name)
            self.original[name]=original
            setattr(searcher,name,self.make_hook(name,original))

    def make_hook(self,name,original):
        def observed(*args,**kwargs):
            input_ids=args[0] if args else kwargs['input_ids']
            torch.cuda.synchronize()
            begin=time.perf_counter()
            result=original(*args,**kwargs)
            torch.cuda.synchronize()
            end=time.perf_counter()
            count=int(result.shape[-1]-input_ids.shape[-1])
            self.records.append({
                'query_number':len(self.records)+1,
                'original_searcher_entry':name,
                'input_tokens_this_call':int(input_ids.shape[-1]),
                'actual_output_tokens':count,
                'query_execution_seconds':end-begin,
                'cumulative_seconds':end-self.start,
                'peak_allocated_bytes_through_query':torch.cuda.max_memory_allocated(),
                'peak_reserved_bytes_through_query':torch.cuda.max_memory_reserved(),
            })
            return result
        return observed

    def run(self,encoded,query_start,max_length):
        self.records=[]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.start=time.perf_counter()
        if hasattr(self.searcher,'_first_turn'):
            output=self.searcher.test(encoded,query_start=query_start,max_length=max_length)
        else:
            output=self.searcher.test(encoded,max_length=max_length,disable_golden_context=False)
        torch.cuda.synchronize()
        total=time.perf_counter()-self.start
        expected=len(encoded['prompts'])
        if len(self.records)!=expected:
            raise RuntimeError(f'Observed {len(self.records)} queries; expected {expected}')
        for index,row in enumerate(self.records):
            row['cumulative_output_tokens']=sum(r['actual_output_tokens'] for r in self.records[:index+1])
        return output,{
            'queries':[dict(row) for row in self.records],
            'complete_test_seconds_including_final_cleanup':total,
            'final_test_cleanup_and_reporting_seconds':total-self.records[-1]['cumulative_seconds'],
            'full_test_peak_allocated_bytes':torch.cuda.max_memory_allocated(),
            'full_test_peak_reserved_bytes':torch.cuda.max_memory_reserved(),
            'timing_boundary':'From entry to original SCBench test; each checkpoint ends after original per-query generation/cache handling. Token preparation and between-query decode-to-text/allocator handling follow the original test. Final searcher clear is reported separately.',
            'generation':'original SCBench greedy/EOS rules and original golden-context prompts',
        }

    def restore(self):
        for name,original in self.original.items():
            setattr(self.searcher,name,original)
