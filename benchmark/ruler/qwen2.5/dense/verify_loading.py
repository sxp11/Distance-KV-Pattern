"""Actual-weight verification of the legacy Dense config forwarding issue."""
import gc
import os
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import time
import torch
import transformers
from transformers import AutoConfig,AutoModelForCausalLM
from transformers.pipelines.base import infer_framework_load_model

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[3]
ROOT=Path(os.environ.get('QWEN_DENSE_CHECK_DIR', str(PROJECT/'results'/'qwen25_dense_checks')))
ROOT.mkdir(parents=True,exist_ok=True)
MODEL=Path(os.environ.get('QWEN25_MODEL_PATH', str(PROJECT/'models'/'Qwen2.5-7B-Instruct')))
WRAPPER=HERE/'legacy'/'model_wrappers.py'
YARN={'factor':4.0,'original_max_position_embeddings':32768,'type':'yarn'}

def state(model):
    rotary=model.model.rotary_emb
    return {
        'rope_scaling':model.config.rope_scaling,
        'max_position_embeddings':model.config.max_position_embeddings,
        'rope_theta':model.config.rope_theta,
        'attention_backend':model.config._attn_implementation,
        'rotary_type':rotary.rope_type,
        'rotary_attention_scaling':float(rotary.attention_scaling),
        'rotary_inv_freq':rotary.inv_freq.detach().float().cpu().tolist(),
        'model_class':type(model).__name__,
    }

result={'torch':torch.__version__,'transformers':transformers.__version__,
        'python':sys.version,'gpu':torch.cuda.get_device_name(),
        'disk_config':json.loads((MODEL/'config.json').read_text()),
        'disk_config_sha256':hashlib.sha256((MODEL/'config.json').read_bytes()).hexdigest(),
        'legacy_wrapper_sha256':hashlib.sha256(WRAPPER.read_bytes()).hexdigest(),
        'hf_loader_source':inspect.getfile(infer_framework_load_model),
        'scope':'Loads the real Qwen2.5-7B weights twice, checking actual rotary state; no RULER accuracy run.'}
assert transformers.__version__=='4.45.0'
spec=importlib.util.spec_from_file_location('legacy_dense',WRAPPER)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
print('Loading real weights through the unmodified archived wrapper',flush=True)
started=time.monotonic()
legacy=module.HuggingFaceModel(str(MODEL),stop=[],do_sample=False,max_new_tokens=1)
result['legacy_branch']='pipeline' if legacy.pipeline is not None else 'fallback'
old_model=legacy.pipeline.model if legacy.pipeline is not None else legacy.model
result['legacy_actual']=state(old_model)
result['legacy_load_seconds']=time.monotonic()-started
old_freq=old_model.model.rotary_emb.inv_freq.detach().float().cpu().clone()
print('LEGACY_ACTUAL',json.dumps({'branch':result['legacy_branch'],**result['legacy_actual']}),flush=True)
(ROOT/'legacy_loading_partial.json').write_text(json.dumps(result,indent=2))
del old_model,legacy
gc.collect()
torch.cuda.empty_cache()
print('Loading real weights with explicit from_pretrained(config=...)',flush=True)
config=AutoConfig.from_pretrained(MODEL,local_files_only=True)
config.rope_scaling=dict(YARN)
started=time.monotonic()
fixed=AutoModelForCausalLM.from_pretrained(MODEL,config=config,local_files_only=True,
    device_map='auto',torch_dtype=torch.bfloat16,attn_implementation='flash_attention_2').eval()
result['explicit_actual']=state(fixed)
result['explicit_load_seconds']=time.monotonic()-started
new_freq=fixed.model.rotary_emb.inv_freq.detach().float().cpu()
result['inverse_frequencies_identical']=bool(torch.equal(old_freq,new_freq))
result['changed_frequency_count']=int((old_freq!=new_freq).sum())
result['verified_missing_override']=(result['legacy_branch']=='pipeline'
    and result['legacy_actual']['rope_scaling'] is None
    and result['legacy_actual']['rotary_type']=='default'
    and result['explicit_actual']['rotary_type']=='yarn'
    and not result['inverse_frequencies_identical'])
(ROOT/'legacy_vs_explicit_actual_weights.json').write_text(json.dumps(result,indent=2))
print('VERIFICATION_RESULT',json.dumps({k:result[k] for k in ['legacy_branch','legacy_actual','explicit_actual','inverse_frequencies_identical','changed_frequency_count','verified_missing_override']}),flush=True)
assert result['verified_missing_override'], 'Observed behaviour differs from the proposed diagnosis; inspect the saved actual states.'
