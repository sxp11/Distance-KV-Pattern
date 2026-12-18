"""CPU-only KV accounting from published patterns/plans; no model execution."""
from pathlib import Path
import ast
import argparse
import warnings
import collections
import csv
import io
import json
import math
import pickle
import zipfile
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--repo-root', type=Path, default=Path(__file__).resolve().parents[1])
parser.add_argument('--context-tokens', type=int, default=131072)
parser.add_argument('--output-dir', type=Path, required=True)
args = parser.parse_args()
if args.context_tokens < 1152:
    parser.error('context-tokens must be at least 1152')
ROOT = args.repo_root.resolve()
OUT = args.output_dir
OUT.mkdir(parents=True, exist_ok=True)
T = args.context_tokens
warnings.filterwarnings('ignore', category=SyntaxWarning)
BYTES_PER_PAIR = 2 * 128 * 2  # K and V, head dimension 128, FP16/BF16.
SPECS = {
    'llama3.1': (32, 32, 8, 'llama31_8b_128k', 'budget20_original_data_step0132.pt', 2),
    'qwen2.5': (28, 28, 4, 'qwen25_7b_128k', 'budget20_step0080.pt', 3),
}


def rebuild(storage, offset, shape, stride, requires_grad, hooks):
    return {'storage': storage, 'offset': offset, 'shape': shape, 'stride': stride}


class Reader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ('torch._utils', '_rebuild_tensor_v2'):
            return rebuild
        if module == 'torch' and name in ('ByteStorage', 'BoolStorage', 'BFloat16Storage', 'FloatStorage', 'HalfStorage'):
            return name
        if (module, name) == ('collections', 'OrderedDict'):
            return collections.OrderedDict
        raise ValueError((module, name))
    def persistent_load(self, value):
        kind, dtype, key, device, count = value
        assert kind == 'storage'
        return {'dtype': dtype, 'key': key, 'count': count}


def tensor(path, key=None):
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith('/data.pkl'))
        obj = Reader(io.BytesIO(z.read(name))).load()
        obj = obj[key] if key else obj
        store = obj['storage']
        dtype = {'ByteStorage': np.uint8, 'BoolStorage': np.uint8, 'BFloat16Storage': np.uint16,
                 'FloatStorage': np.float32, 'HalfStorage': np.float16}[store['dtype']]
        raw = z.read(name.removesuffix('data.pkl')+'data/'+store['key'])
        itemsize = np.dtype(dtype).itemsize
        array = np.ndarray(obj['shape'], dtype=dtype, buffer=raw, offset=obj['offset']*itemsize,
                           strides=tuple(s*itemsize for s in obj['stride'])).copy()
        if store['dtype'] == 'BFloat16Storage':
            array = (array.astype(np.uint32) << 16).view(np.float32)
        return array


def function(path, name, scope):
    node = next(n for n in ast.parse(path.read_text(encoding='utf-8-sig')).body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), scope)
    return scope[name]


moa = function(ROOT/'moa/MoA/attention/cache_utils.py', 'moa_config_to_cache_config', {'math': math})
duo = function(ROOT/'duo_attention/upstream/duo-attention/duo_attn/utils.py', 'sparsify_attention_heads', {'np': np})


def pattern_slots(union, length):
    positions = np.arange(128, length-1024, dtype=np.int64)
    bins = (length-1-positions)//128-8
    covered = bins < union.shape[-1]
    weights = np.bincount(bins[covered], minlength=union.shape[-1])
    fixed = length-int(covered.sum())
    per_head = (union.astype(np.int64)*weights).sum(-1)+fixed
    return int(per_head.sum()), fixed


rows = []
details = {}
for model, (layers, qheads, kvheads, folder, pattern, plan) in SPECS.items():
    dense_slots = layers*kvheads*T
    dense_bytes = dense_slots*BYTES_PER_PAIR
    p = tensor(ROOT/f'distance_kv_pattern/models/{folder}/patterns/{pattern}', 'pattern').astype(bool)
    assert p.shape[:2] == (layers, qheads)
    union = p.reshape(layers, kvheads, qheads//kvheads, p.shape[-1]).any(2)
    distance_slots, fixed_tokens = pattern_slots(union, T)
    duo_path = (ROOT/'duo_attention/upstream/duo-attention/attn_patterns/Meta-Llama-3.1-8B-Instruct/lr=0.02-reg=0.05-ctx=1000_128000-multi_passkey10/full_attention_heads.tsv'
                if model == 'llama3.1' else ROOT/'duo_attention/patterns/qwen25_7b_128k/native_sparsity_0.5_deploy64/full_attention_heads.tsv')
    np.random.seed(42)
    binary, _ = duo(np.loadtxt(duo_path, delimiter='\t'), sparsity=0.5)
    full_heads = int(binary.sum())
    assert binary.shape == (layers, kvheads)
    duo_slots = full_heads*T+(layers*kvheads-full_heads)*320
    score_root = ROOT/'kvzip_context_independent/upstream/KVzip/utils/head_score'
    score_files = sorted(score_root.glob(('llama3.1-8b' if model == 'llama3.1' else 'qwen2.5-7b-128k')+'-*.pt'))
    scores = np.stack([tensor(p).squeeze() for p in score_files]).max(0)
    assert scores.shape == (layers, kvheads)
    def ci_heads(length):
        # Original _threshold sorts a head score repeated for every context token;
        # reproduce its rank and strict > comparison without constructing that tensor.
        rank = max(int(scores.size*length*0.6)-1, 0)//length
        threshold = np.sort(scores.ravel())[::-1][rank]
        return int((scores > threshold).sum()), float(threshold)
    retained_heads, threshold = ci_heads(T)
    config = json.loads((ROOT/f'configs/moa/{model}/moa_config_plan_{plan}.json').read_text())
    cache = moa(config, T, verbose=False)['cache_size']
    capacity = int(np.array(cache, dtype=np.int64).sum())
    valid_slots = int(np.minimum(np.array(cache), T).sum())
    computed = {'dense': dense_slots, 'distance_kv_pattern': distance_slots,
                'streamingllm': layers*kvheads*1152, 'duoattention': duo_slots,
                'kvzip': retained_heads*T, 'moa': capacity}
    for method, slots in computed.items():
        rows.append({'model': model, 'method': method, 'context_tokens': T,
                     'kv_pair_slots': slots, 'kv_bytes': slots*BYTES_PER_PAIR,
                     'kv_gib': slots*BYTES_PER_PAIR/2**30,
                     'percent_of_native_dense_kv': slots/dense_slots*100,
                     'accounting': 'allocated_capacity_including_generation_reserve' if method == 'moa' else 'context_kv',
                     'context_valid_slots': valid_slots if method == 'moa' else slots,
                     'target_context_retention_percent': ''})
    rows.append({'model': model, 'method': 'kvzip_context_dependent', 'context_tokens': T,
                 'kv_pair_slots': '', 'kv_bytes': '', 'kv_gib': '',
                 'percent_of_native_dense_kv': '', 'accounting': '30_percent_target_context_dependent_threshold_ties',
                 'target_context_retention_percent': 30.0,
                 'context_valid_slots': ''})
    details[model] = {'layers': layers, 'query_heads': qheads, 'native_kv_heads': kvheads,
        'head_dim': 128, 'bytes_per_scalar': 2, 'pattern': pattern,
        'logical_bin_keep_percent': float(p.mean()*100), 'union_bin_keep_percent': float(union.mean()*100),
        'fixed_and_out_of_coverage_tokens_per_kv_head': fixed_tokens,
        'duo_full_kv_heads_across_layers': full_heads, 'total_native_kv_heads_across_layers': layers*kvheads,
        'kvzip_ci_retained_heads': retained_heads, 'kvzip_ci_score_threshold': threshold,
        'kvzip_ci_score_files': [p.name for p in score_files],
        'moa_plan': plan, 'moa_reserved_generation_tokens': 1024,
        'moa_minimum_cache_slots_per_head': 128, 'moa_capacity_rounding': 64,
        'moa_percent_of_own_dense_mha_capacity': capacity/(layers*qheads*T)*100,
        'moa_valid_context_percent_of_native_dense': valid_slots/dense_slots*100}

with (OUT/'computed.csv').open('w', encoding='utf-8-sig', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
(OUT/'details.json').write_text(json.dumps({'context_tokens': T, 'details': details}, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
print(json.dumps({'calculation': 'offline_cpu_from_fixed_assets', 'context_tokens': T,
    'rows': len(rows),
    'gpu_used': False, 'output_files': ['computed.csv', 'details.json']}, indent=2))
