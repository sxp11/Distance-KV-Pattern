"""Arguments for the Llama-3.1 native Hugging Face Dense runner."""

from __future__ import annotations
# Resolve configured project and model paths.
import sys as _release_sys
from pathlib import Path as _ReleasePath
for _release_parent in _ReleasePath(__file__).resolve().parents:
    if (_release_parent / "release_paths.py").is_file():
        _release_sys.path.insert(0, str(_release_parent))
        break
from release_paths import resolve_path as _release_path


import json
from argparse import ArgumentParser, Namespace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]


def parse_args() -> Namespace:
    parser = ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--data_dir", default=str(PROJECT_ROOT / "data" / "scbench"))
    parser.add_argument(
        "--output_dir", default=str(Path(__file__).resolve().parent / "results")
    )
    parser.add_argument(
        "--model_name_or_path",
        default=_release_path('models/Meta-Llama-3.1-8B-Instruct'),
    )
    parser.add_argument("--num_eval_examples", type=int, default=-1)
    parser.add_argument("--start_example_id", type=int, default=0)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--max_seq_length", type=int, default=131_072)
    parser.add_argument("--rewrite", action="store_true")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--use_chat_template", action="store_true")
    parser.add_argument("--same_context_different_query", action="store_true")
    parser.add_argument("--max_turns", type=int, default=5)
    parser.add_argument("--use_llmlingua", action="store_true")
    parser.add_argument("--disable_golden_context", action="store_true")
    parser.add_argument("--use_v2_data", action="store_true")
    parser.add_argument("--attn_type", choices=("dense",), default="dense")
    parser.add_argument("--kv_type", choices=("dense",), default="dense")
    parser.add_argument("--hyper_param", type=json.loads, default={})
    return parser.parse_args()
