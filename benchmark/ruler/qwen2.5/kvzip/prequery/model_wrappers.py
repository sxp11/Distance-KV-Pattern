# Resolve configured project and model paths.
import sys as _release_sys
from pathlib import Path as _ReleasePath
for _release_parent in _ReleasePath(__file__).resolve().parents:
    if (_release_parent / "release_paths.py").is_file():
        _release_sys.path.insert(0, str(_release_parent))
        break
from release_paths import resolve_path as _release_path

import os
import sys
from typing import List

import torch

KVZIP_ROOT = _release_path('project/kvzip_context_independent/upstream/KVzip')
sys.path.insert(0, KVZIP_ROOT)

from model import ModelKVzip


RULER_QUERY_ANCHORS = {
    "niah": (
        "What is the special magic ",
        "What are all the special magic ",
    ),
    "vt": (
        "Question: Find all variables that are assigned the value ",
    ),
    "cwe": (
        "Question: What are the 10 most common words in the above list?",
    ),
    "fwe": (
        "Question: Do not provide any explanation. "
        "Please ignore the dots '....'.",
    ),
    "qa": (
        "Answer the question based on the given documents. "
        "Only give me the answer and do not output any other words.",
    ),
}


def get_query_start(task, final_input_text, input_ids, tokenizer):
    if task.startswith("niah_"):
        task_family = "niah"
    elif task.startswith("qa_"):
        task_family = "qa"
    else:
        task_family = task

    query_char_start = max(
        final_input_text.rfind(anchor)
        for anchor in RULER_QUERY_ANCHORS[task_family]
    )
    prefix_ids = tokenizer(
        final_input_text[:query_char_start],
        add_special_tokens=True,
    )["input_ids"]

    query_start = 0
    for full_token, prefix_token in zip(input_ids, prefix_ids):
        if full_token != prefix_token:
            break
        query_start += 1
    return query_start


@torch.inference_mode()
def kvzip_generate(model, inputs, query_start, **generation_kwargs):
    context_ids = inputs.input_ids[:, :query_start]
    kv = model.prefill(context_ids, load_score=True)
    kv.prune(ratio=0.6, level="head")
    return model.model.generate(
        **inputs,
        past_key_values=kv,
        **generation_kwargs,
    )[0]


class HuggingFaceModel:
    def __init__(self, name_or_path: str, **generation_kwargs) -> None:
        self.model = ModelKVzip("qwen2.5-7b-128k", kv_type="evict")
        self.tokenizer = self.model.tokenizer
        self.model.sys_prompt_ids = self.model.sys_prompt_ids[:, :0]
        self.task = os.environ["RULER_TASK"]
        self.generation_kwargs = generation_kwargs
        self.stop = self.generation_kwargs.pop("stop")

    def __call__(self, prompt: str, **kwargs) -> dict:
        return self.process_batch([prompt], **kwargs)[0]

    @torch.inference_mode()
    def process_batch(self, prompts: List[str], **kwargs) -> List[dict]:
        results = []

        for prompt in prompts:
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
            ).to(self.model.model.device)
            context_length = inputs.input_ids.shape[-1]
            query_start = get_query_start(
                self.task,
                prompt,
                inputs.input_ids[0].tolist(),
                self.tokenizer,
            )
            output = kvzip_generate(
                self.model,
                inputs,
                query_start,
                **self.generation_kwargs,
            )
            text = self.tokenizer.decode(
                output[context_length:],
                skip_special_tokens=True,
            )

            if self.stop is not None:
                for stop_text in self.stop:
                    text = text.split(stop_text)[0]

            results.append({"text": [text]})

        return results

