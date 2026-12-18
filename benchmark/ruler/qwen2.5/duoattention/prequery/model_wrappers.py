# Resolve configured project and model paths.
import sys as _release_sys
from pathlib import Path as _ReleasePath
for _release_parent in _ReleasePath(__file__).resolve().parents:
    if (_release_parent / "release_paths.py").is_file():
        _release_sys.path.insert(0, str(_release_parent))
        break
from release_paths import resolve_path as _release_path

# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from pathlib import Path
from typing import List

import torch

from duo_attention.qwen_inference import (
    QwenDuoAttentionCache,
    enable_qwen2_duo_attention_eval,
)


DUO_PATTERN_DIR = Path(
    _release_path('project/duo_attention/patterns/qwen25_7b_128k/native_sparsity_0.5_deploy64')
)
DUO_UPSTREAM_ROOT = Path(
    _release_path('project/duo_attention/upstream/duo-attention')
)
DUO_SPARSITY = 0.5
DUO_PATTERN_SEED = 42
DUO_SINK_SIZE = 64
DUO_RECENT_SIZE = 256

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


class HuggingFaceModel:
    def __init__(self, name_or_path: str, **generation_kwargs) -> None:
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            name_or_path,
            trust_remote_code=True,
        )
        model_config = AutoConfig.from_pretrained(
            name_or_path,
            trust_remote_code=True,
        )
        model_config.rope_scaling = {
            "factor": 4.0,
            "original_max_position_embeddings": 32768,
            "type": "yarn",
        }
        self.model = AutoModelForCausalLM.from_pretrained(
            name_or_path,
            config=model_config,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="flash_attention_2",
        ).cuda().eval()
        prepared = enable_qwen2_duo_attention_eval(
            model=self.model,
            continuous_pattern_dir=DUO_PATTERN_DIR,
            upstream_root=DUO_UPSTREAM_ROOT,
            sparsity=DUO_SPARSITY,
            seed=DUO_PATTERN_SEED,
            sink_size=DUO_SINK_SIZE,
            recent_size=DUO_RECENT_SIZE,
        )
        self.binary_pattern = prepared.binary_pattern
        self.task = os.environ["RULER_TASK"]
        self.stop = generation_kwargs.pop("stop")
        self.max_new_tokens = generation_kwargs.pop("max_new_tokens")

    def __call__(self, prompt: str, **kwargs) -> dict:
        return self.process_batch([prompt], **kwargs)[0]

    def process_batch(self, prompts: List[str], **kwargs) -> List[dict]:
        results = []
        for prompt in prompts:
            input_ids = self.tokenizer(
                prompt,
                return_tensors="pt",
            ).input_ids.to(self.model.device)
            query_start = get_query_start(
                self.task,
                prompt,
                input_ids[0].tolist(),
                self.tokenizer,
            )
            cache = QwenDuoAttentionCache(
                binary_pattern=self.binary_pattern,
                sink_size=DUO_SINK_SIZE,
                recent_size=DUO_RECENT_SIZE,
            )
            generated_ids = []
            with torch.inference_mode():
                self.model(
                    input_ids=input_ids[:, :query_start],
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                    num_logits_to_keep=1,
                )
                outputs = self.model(
                    input_ids=input_ids[:, query_start:],
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                    num_logits_to_keep=1,
                )

                for step in range(self.max_new_tokens):
                    input_ids = outputs.logits[:, -1, :].argmax(
                        dim=-1,
                        keepdim=True,
                    )
                    token_id = input_ids.item()
                    generated_ids.append(token_id)
                    if (
                        token_id == self.tokenizer.eos_token_id
                        or step + 1 == self.max_new_tokens
                    ):
                        break
                    outputs = self.model(
                        input_ids=input_ids,
                        past_key_values=cache,
                        use_cache=True,
                        return_dict=True,
                        num_logits_to_keep=1,
                    )

            text = self.tokenizer.decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            for stop in self.stop:
                text = text.split(stop)[0]
            results.append({"text": [text]})

        return results
