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

import json
import logging
import os
import requests
import torch
from typing import Dict, List, Optional

from MoA.models.interface import update_model_function


QWEN25_MOA_MODEL_PATH = _release_path('models/Qwen2.5-7B-Instruct-MoA-MHA')
QWEN25_MOA_CONFIG_PATH = _release_path('project/configs/moa/qwen2.5/moa_config_plan_3.json')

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


def load_qwen_moa_config(model_path):
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    config.rope_scaling = {"factor": 4.0, "type": "yarn"}
    return config


def apply_moa(model, model_path, moa_config):
    model = update_model_function(model, model_path)
    model.model.set_mixture_of_attention(moa_config, permute_head=True)
    return model


class HuggingFaceModel:
    def __init__(self, name_or_path: str, **generation_kwargs) -> None:
        from transformers import AutoTokenizer, AutoModelForCausalLM

        self.tokenizer = AutoTokenizer.from_pretrained(name_or_path, trust_remote_code=True)
        model_config = load_qwen_moa_config(QWEN25_MOA_MODEL_PATH)
        self.model = AutoModelForCausalLM.from_pretrained(
            QWEN25_MOA_MODEL_PATH,
            config=model_config,
            trust_remote_code=True,
            torch_dtype=torch.float16,
        )
        with open(QWEN25_MOA_CONFIG_PATH) as handle:
            moa_config = json.load(handle)
        self.model = apply_moa(
            self.model,
            QWEN25_MOA_MODEL_PATH,
            moa_config,
        ).cuda().eval()
        self.task = os.environ["RULER_TASK"]
        self.max_new_tokens = generation_kwargs.pop("max_new_tokens")
        self.stop = generation_kwargs.pop("stop")

        if self.tokenizer.pad_token is None:
            # add pad token to allow batching (known issue for llama2)
            self.tokenizer.padding_side = 'left'
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id


    def __call__(self, prompt: str, **kwargs) -> dict:
        return self.process_batch([prompt], **kwargs)[0]

    @torch.inference_mode()
    def process_batch(self, prompts: List[str], **kwargs) -> List[dict]:
        results = []

        for prompt in prompts:
            input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(
                self.model.device
            )
            query_start = get_query_start(
                self.task,
                prompt,
                input_ids[0].tolist(),
                self.tokenizer,
            )

            outputs = self.model(
                input_ids=input_ids[:, :query_start],
                use_cache=True,
                return_dict=True,
            )
            cache = outputs.past_key_values

            for query_token in input_ids[:, query_start:].split(1, dim=-1):
                outputs = self.model(
                    input_ids=query_token,
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                )
                cache = outputs.past_key_values

            generated_ids = []
            for step in range(self.max_new_tokens):
                next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                generated_ids.append(next_token)
                if (
                    next_token.item() == self.tokenizer.eos_token_id
                    or step + 1 == self.max_new_tokens
                ):
                    break
                outputs = self.model(
                    input_ids=next_token,
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                )
                cache = outputs.past_key_values

            text = self.tokenizer.decode(
                torch.cat(generated_ids, dim=-1)[0],
                skip_special_tokens=True,
            )

            if self.stop is not None:
                for s in self.stop:
                    text = text.split(s)[0]

            results.append({'text': [text]})

        return results


class MambaModel:
    def __init__(self, name_or_path: str, **generation_kwargs) -> None:
        from transformers import AutoTokenizer
        from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

        self.tokenizer = AutoTokenizer.from_pretrained("EleutherAI/gpt-neox-20b")
        self.device = "cuda"
        self.model = MambaLMHeadModel.from_pretrained(name_or_path, device=self.device, dtype=torch.bfloat16)
        self.generation_kwargs = generation_kwargs
        self.stop = self.generation_kwargs.pop('stop')
        self.max_genlen = self.generation_kwargs.pop('max_new_tokens')
        self.minp = 0.0

    def __call__(self, prompt: str, **kwargs) -> Dict[str, List[str]]:
        # tokenize
        tokens = self.tokenizer(prompt, return_tensors="pt")
        input_ids = tokens.input_ids.to(self.device)
        max_length = input_ids.shape[1] + self.max_genlen

        # generate
        out = self.model.generate(
            input_ids=input_ids,
            max_length=max_length,
            cg=True,
            return_dict_in_generate=True,
            output_scores=True,
            enable_timing=False,
            **self.generation_kwargs,
        )
        assert len(out.sequences) == 1
        # detok
        return {'text': [self.tokenizer.decode(out.sequences[0][input_ids.shape[1]:])]}

    def process_batch(self, prompts: List[str], **kwargs) -> List[dict]:
        # FIXME: naive implementation
        return [self.__call__(prompt, **kwargs) for prompt in prompts]
