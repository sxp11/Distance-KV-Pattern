from __future__ import annotations
import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT_ROOT))
from release_paths import resolve_path as _resolve_path
PREQUERY_ROOT = Path(__file__).resolve().parent
SCBENCH_ROOT = PREQUERY_ROOT
def _release_path(path):
    return _resolve_path(path if path.startswith("models/") else "project/" + path)

for _root in ['kvzip_context_independent/upstream/KVzip', 'distance_kv_pattern/src', 'streaming_llm/src', 'streaming_llm/upstream/streaming-llm', 'duo_attention/src', 'duo_attention/upstream/duo-attention', 'duo_attention/dependencies/tensor_parallel/src', 'duo_attention/dependencies/Block-Sparse-Attention', 'moa']:
    sys.path.append(str(PROJECT_ROOT / _root))


import gc


import json


import sys


from pathlib import Path


import torch


from tqdm import tqdm


from scbench_runtime import GreedySearch, create_multiturn_prompt, multiturn_templates, DATA_NAME_TO_MAX_NEW_TOKENS


from model import ModelKVzip


KVZIP_RATIO = 0.6


KVZIP_ROOT = PROJECT_ROOT / "kvzip_context_independent/upstream/KVzip"


HEAD_SCORE_PATH = KVZIP_ROOT / "utils/head_score/llama3.1-8b-scbench_qa_eng-0.pt"


def get_query_start(
    data_name,
    example,
    final_input_text,
    full_input_ids,
    input_ids,
    tokenizer,
):
    first_turn = example["multi_turns"][0]
    options = first_turn.get("options", ["", "", "", ""])
    query_text = multiturn_templates[data_name].split("{context}", 1)[1].format(
        input=first_turn["input"],
        question=first_turn["input"],
        OPTION_A=options[0],
        OPTION_B=options[1],
        OPTION_C=options[2],
        OPTION_D=options[3],
    ).rstrip()
    query_char_start = final_input_text.rfind(query_text)
    if query_char_start < 0:
        raise ValueError(f"SCBench query suffix not found: {data_name}")

    prefix_ids = tokenizer.encode(
        final_input_text[:query_char_start],
        add_special_tokens=True,
    )
    full_query_start = 0
    for full_token, prefix_token in zip(full_input_ids, prefix_ids):
        if full_token != prefix_token:
            break
        full_query_start += 1

    if len(input_ids) == len(full_input_ids):
        return full_query_start

    left_size = len(input_ids) // 2
    right_start = len(full_input_ids) - left_size
    return left_size + full_query_start - right_start


def commit_query_to_cache(cache):
    for layer_index in range(cache.n_layers):
        query_length = cache.info["offset"][layer_index]
        cache.info["len_k"][layer_index] += query_length
        cache.info["max_len_k"][layer_index] += query_length
        cache.info["offset"][layer_index] = 0


class KVzipGreedySearch(GreedySearch):
    def __init__(self, model, tokenizer, head_score):
        super().__init__(model.model, tokenizer)
        self.kvzip_model = model
        self.head_score = head_score
        self.base_cache = None

    def clear(self):
        self.past_kv = None
        self.base_cache = None
        gc.collect()
        torch.cuda.empty_cache()

    def _greedy(self, input_ids, cache, logits, max_length, base_length):
        end_token_ids = [self.tokenizer.eos_token_id] + self.model.config.eos_token_id
        for step in range(max_length):
            word = logits[:, -1, :].argmax(dim=-1)
            if word.item() in end_token_ids:
                break
            input_ids = torch.cat((input_ids, word.view(1, 1)), dim=-1)
            if step + 1 < max_length:
                output = self.kvzip_model(
                    word.view(1, 1),
                    cache,
                    update_cache=True,
                    return_logits=True,
                    use_cache=True,
                    num_logits_to_keep=1,
                )
                logits = output.logits
        cache.slice(base_length)
        return input_ids

    def _first_turn(self, input_ids, query_start, max_length):
        context_ids = input_ids[:, :query_start]
        cache = self.kvzip_model.prefill(
            context_ids,
            load_score=False,
            do_score=False,
        )
        cache.score = self.head_score[:, None, :, None].expand(
            -1, 1, -1, context_ids.shape[1]
        )
        cache.prune(ratio=KVZIP_RATIO, level="head")
        output = self.kvzip_model(
            input_ids[:, query_start:],
            cache,
            update_cache=True,
            return_logits=True,
            use_cache=True,
            num_logits_to_keep=1,
        )
        commit_query_to_cache(cache)
        self.base_cache = cache
        return self._greedy(
            input_ids,
            cache,
            output.logits,
            max_length,
            cache._seen_tokens,
        )

    def _later_turn(self, input_ids, max_length):
        base_length = self.base_cache._seen_tokens
        output = self.kvzip_model(
            input_ids,
            self.base_cache,
            update_cache=True,
            return_logits=True,
            use_cache=True,
            num_logits_to_keep=1,
        )
        return self._greedy(
            input_ids,
            self.base_cache,
            output.logits,
            max_length,
            base_length,
        )

    @torch.inference_mode()
    def test(self, example, query_start, max_length=100):
        results = []
        for turn_index, prompt in enumerate(example["prompts"]):
            if isinstance(max_length, dict):
                turn_max_length = max_length[example["task"][turn_index]]
            else:
                turn_max_length = max_length

            if turn_index == 0:
                model_inputs = self._make_first_turn(prompt)
                result = self._first_turn(
                    model_inputs["input_ids"], query_start, turn_max_length
                )
            else:
                model_inputs = self._process_texts(prompt)
                result = self._later_turn(model_inputs["input_ids"], turn_max_length)
            input_ids = model_inputs["input_ids"]
            results.append(self.tokenizer.decode(result[0, len(input_ids[0]) :]))
            torch.cuda.empty_cache()

        self.clear()
        output = {"answers": results, "gt": example["ground_truth"]}
        if isinstance(max_length, dict):
            output["task"] = example["task"]
        return output


def load_model():
    model = ModelKVzip("llama3.1-8b", kv_type="evict")
    model.sys_prompt_ids = model.sys_prompt_ids[:, :0]
    head_score = torch.load(HEAD_SCORE_PATH, map_location=model.model.device).squeeze()
    print("Model, tokenizer, and KVzip head score loaded.")
    return KVzipGreedySearch(model, model.tokenizer, head_score), model.tokenizer
