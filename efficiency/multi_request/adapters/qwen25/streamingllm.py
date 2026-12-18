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

for _root in ['distance_kv_pattern/src', 'streaming_llm/src', 'streaming_llm/upstream/streaming-llm', 'duo_attention/src', 'duo_attention/upstream/duo-attention', 'duo_attention/dependencies/tensor_parallel/src', 'duo_attention/dependencies/Block-Sparse-Attention', 'moa']:
    sys.path.append(str(PROJECT_ROOT / _root))


import gc


import json


import sys


from pathlib import Path


import torch


from tqdm import tqdm


from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


from scbench_runtime import GreedySearch, create_multiturn_prompt, multiturn_templates, DATA_NAME_TO_MAX_NEW_TOKENS


from streaming_llm_fa2 import enable_streaming_llm


START_SIZE = 128


RECENT_SIZE = 1024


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


class StreamingGreedySearch(GreedySearch):
    def __init__(self, model, tokenizer, kv_cache):
        super().__init__(model, tokenizer)
        self.kv_cache = kv_cache
        self.base_cache = None

    def clear(self):
        self.past_kv = None
        self.base_cache = None
        gc.collect()
        torch.cuda.empty_cache()

    def _greedy(self, input_ids, cache, logits, max_length):
        end_token_ids = [self.tokenizer.eos_token_id] + self.model.config.eos_token_id
        for step in range(max_length):
            word = logits[:, -1, :].argmax(dim=-1)
            if word.item() in end_token_ids:
                break
            input_ids = torch.cat((input_ids, word.view(1, 1)), dim=-1)
            if step + 1 < max_length:
                cache = self.kv_cache.evict_for_space(cache, 1)
                output = self.model(
                    input_ids=word.view(1, 1),
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                    num_logits_to_keep=1,
                )
                cache = output.past_key_values
                logits = output.logits
        return input_ids

    def _first_turn(self, input_ids, query_start, max_length):
        context_output = self.model(
            input_ids=input_ids[:, :query_start],
            use_cache=True,
            return_dict=True,
            num_logits_to_keep=1,
        )
        query_input_ids = input_ids[:, query_start:]
        cache = self.kv_cache.evict_for_space(
            context_output.past_key_values,
            query_input_ids.shape[1],
        )
        del context_output
        output = self.model(
            input_ids=query_input_ids,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
            num_logits_to_keep=1,
        )
        self.base_cache = output.past_key_values
        return self._greedy(
            input_ids,
            self.base_cache,
            output.logits,
            max_length,
        )

    def _later_turn(self, input_ids, max_length):
        cache = self.kv_cache.evict_for_space(
            self.base_cache,
            input_ids.shape[1],
        )
        output = self.model(
            input_ids=input_ids,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
            num_logits_to_keep=1,
        )
        return self._greedy(
            input_ids,
            output.past_key_values,
            output.logits,
            max_length,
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
                result = self._later_turn(
                    model_inputs["input_ids"], turn_max_length
                )
            input_ids = model_inputs["input_ids"]
            results.append(self.tokenizer.decode(result[0, len(input_ids[0]) :]))
            torch.cuda.empty_cache()

        self.clear()
        output = {"answers": results, "gt": example["ground_truth"]}
        if isinstance(max_length, dict):
            output["task"] = example["task"]
        return output


def configure_qwen25_context(config, max_seq_length):
    original_max_position_embeddings = int(config.max_position_embeddings)
    if max_seq_length > original_max_position_embeddings:
        config.rope_scaling = {
            "factor": max_seq_length / original_max_position_embeddings,
            "original_max_position_embeddings": original_max_position_embeddings,
            "type": "yarn",
        }
    return config


def normalize_eos_token_ids(config):
    if isinstance(config.eos_token_id, int):
        config.eos_token_id = [config.eos_token_id]
    return config


def load_model(model_name, max_seq_length, trust_remote_code=False):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
        local_files_only=True,
    )
    config = AutoConfig.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
        local_files_only=True,
    )
    config = configure_qwen25_context(config, max_seq_length)
    config = normalize_eos_token_ids(config)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        config=config,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=trust_remote_code,
        attn_implementation="flash_attention_2",
        local_files_only=True,
    )
    kv_cache = enable_streaming_llm(
        model,
        start_size=START_SIZE,
        recent_size=RECENT_SIZE,
    )
    print("Model, tokenizer, and StreamingLLM loaded.")
    return StreamingGreedySearch(model, tokenizer, kv_cache), tokenizer
