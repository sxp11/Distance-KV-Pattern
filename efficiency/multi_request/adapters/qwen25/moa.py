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


from pathlib import Path as _ReleasePath


import gc


import json


import sys


from pathlib import Path


import torch


from tqdm import tqdm


from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


from scbench_runtime import GreedySearch, create_multiturn_prompt, multiturn_templates, DATA_NAME_TO_MAX_NEW_TOKENS


from MoA.models.interface import update_model_function


MOA_MODEL_PATH = Path(_release_path('models/Qwen2.5-7B-Instruct-MoA-MHA'))


MOA_CONFIG_PATH = (
    PROJECT_ROOT
    / 'configs/moa/qwen2.5/moa_config_plan_3.json'
)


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


def checkpoint_cache(cache, num_tokens):
    slots = []
    for layer_index in range(cache.num_layers):
        steps = torch.arange(num_tokens, device=cache.device)[None, :]
        start = cache.cache_update_index[layer_index][0, :, None]
        static_size = cache.static_cache_size[layer_index][:, None]
        circular_start = cache.circular_cache_head_index[layer_index][:, None]
        circular_size = cache.circular_cache_size[layer_index][:, None]
        linear_slots = start + steps
        circular_slots = circular_start + (
            (linear_slots - circular_start) % circular_size
        )
        positions = torch.where(
            cache._kv_len[layer_index] + steps >= static_size,
            circular_slots,
            linear_slots,
        ).unique()
        slots.append(
            (
                positions,
                cache.key_cache[layer_index][:, positions, :].clone(),
                cache.value_cache[layer_index][:, positions, :].clone(),
                cache.mask_cache[layer_index][:, positions].clone(),
            )
        )
    return (
        cache.cache_position,
        cache._kv_len.copy(),
        [index.clone() for index in cache.cache_update_index],
        [length.clone() for length in cache.cache_valid_length],
        slots,
    )


def restore_cache(cache, checkpoint):
    (
        cache.cache_position,
        cache._kv_len,
        cache.cache_update_index,
        cache.cache_valid_length,
        slots,
    ) = checkpoint
    for layer_index, (positions, keys, values, mask) in enumerate(slots):
        cache.key_cache[layer_index][:, positions, :] = keys
        cache.value_cache[layer_index][:, positions, :] = values
        cache.mask_cache[layer_index][:, positions] = mask


class MoAGreedySearch(GreedySearch):
    def __init__(self, model, tokenizer):
        super().__init__(model, tokenizer)
        self.base_cache = None

    def clear(self):
        self.past_kv = None
        self.base_cache = None
        gc.collect()
        torch.cuda.empty_cache()

    def _append_tokens(self, input_ids, cache):
        output = None
        for token in input_ids.split(1, dim=-1):
            output = self.model(
                input_ids=token,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )
        return output

    def _greedy(self, input_ids, cache, logits, max_length):
        end_token_ids = [self.tokenizer.eos_token_id] + self.model.config.eos_token_id
        for step in range(max_length):
            word = logits[:, -1, :].argmax(dim=-1)
            if word.item() in end_token_ids:
                break
            input_ids = torch.cat((input_ids, word.view(1, 1)), dim=-1)
            if step + 1 < max_length:
                output = self.model(
                    input_ids=word.view(1, 1),
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                )
                logits = output.logits
        return input_ids

    def _first_turn(self, input_ids, query_start, max_length):
        context_output = self.model(
            input_ids=input_ids[:, :query_start],
            use_cache=True,
            return_dict=True,
        )
        self.base_cache = context_output.past_key_values
        output = self._append_tokens(input_ids[:, query_start:], self.base_cache)
        checkpoint = checkpoint_cache(self.base_cache, max_length)
        result = self._greedy(
            input_ids,
            self.base_cache,
            output.logits,
            max_length,
        )
        restore_cache(self.base_cache, checkpoint)
        return result

    def _later_turn(self, input_ids, max_length):
        checkpoint = checkpoint_cache(
            self.base_cache,
            input_ids.shape[1] + max_length,
        )
        output = self._append_tokens(input_ids, self.base_cache)
        result = self._greedy(
            input_ids,
            self.base_cache,
            output.logits,
            max_length,
        )
        restore_cache(self.base_cache, checkpoint)
        return result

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


def configure_qwen25_context(config, max_seq_length):
    original_max_position_embeddings = int(config.max_position_embeddings)
    config.rope_scaling = {
        "factor": max_seq_length / original_max_position_embeddings,
        "original_max_position_embeddings": original_max_position_embeddings,
        "type": "yarn",
    }
    config.eos_token_id = [config.eos_token_id]
    return config


def load_model(model_name, max_seq_length, trust_remote_code=False):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
        local_files_only=True,
    )
    config = AutoConfig.from_pretrained(
        MOA_MODEL_PATH,
        trust_remote_code=trust_remote_code,
        local_files_only=True,
    )
    config = configure_qwen25_context(config, max_seq_length)
    model = AutoModelForCausalLM.from_pretrained(
        MOA_MODEL_PATH,
        config=config,
        torch_dtype=torch.float16,
        trust_remote_code=trust_remote_code,
        local_files_only=True,
    )
    with MOA_CONFIG_PATH.open() as handle:
        moa_config = json.load(handle)
    model = update_model_function(model, str(MOA_MODEL_PATH))
    model.model.set_mixture_of_attention(moa_config, permute_head=True)
    model = model.cuda().eval()
    print("Model, tokenizer, and MoA loaded.")
    return MoAGreedySearch(model, tokenizer), tokenizer
