#!/usr/bin/env python3
"""SCBench Qwen2.5 Distance-KV-Pattern prequery runner."""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache


PREQUERY_ROOT = Path(__file__).resolve().parent
SCBENCH_ROOT = PREQUERY_ROOT.parents[2]
PROJECT_ROOT = PREQUERY_ROOT.parents[4]
for position, import_root in enumerate(
    (PREQUERY_ROOT, SCBENCH_ROOT, PROJECT_ROOT / "distance_kv_pattern" / "src")
):
    if str(import_root) not in sys.path:
        sys.path.insert(position, str(import_root))

from args import parse_args
from distance_kv_pattern.inference.static_q_head.qwen25_q_head_inference import (
    Qwen25LayerCache,
    Qwen25QHeadCache,
    install_qwen25_q_head_attention,
)
from eval_utils import (
    DATA_NAME_TO_MAX_NEW_TOKENS,
    GreedySearch,
    create_multiturn_prompt,
    dump_jsonl,
    get_ground_truth,
    load_data,
    multiturn_templates,
)


def truncate_input(input_ids: list[int], max_length: int) -> list[int]:
    if len(input_ids) <= max_length:
        return input_ids
    split = max_length // 2
    return input_ids[:split] + input_ids[-split:]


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


def materialize_pattern(distance_pattern, context_length):
    block_size = 128
    recent_tokens = 8 * block_size
    token_pattern = torch.ones(
        distance_pattern.shape[0],
        distance_pattern.shape[1],
        context_length,
        dtype=torch.bool,
        device=distance_pattern.device,
    )
    token_index = torch.arange(context_length, device=distance_pattern.device)
    learnable_indices = (
        (token_index >= block_size)
        & (token_index < context_length - recent_tokens)
    )
    learnable_token_index = token_index[learnable_indices]
    gate_index = (
        torch.div(
            context_length - 1 - learnable_token_index,
            block_size,
            rounding_mode="floor",
        )
        - 8
    )
    covered = gate_index < distance_pattern.shape[2]
    token_pattern[:, :, learnable_token_index[covered]] = (
        distance_pattern.index_select(2, gate_index[covered])
    )
    return token_pattern.unsqueeze(1)


def fork_query_cache(cache: Qwen25QHeadCache) -> Qwen25QHeadCache:
    layers = [
        Qwen25LayerCache(
            packed_key=layer.packed_key,
            packed_value=layer.packed_value,
            head_lengths=layer.head_lengths.clone(),
            cu_seqlens_k=layer.cu_seqlens_k,
            max_seqlen_k=layer.max_seqlen_k,
            appended_length=layer.appended_length,
        )
        for layer in cache.layers
    ]
    return Qwen25QHeadCache(
        layers,
        logical_context_length=cache.logical_context_length,
    )


class DistanceKVGreedySearch(GreedySearch):
    def __init__(self, model, tokenizer, distance_pattern):
        super().__init__(model, tokenizer)
        self.distance_pattern = distance_pattern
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
                output = self.model(
                    input_ids=word.view(1, 1),
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                )
                logits = output.logits
        return input_ids

    def _first_turn(self, input_ids, query_start, max_length):
        dense_cache = DynamicCache()
        self.model(
            input_ids=input_ids[:, :query_start],
            past_key_values=dense_cache,
            use_cache=True,
            return_dict=True,
            num_logits_to_keep=1,
        )
        context_cache = Qwen25QHeadCache.from_dynamic_cache(
            dense_cache,
            keep_mask=materialize_pattern(self.distance_pattern, query_start),
            logical_context_length=query_start,
        )
        working_cache = fork_query_cache(context_cache)
        output = self.model(
            input_ids=input_ids[:, query_start:],
            past_key_values=working_cache,
            use_cache=True,
            return_dict=True,
            num_logits_to_keep=1,
        )
        self.base_cache = fork_query_cache(working_cache)
        return self._greedy(input_ids, working_cache, output.logits, max_length)

    def _later_turn(self, input_ids, max_length):
        working_cache = fork_query_cache(self.base_cache)
        output = self.model(
            input_ids=input_ids,
            past_key_values=working_cache,
            use_cache=True,
            return_dict=True,
            num_logits_to_keep=1,
        )
        return self._greedy(input_ids, working_cache, output.logits, max_length)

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


def get_pred(
    model,
    example,
    data_name,
    max_new_tokens,
    max_input_length,
    tokenizer,
):
    encoded_example = create_multiturn_prompt(
        example,
        data_name=data_name,
        tok=tokenizer,
        use_chat_template=True,
        disable_golden_context=False,
    )
    final_input_text = encoded_example["prompts"][0]
    full_input_ids = tokenizer.encode(final_input_text)
    input_ids = truncate_input(full_input_ids, max_input_length)
    print(f"# tokens before: {len(full_input_ids)}")
    print(f"# tokens after: {len(input_ids)}")
    query_start = get_query_start(
        data_name,
        example,
        final_input_text,
        full_input_ids,
        input_ids,
        tokenizer,
    )
    encoded_example["prompts"][0] = input_ids
    outputs = model.test(
        encoded_example,
        query_start=query_start,
        max_length=max_new_tokens,
    )
    print("Chunked generation:", json.dumps(outputs, indent=2, ensure_ascii=False))
    return outputs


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


def load_model(
    model_name,
    pattern_path,
    max_seq_length,
    trust_remote_code=False,
):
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
    install_qwen25_q_head_attention(model)
    distance_pattern = torch.load(
        pattern_path,
        map_location=model.device,
        weights_only=False,
    )["pattern"].bool()
    print("Model, tokenizer, and pattern loaded.")
    return DistanceKVGreedySearch(model, tokenizer, distance_pattern), tokenizer


def main():
    args = parse_args()
    from compute_scores import compute_scores

    model_name = args.model_name_or_path
    real_model_name = Path(model_name).name
    data_names = args.task.split(",")
    model, tokenizer = load_model(
        model_name,
        args.pattern_path,
        args.max_seq_length,
        args.trust_remote_code,
    )
    pattern_id = Path(args.pattern_path).stem
    result_dir = Path(args.output_dir) / (
        f"{real_model_name}_distance_kv_pattern_prequery_{pattern_id}"
    )
    result_dir.mkdir(exist_ok=True, parents=True)
    score_model_name = (
        f"{real_model_name}_distance_kv_pattern_prequery_multi_turn_{pattern_id}"
    )

    results = {}
    for data_name in data_names:
        max_new_tokens = DATA_NAME_TO_MAX_NEW_TOKENS[data_name]
        examples = load_data(data_name, args.data_dir, False)
        max_turn_size = len(examples[0]["multi_turns"])
        if 0 < args.max_turns < max_turn_size:
            examples = [
                {**example, "multi_turns": example["multi_turns"][: args.max_turns]}
                for example in examples
            ]
            max_turn_size = args.max_turns
        if args.num_eval_examples != -1:
            examples = examples[: args.num_eval_examples]

        output_path = result_dir / f"prediction_{data_name}_multi_turn.jsonl"
        preds = []
        done = set()
        if output_path.exists() and not args.rewrite:
            with output_path.open(encoding="utf-8") as handle:
                for line in handle:
                    item = json.loads(line)
                    done.add(int(item["id"]))
                    preds.append(item)

        print(f"==== Evaluation {data_name}====")
        for index, example in tqdm(enumerate(examples), total=len(examples)):
            if index < args.start_example_id or index in done:
                continue
            if isinstance(max_new_tokens, dict):
                max_input_length = args.max_seq_length - (
                    sum(max_new_tokens.values()) * max_turn_size // 2
                )
            else:
                max_input_length = (
                    args.max_seq_length - max_new_tokens * max_turn_size
                )
            pred = get_pred(
                model,
                example,
                data_name,
                max_new_tokens,
                max_input_length,
                tokenizer,
            )
            ground_truths = get_ground_truth(example, data_name)
            for turn_index, (answer, ground_truth, turn) in enumerate(
                zip(pred["answers"], ground_truths, example["multi_turns"])
            ):
                case = {
                    "id": index,
                    "turn_idx": turn_index,
                    "prediction": answer,
                    "ground_truth": ground_truth,
                }
                if "task" in pred:
                    case["task"] = pred["task"][turn_index]
                if data_name == "scbench_repoqa":
                    case["lang"] = example["lang"]
                    case["repo"] = example["repo"]
                    case["func_name"] = turn["name"]
                if data_name == "scbench_repoqa_and_kv":
                    case["lang"] = example["lang"]
                    case["repo"] = example["repo"]
                    if turn["task"] == "scbench_repoqa":
                        case["func_name"] = turn["name"]
                preds.append(case)
            dump_jsonl(preds, output_path)
            torch.cuda.empty_cache()
            done.add(index)

        results[data_name] = compute_scores(
            output_path,
            data_name,
            score_model_name,
            max_seq_length=args.max_seq_length,
            scdq_mode=False,
        )

    print("==== Results ====")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
