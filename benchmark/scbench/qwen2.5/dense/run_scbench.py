#!/usr/bin/env python3
"""SCBench Qwen2.5 Dense runner using a local Hugging Face model and data."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

DENSE_ROOT = Path(__file__).resolve().parent
SCBENCH_ROOT = DENSE_ROOT.parents[1]
for position, import_root in enumerate((DENSE_ROOT, SCBENCH_ROOT)):
    if str(import_root) not in sys.path:
        sys.path.insert(position, str(import_root))

from args import parse_args
from dense_cache import patch_model_for_shared_context
from eval_utils import (
    DATA_NAME_TO_MAX_NEW_TOKENS,
    DATA_NAME_TO_PATH,
    GreedySearch,
    create_multiturn_prompt,
    create_scdq_prompt,
    dump_jsonl,
    get_compressed_examples,
    get_ground_truth,
    load_data,
)


def truncate_input(input_ids: list, max_length: int, manner="middle"):
    if max_length < 0:
        return input_ids
    if len(input_ids) <= max_length:
        return input_ids
    if manner == "middle":
        split = max_length // 2
        return input_ids[0:split] + input_ids[-split:]
    return None


def truncate_by_tokens(text, tokenizer, max_tokens, manner: str = "middle"):
    tokens = tokenizer.encode(text)
    len_before = len(tokens)
    print(f"# tokens before: {len_before}")
    tokens = truncate_input(tokens, max_length=max_tokens, manner=manner)
    len_after = len(tokens)
    print(f"# tokens after: {len_after}")
    assert len_after <= len_before
    assert len_after <= max_tokens or max_tokens < 0
    return tokens


def get_pred(
    model,
    example,
    data_name,
    max_new_tokens,
    max_input_length: int,
    tokenizer=None,
    use_chat_template=False,
    scdq_mode=False,
    disable_golden_context=False,
):
    if scdq_mode:
        encoded_example = create_scdq_prompt(
            example,
            data_name=data_name,
            tok=tokenizer,
            use_chat_template=use_chat_template,
        )
    else:
        encoded_example = create_multiturn_prompt(
            example,
            data_name=data_name,
            tok=tokenizer,
            use_chat_template=use_chat_template,
            disable_golden_context=disable_golden_context,
        )
    context = truncate_by_tokens(
        encoded_example["prompts"][0], model.tokenizer, max_input_length
    )
    encoded_example["prompts"][0] = context
    if scdq_mode:
        outputs = model.test_scdq(encoded_example, max_length=max_new_tokens)
    else:
        outputs = model.test(
            encoded_example,
            max_length=max_new_tokens,
            disable_golden_context=disable_golden_context,
        )
    print("Chunked generation:", json.dumps(outputs, indent=2, ensure_ascii=False))
    return outputs


def configure_qwen25_context(config, max_seq_length: int):
    """Apply the project's static YaRN extension to the local Qwen2.5 config."""

    original_max_position_embeddings = int(config.max_position_embeddings)
    if max_seq_length > original_max_position_embeddings:
        config.rope_scaling = {
            "factor": max_seq_length / original_max_position_embeddings,
            "original_max_position_embeddings": original_max_position_embeddings,
            "type": "yarn",
        }
    return config


def normalize_eos_token_ids(config):
    """Match the EOS-list contract used by the official SCBench GreedySearch."""

    if isinstance(config.eos_token_id, int):
        config.eos_token_id = [config.eos_token_id]
    return config


def load_model(
    model_name: str,
    max_seq_length: int,
    trust_remote_code: bool = False,
):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=trust_remote_code, local_files_only=True
    )
    config = AutoConfig.from_pretrained(
        model_name, trust_remote_code=trust_remote_code, local_files_only=True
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
    model = patch_model_for_shared_context(model)
    print("Model and tokenizer loaded.")
    return GreedySearch(model, tokenizer), tokenizer


def verify_frozen_task(data_name: str, data_dir: str, use_v2_data: bool) -> None:
    if use_v2_data:
        raise ValueError(
            "The frozen SCBench snapshot contains only the official v1 files"
        )
    if data_name not in DATA_NAME_TO_PATH:
        raise ValueError(f"Unknown SCBench task: {data_name}")

    root = Path(data_dir).resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = {item["path"]: item for item in manifest["files"]}
    relative_path = DATA_NAME_TO_PATH[data_name]
    if relative_path not in entries:
        raise ValueError(
            f"Task is not part of the frozen SCBench snapshot: {data_name}"
        )

    data_path = root / relative_path
    entry = entries[relative_path]
    if data_path.stat().st_size != entry["bytes"]:
        raise RuntimeError(f"SCBench data size mismatch: {data_path}")
    digest = hashlib.sha256()
    with data_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != entry["sha256"]:
        raise RuntimeError(f"SCBench data hash mismatch: {data_path}")


def main() -> None:
    args = parse_args()

    from compute_scores import compute_scores

    model_name = args.model_name_or_path
    max_seq_length = args.max_seq_length
    real_model_name = Path(model_name).name
    scdq_mode = args.same_context_different_query
    data_names = args.task.split(",")

    if max_seq_length == -1:
        max_seq_length = 160_000
    for data_name in data_names:
        verify_frozen_task(data_name, args.data_dir, args.use_v2_data)

    model, tokenizer = load_model(
        model_name,
        max_seq_length=max_seq_length,
        trust_remote_code=args.trust_remote_code,
    )

    disable_golden_context = (
        "_disable_golden_context" if args.disable_golden_context else ""
    )
    verbalize_hyper_param = (
        f"_{'-'.join([f'{key}={value}' for key, value in args.hyper_param.items() if key != 'best_pattern'])}"
        if args.hyper_param
        else ""
    )
    result_dir = Path(
        args.output_dir,
        f"{real_model_name}_{args.attn_type}{disable_golden_context}_{args.kv_type}{verbalize_hyper_param}",
    )
    result_dir.mkdir(exist_ok=True, parents=True)
    use_scdq = "_scdq" if scdq_mode else "_multi_turn"
    use_llmlingua = "_lingua" if args.use_llmlingua else ""
    score_model_name = (
        f"{real_model_name}_{args.attn_type}{use_scdq}{disable_golden_context}_"
        f"{args.kv_type}{verbalize_hyper_param}"
    )

    results = {}
    for data_name in data_names:
        max_new_tokens = DATA_NAME_TO_MAX_NEW_TOKENS[data_name]
        if isinstance(max_new_tokens, dict):
            assert max(max_new_tokens.values()) <= max_seq_length
        elif max_new_tokens >= max_seq_length:
            max_new_tokens = 500

        output_path = (
            result_dir / f"prediction_{data_name}{use_scdq}{use_llmlingua}.jsonl"
        )
        examples = load_data(data_name, args.data_dir, args.use_v2_data)

        if args.use_llmlingua:
            compression_ratio = (
                args.hyper_param.get("llmlingua_ratio", 3) if args.hyper_param else 3
            )
            examples = get_compressed_examples(
                examples, data_name, args.data_dir, rate=1 / compression_ratio
            )
        max_turn_size = len(examples[0]["multi_turns"])
        if 0 < args.max_turns < max_turn_size:
            examples = [
                {**example, "multi_turns": example["multi_turns"][: args.max_turns]}
                for example in examples
            ]
            max_turn_size = args.max_turns

        if args.num_eval_examples != -1:
            examples = examples[: min(args.num_eval_examples, len(examples))]

        preds = []
        print(f"==== Evaluation {data_name}====")
        print(f"# examples: {len(examples)}")
        print(f"Num eval examples: {args.num_eval_examples}")
        print(f"Verbose: {args.verbose}")
        print(f"Max new tokens: {max_new_tokens}")
        print(f"Num of turns: {max_turn_size}")

        done = set()
        if output_path.exists() and not args.rewrite:
            print(f"Output file {output_path} exists. Loading from file.")
            with output_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    item = json.loads(line)
                    done.add(int(item["id"]))
                    preds.append(item)
            compute_scores(
                output_path, data_name, score_model_name, max_seq_length, scdq_mode
            )

        for index, example in tqdm(enumerate(examples), total=len(examples)):
            if index < args.start_example_id or index in done:
                continue
            if data_name in (
                "scbench_summary_with_needles",
                "scbench_repoqa_and_kv",
            ):
                max_input_length = max_seq_length - (
                    sum(max_new_tokens.values()) * max_turn_size // 2
                )
            else:
                max_input_length = max_seq_length - max_new_tokens * max_turn_size
            if scdq_mode:
                max_input_length -= 1000

            pred = get_pred(
                model,
                example,
                data_name,
                max_new_tokens,
                max_input_length=max_input_length,
                tokenizer=tokenizer,
                use_chat_template=args.use_chat_template,
                scdq_mode=scdq_mode,
                disable_golden_context=args.disable_golden_context,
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
                if data_name == "scbench_kv_compressible":
                    case["task"] = example["task"]
                preds.append(case)
            dump_jsonl(preds, output_path)
            torch.cuda.empty_cache()
            done.add(index)

        results[data_name] = compute_scores(
            output_path,
            data_name,
            score_model_name,
            max_seq_length=max_seq_length,
            scdq_mode=scdq_mode,
        )

    print("==== Results ====")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
