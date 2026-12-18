# Resolve configured project and model paths.
import sys as _release_sys
from pathlib import Path as _ReleasePath
for _release_parent in _ReleasePath(__file__).resolve().parents:
    if (_release_parent / "release_paths.py").is_file():
        _release_sys.path.insert(0, str(_release_parent))
        break
from release_paths import resolve_path as _release_path

import os
from datasets import load_dataset
import torch
import json
from transformers import AutoTokenizer, AutoConfig, LlamaTokenizer, LlamaForCausalLM, AutoModelForCausalLM
from tqdm import tqdm
import numpy as np
import random
import argparse
import types
from llama_flash_attn_monkey_patch import replace_llama_attn_with_flash_attn
import torch.multiprocessing as mp
from duo_attn.patch import enable_duo_attention_eval
from duo_attn.utils import load_attn_pattern, sparsify_attention_heads

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BENCHMARK_DIR = os.path.abspath(os.path.join(BASE_DIR, "../../.."))
PROJECT_ROOT = os.path.abspath(os.path.join(BENCHMARK_DIR, "../.."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data/longbench_v1")

DUO_PATTERN_DIR = (
    _release_path('project/duo_attention/upstream/duo-attention/attn_patterns/Llama-2-7B-32K-Instruct/lr=0.02-reg=0.05-ctx=1000_32000-multi_passkey10')
)
DUO_SPARSITY = 0.75
DUO_SINK_SIZE = 64
DUO_RECENT_SIZE = 256

def parse_args(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=None, choices=["Llama-3.1-8B-Instruct", "Qwen2.5-7B-Instruct", "llama2-32k-instruct", "llama2-7b-chat-4k", "longchat-v1.5-7b-32k", "xgen-7b-8k", "internlm-7b-8k", "chatglm2-6b", "chatglm2-6b-32k", "chatglm3-6b-32k", "vicuna-v1.5-7b-16k"])
    parser.add_argument('--e', action='store_true', help="Evaluate on LongBench-E")
    parser.add_argument('--save_dir', type=str, default='.')
    parser.add_argument('--n_proc', type=int, default=torch.cuda.device_count())
    return parser.parse_args(args)

# This is the customized building prompt for chat models
def build_chat(tokenizer, prompt, model_name):
    if "chatglm3" in model_name:
        prompt = tokenizer.build_chat_input(prompt)
    elif "chatglm" in model_name:
        prompt = tokenizer.build_prompt(prompt)
    elif "longchat" in model_name or "vicuna" in model_name:
        from fastchat.model import get_conversation_template
        conv = get_conversation_template("vicuna")
        conv.append_message(conv.roles[0], prompt)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
    elif "llama2" in model_name:
        prompt = f"[INST]{prompt}[/INST]"
    elif "Llama-3.1" in model_name or "Qwen2.5" in model_name:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    elif "xgen" in model_name:
        header = (
            "A chat between a curious human and an artificial intelligence assistant. "
            "The assistant gives helpful, detailed, and polite answers to the human's questions.\n\n"
        )
        prompt = header + f" ### Human: {prompt}\n###"
    elif "internlm" in model_name:
        prompt = f"<|User|>:{prompt}<eoh>\n<|Bot|>:"
    return prompt

def post_process(response, model_name):
    if "xgen" in model_name:
        response = response.strip().replace("Assistant:", "")
    elif "internlm" in model_name:
        response = response.split("<eoa>")[0]
    return response

def get_query_start(
    prompt_format,
    json_obj,
    final_input_text,
    input_ids,
    tokenizer,
    add_special_tokens,
):
    query_text = prompt_format.split("{context}", 1)[1].format(
        **json_obj
    ).rstrip()
    query_char_start = final_input_text.rfind(query_text)
    if query_char_start < 0:
        raise ValueError("LongBench query suffix not found")

    prefix_ids = tokenizer(
        final_input_text[:query_char_start],
        truncation=False,
        add_special_tokens=add_special_tokens,
    )["input_ids"]

    query_start = 0
    for full_token, prefix_token in zip(input_ids, prefix_ids):
        if full_token != prefix_token:
            break
        query_start += 1
    return query_start

@torch.inference_mode()
def duoattention_generate(
    model,
    input_ids,
    query_start,
    max_new_tokens,
    eos_token_ids,
    min_new_tokens=0,
):
    if isinstance(eos_token_ids, int):
        eos_token_ids = {eos_token_ids}
    else:
        eos_token_ids = set(eos_token_ids)

    context_outputs = model(
        input_ids=input_ids[:, :query_start],
        use_cache=True,
    )
    outputs = model(
        input_ids=input_ids[:, query_start:],
        past_key_values=context_outputs.past_key_values,
        use_cache=True,
    )

    generated_ids = []
    for step in range(max_new_tokens):
        logits = outputs.logits[:, -1, :]
        if step < min_new_tokens:
            logits[:, list(eos_token_ids)] = -float("inf")
        next_token = logits.argmax(dim=-1, keepdim=True)
        generated_ids.append(next_token)
        if next_token.item() in eos_token_ids or step + 1 == max_new_tokens:
            break
        outputs = model(
            input_ids=next_token,
            past_key_values=outputs.past_key_values,
            use_cache=True,
        )

    return torch.cat(generated_ids, dim=-1)[0]

def get_pred(rank, world_size, data, max_length, max_gen, prompt_format, dataset, device, model_name, model2path, out_path):
    seed_everything(42)
    device = torch.device(f'cuda:{rank}')
    model, tokenizer = load_model_and_tokenizer(model2path[model_name], model_name, device)
    full_attention_heads, search_sink_size, search_recent_size = load_attn_pattern(
        DUO_PATTERN_DIR
    )
    full_attention_heads, actual_sparsity = sparsify_attention_heads(
        full_attention_heads,
        sparsity=DUO_SPARSITY,
    )
    enable_duo_attention_eval(
        model,
        full_attention_heads,
        DUO_SINK_SIZE,
        DUO_RECENT_SIZE,
    )
    official_forward = model.forward

    def _forward_compat(self, *forward_args, **forward_kwargs):
        forward_kwargs.pop("cache_position", None)
        return official_forward(*forward_args, **forward_kwargs)

    model.forward = types.MethodType(_forward_compat, model)
    model._supports_cache_class = False
    fout = open(out_path, "w", encoding="utf-8")
    for json_obj in tqdm(data):
        prompt = prompt_format.format(**json_obj)
        # truncate to fit max_length (we suggest truncate in the middle, since the left and right side may contain crucial instructions)
        tokenized_prompt = tokenizer(prompt, truncation=False, return_tensors="pt").input_ids[0]
        if "chatglm3" in model_name:
            tokenized_prompt = tokenizer(prompt, truncation=False, return_tensors="pt", add_special_tokens=False).input_ids[0]
        if len(tokenized_prompt) > max_length:
            half = int(max_length/2)
            prompt = tokenizer.decode(tokenized_prompt[:half], skip_special_tokens=True)+tokenizer.decode(tokenized_prompt[-half:], skip_special_tokens=True)
        if dataset not in ["trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"]: # chat models are better off without build prompts on these tasks
            prompt = build_chat(tokenizer, prompt, model_name)
        if "chatglm3" in model_name:
            if dataset in ["trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"]:
                input = tokenizer(prompt, truncation=False, return_tensors="pt").to(device)
            else:
                input = prompt.to(device)
        elif "Llama-3.1" in model_name or "Qwen2.5" in model_name:
            input = tokenizer(
                prompt,
                truncation=False,
                return_tensors="pt",
                add_special_tokens=False,
            ).to(device)
        else:
            input = tokenizer(prompt, truncation=False, return_tensors="pt").to(device)
        query_start = get_query_start(
            prompt_format,
            json_obj,
            prompt,
            input.input_ids[0].tolist(),
            tokenizer,
            add_special_tokens=True,
        )
        if dataset == "samsum": # prevent illegal output on samsum (model endlessly repeat "\nDialogue"), might be a prompting issue
            eos_token_ids = [
                tokenizer.eos_token_id,
                tokenizer.encode("\n", add_special_tokens=False)[-1],
            ]
            min_new_tokens = 1
        else:
            eos_token_ids = model.generation_config.eos_token_id
            min_new_tokens = 0
        output = duoattention_generate(
            model,
            input.input_ids,
            query_start,
            max_gen,
            eos_token_ids,
            min_new_tokens,
        )
        pred = tokenizer.decode(output, skip_special_tokens=True)
        pred = post_process(pred, model_name)
        json.dump({"pred": pred, "answers": json_obj["answers"], "all_classes": json_obj["all_classes"], "length": json_obj["length"]}, fout, ensure_ascii=False)
        fout.write('\n')
    fout.close()

def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)

def load_model_and_tokenizer(path, model_name, device):
    if "chatglm" in model_name or "internlm" in model_name or "xgen" in model_name:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device)
    elif "llama2" in model_name:
        tokenizer = LlamaTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(
            path,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
        ).to(device)
    elif "Qwen2.5" in model_name:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False)
        config = AutoConfig.from_pretrained(path, trust_remote_code=True)
        config.rope_scaling = {"factor": 4.0, "type": "yarn"}
        model = AutoModelForCausalLM.from_pretrained(path, config=config, trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2").to(device)
    elif "Llama-3.1" in model_name:
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False)
        model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2").to(device)
    elif "longchat" in model_name or "vicuna" in model_name:
        from fastchat.model import load_model
        replace_llama_attn_with_flash_attn()
        model, _ = load_model(
            path,
            device='cpu',
            num_gpus=0,
            load_8bit=False,
            cpu_offloading=False,
            debug=False,
        )
        model = model.to(device)
        model = model.bfloat16()
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False)
    model = model.eval()
    return model, tokenizer

if __name__ == '__main__':
    seed_everything(42)
    args = parse_args()
    world_size = torch.cuda.device_count()
    mp.set_start_method('spawn', force=True)

    model2path = json.load(open(os.path.join(BENCHMARK_DIR, "config/model2path.json"), "r"))
    model2maxlen = json.load(open(os.path.join(BENCHMARK_DIR, "config/model2maxlen.json"), "r"))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_name = args.model
    # define your model
    max_length = model2maxlen[model_name]
    if args.e:
        datasets = ["qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "gov_report", "multi_news", \
            "trec", "triviaqa", "samsum", "passage_count", "passage_retrieval_en", "lcc", "repobench-p"]
    else:
        datasets = ["narrativeqa", "qasper", "multifieldqa_en", "multifieldqa_zh", "hotpotqa", "2wikimqa", "musique", \
                    "dureader", "gov_report", "qmsum", "multi_news", "vcsum", "trec", "triviaqa", "samsum", "lsht", \
                    "passage_count", "passage_retrieval_en", "passage_retrieval_zh", "lcc", "repobench-p"]
    # we design specific prompt format and max generation length for each task, feel free to modify them to optimize model output
    dataset2prompt = json.load(open("config/dataset2prompt.json", "r"))
    dataset2maxlen = json.load(open("config/dataset2maxlen.json", "r"))
    # predict on each dataset
    for dataset in datasets:
        if args.e:
            data = load_dataset("json", data_files=os.path.join(DATA_DIR, "hf_snapshot_e", f"{dataset}.jsonl"), split='train')
            out_path = os.path.join(args.save_dir, "pred_e", model_name, f"{dataset}.jsonl")
        else:
            data = load_dataset("json", data_files=os.path.join(DATA_DIR, "hf_snapshot", f"{dataset}.jsonl"), split='train')
            out_path = os.path.join(args.save_dir, "pred", model_name, f"{dataset}.jsonl")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        prompt_format = dataset2prompt[dataset]
        max_gen = dataset2maxlen[dataset]
        data_all = [data_sample for data_sample in data]
        data_subsets = [data_all[i::args.n_proc] for i in range(args.n_proc)]
        rank_out_paths = [out_path + f".rank{rank}" for rank in range(args.n_proc)]
        processes = []
        for rank in range(args.n_proc):
            p = mp.Process(target=get_pred, args=(rank, args.n_proc, data_subsets[rank], max_length, \
                        max_gen, prompt_format, dataset, device, model_name, model2path, rank_out_paths[rank]))
            p.start()
            processes.append(p)
        for p in processes:
            p.join()
        with open(out_path, "w", encoding="utf-8") as fout:
            for rank_out_path in rank_out_paths:
                with open(rank_out_path, encoding="utf-8") as fin:
                    for line in fin:
                        fout.write(line)
                os.remove(rank_out_path)
