import argparse
from copy import deepcopy

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def expand_projection(projection, groups, original_heads):
    head_dim = projection.out_features // original_heads
    projection.weight.data = (
        projection.weight.data.reshape(original_heads, head_dim, projection.in_features)
        .repeat_interleave(groups, dim=0)
        .reshape(-1, projection.in_features)
        .contiguous()
    )
    if projection.bias is not None:
        projection.bias.data = (
            projection.bias.data.reshape(original_heads, head_dim)
            .repeat_interleave(groups, dim=0)
            .reshape(-1)
            .contiguous()
        )
    projection.out_features *= groups


def convert_model(model):
    converted = deepcopy(model)
    original_kv_heads = converted.config.num_key_value_heads
    attention_heads = converted.config.num_attention_heads
    groups = attention_heads // original_kv_heads
    for layer in converted.model.layers:
        expand_projection(layer.self_attn.k_proj, groups, original_kv_heads)
        expand_projection(layer.self_attn.v_proj, groups, original_kv_heads)
        layer.self_attn.num_key_value_heads = attention_heads
        layer.self_attn.num_key_value_groups = 1
    converted.config.num_key_value_heads = attention_heads
    return converted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_path", required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.float16
    )
    converted = convert_model(model)
    converted.save_pretrained(args.output_path)
    tokenizer.save_pretrained(args.output_path)


if __name__ == "__main__":
    main()
