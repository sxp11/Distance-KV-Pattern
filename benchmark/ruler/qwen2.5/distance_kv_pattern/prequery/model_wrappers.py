import os
from typing import List

import torch
from transformers.cache_utils import DynamicCache

from distance_kv_pattern.inference.static_q_head.qwen25_q_head_inference import (
    Qwen25QHeadCache,
    install_qwen25_q_head_attention,
)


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
    token_index = torch.arange(
        context_length,
        device=distance_pattern.device,
    )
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
        distance_pattern.index_select(
            2,
            gate_index[covered],
        )
    )
    return token_pattern.unsqueeze(1)


@torch.inference_mode()
def distance_kv_generate(
    model,
    inputs,
    query_start,
    distance_pattern,
    **generation_kwargs,
):
    dense_cache = DynamicCache()
    context_outputs = model(
        input_ids=inputs.input_ids[:, :query_start],
        attention_mask=inputs.attention_mask[:, :query_start],
        past_key_values=dense_cache,
        use_cache=True,
        num_logits_to_keep=1,
    )
    assert context_outputs.past_key_values is dense_cache
    q_head_cache = Qwen25QHeadCache.from_dynamic_cache(
        dense_cache,
        keep_mask=materialize_pattern(distance_pattern, query_start),
        logical_context_length=query_start,
    )
    return model.generate(
        **inputs,
        past_key_values=q_head_cache,
        **generation_kwargs,
    )[0]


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
            attn_implementation="flash_attention_2",
        ).cuda().eval()
        install_qwen25_q_head_attention(self.model)
        self.task = os.environ["RULER_TASK"]
        self.distance_pattern = torch.load(
            os.environ["DISTANCE_KV_PATTERN_PATH"],
            map_location=self.model.device,
            weights_only=False,
        )["pattern"].bool()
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
            ).to(self.model.device)
            context_length = inputs.input_ids.shape[-1]
            query_start = get_query_start(
                self.task,
                prompt,
                inputs.input_ids[0].tolist(),
                self.tokenizer,
            )
            output = distance_kv_generate(
                self.model,
                inputs,
                query_start,
                self.distance_pattern,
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
