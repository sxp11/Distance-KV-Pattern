import types
from typing import Optional, Tuple

import torch
from flash_attn import flash_attn_func
from transformers.cache_utils import Cache
from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2Attention,
    repeat_kv,
    rotate_half,
)


def _apply_rotary(x, cos, sin):
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (x * cos) + (rotate_half(x) * sin)


def qwen_flash_attention_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value=None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
):
    bsz, q_len, _ = hidden_states.size()

    query_states = self.q_proj(hidden_states)
    key_states = self.k_proj(hidden_states)
    value_states = self.v_proj(hidden_states)

    query_states = query_states.view(
        bsz, q_len, self.num_heads, self.head_dim
    ).transpose(1, 2)
    key_states = key_states.view(
        bsz, q_len, self.num_key_value_heads, self.head_dim
    ).transpose(1, 2)
    value_states = value_states.view(
        bsz, q_len, self.num_key_value_heads, self.head_dim
    ).transpose(1, 2)

    past_length = 0
    if past_key_value is not None:
        past_length = (
            past_key_value.get_seq_length(self.layer_idx)
            if isinstance(past_key_value, Cache)
            else past_key_value[0].shape[-2]
        )
    kv_seq_len = past_length + q_len
    if position_ids is None:
        position_ids = torch.arange(
            past_length,
            kv_seq_len,
            device=hidden_states.device,
        ).unsqueeze(0)

    if position_embeddings is None:
        cos, sin = self.rotary_emb(value_states, position_ids)
    else:
        cos, sin = position_embeddings
    query_states = _apply_rotary(query_states, cos, sin)

    if isinstance(past_key_value, Cache):
        key_states, value_states = past_key_value.update(
            key_states,
            value_states,
            self.layer_idx,
            {"sin": sin, "cos": cos, "cache_position": cache_position},
        )
    elif past_key_value is not None:
        key_states = torch.cat([past_key_value[0], key_states], dim=2)
        value_states = torch.cat([past_key_value[1], value_states], dim=2)

    present_key_value = (
        past_key_value
        if isinstance(past_key_value, Cache)
        else (key_states, value_states)
    ) if use_cache else None

    key_position_ids = torch.arange(
        kv_seq_len,
        device=hidden_states.device,
    ).unsqueeze(0)
    key_cos, key_sin = self.rotary_emb(key_states, key_position_ids)
    key_states = _apply_rotary(key_states, key_cos, key_sin)

    query_states = query_states.transpose(1, 2)
    key_states = repeat_kv(key_states, self.num_key_value_groups).transpose(1, 2)
    value_states = repeat_kv(value_states, self.num_key_value_groups).transpose(1, 2)

    attn_output = flash_attn_func(
        query_states,
        key_states,
        value_states,
        dropout_p=self.attention_dropout if self.training else 0.0,
        causal=True,
    )
    attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)
    attn_output = self.o_proj(attn_output)
    return attn_output, None, present_key_value


def enable_qwen_flash_attention(model):
    for module in model.modules():
        if isinstance(module, Qwen2Attention):
            module.forward = types.MethodType(
                qwen_flash_attention_forward,
                module,
            )
    return model
