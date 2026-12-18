from collections import defaultdict
from types import MethodType
from typing import Optional, Tuple

import torch
from transformers.cache_utils import Cache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

from MoA.models.llama.modify_llama_profile import LlamaModel_get_attention_matrix_log


def Qwen2Attention_grad_analysis_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Cache] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    **kwargs,
):
    bsz, q_len, _ = hidden_states.size()
    query_states = self.q_proj(hidden_states)
    key_states = self.k_proj(hidden_states)
    value_states = self.v_proj(hidden_states)

    query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

    if position_embeddings is None:
        cos, sin = self.rotary_emb(value_states, position_ids)
    else:
        cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_value.update(
            key_states, value_states, self.layer_idx, cache_kwargs
        )

    key_states = repeat_kv(key_states, self.num_key_value_groups)
    value_states = repeat_kv(value_states, self.num_key_value_groups)
    causal_mask = attention_mask
    if causal_mask is not None:
        causal_mask = causal_mask[:, :, :, : key_states.shape[-2]]
    else:
        causal_mask = torch.full(
            (q_len, key_states.shape[-2]),
            torch.finfo(query_states.dtype).min,
            dtype=query_states.dtype,
            device=query_states.device,
        )
        causal_mask = torch.triu(causal_mask, diagonal=1)[None, None, :, :]

    self.query_states = query_states.detach()
    self.key_states = key_states.detach()
    self.value_states = value_states.detach()
    self.causal_mask = causal_mask

    attn_output = torch.nn.functional.scaled_dot_product_attention(
        query_states,
        key_states,
        value_states,
        attn_mask=causal_mask,
        dropout_p=self.attention_dropout if self.training else 0.0,
        is_causal=False,
    )
    attn_output.retain_grad()
    self.attn_output = attn_output
    attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, q_len, -1)
    return self.o_proj(attn_output), None, past_key_value


def Qwen2Model_use_attention_matrix_grad_log(self):
    self.attention_matrix_log = defaultdict(list)
    for layer in self.layers:
        layer.self_attn.forward = MethodType(
            Qwen2Attention_grad_analysis_forward, layer.self_attn
        )
    self.get_attention_matrix_log = MethodType(
        LlamaModel_get_attention_matrix_log, self
    )
