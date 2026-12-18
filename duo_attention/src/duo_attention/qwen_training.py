"""Qwen2 training compatibility for upstream DuoAttention head identification.

This module preserves DuoAttention's original optimization variable: one soft
full-attention score per layer and KV head.  A GQA KV-head score is expanded to
all query heads in that KV group only while mixing the two attention outputs.
"""

from __future__ import annotations

import types
from typing import Callable

import torch
from torch import nn
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb


AttentionFunction = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor
]


def duo_attention_lr_lambda(step: int, num_steps: int) -> float:
    """Return the upstream DuoAttention warmup/decay multiplier."""

    if step < 0 or num_steps <= 0:
        raise ValueError("step must be non-negative and num_steps must be positive")
    ramp = max(num_steps // 5, 1)
    return min(
        1.0,
        max((step + 1) / ramp, 0.1),
        max((num_steps - step) / ramp, 0.1),
    )


@torch.no_grad()
def clamp_duo_score_parameters(scores: list[nn.Parameter]) -> None:
    """Apply the upstream [0, 1] score clamp before every optimization step."""

    for score in scores:
        score.clamp_(0, 1)


def materialize_qwen_score_tensor(score: object) -> torch.Tensor:
    """Convert an FSDP2 DTensor score to a differentiable full Tensor."""

    full_tensor = getattr(score, "full_tensor", None)
    if full_tensor is not None:
        return full_tensor()
    if not isinstance(score, torch.Tensor):
        raise TypeError(f"expected a Tensor-like DuoAttention score, got {type(score)!r}")
    return score


def qwen_ulysses_head_layout(
    num_query_heads: int, num_key_value_heads: int, world_size: int
) -> tuple[int, int]:
    """Return per-rank Q/KV heads for the official Ulysses all-to-all path."""

    if min(num_query_heads, num_key_value_heads, world_size) <= 0:
        raise ValueError("Qwen Ulysses head layout dimensions must be positive")
    if num_query_heads % world_size or num_key_value_heads % world_size:
        raise ValueError(
            "Qwen Ulysses head layout requires Q and KV heads divisible by world_size"
        )
    return num_query_heads // world_size, num_key_value_heads // world_size


def split_qwen_sequence_for_ulysses(
    token_ids: torch.Tensor, rank: int, world_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split an already-built global sample into a rank-local Ulysses slice."""

    if token_ids.ndim != 1:
        raise ValueError("Qwen Ulysses input must be a one-dimensional token sequence")
    if not 0 <= rank < world_size:
        raise ValueError("rank must be within world_size")
    if token_ids.numel() % world_size:
        raise ValueError("sequence length must be divisible by world_size")
    local_length = token_ids.numel() // world_size
    start = rank * local_length
    local_ids = token_ids[start : start + local_length]
    positions = torch.arange(start, start + local_length, device=token_ids.device)
    return local_ids, positions


def get_qwen_duo_attention_backend(
    name: str,
) -> tuple[Callable[..., torch.Tensor], Callable[..., torch.Tensor]]:
    """Return the official-compatible full/streaming attention pair.

    ``official`` follows upstream DuoAttention: FlashAttention for full heads
    and Block-Sparse-Attention for streaming heads.  ``sdpa`` remains an
    explicit diagnostic fallback for environments where those kernels are not
    available; it is never selected implicitly by the official path.
    """

    if name == "official":
        return full_attention_flash, streaming_attention_blocksparse
    if name == "sdpa":
        return full_attention_sdpa, streaming_attention_sdpa
    raise ValueError(f"unknown Qwen DuoAttention backend: {name!r}")


def _repeat_gqa_for_sdpa(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand KV heads for PyTorch 2.4 SDPA, which predates enable_gqa."""

    query_heads = query_states.shape[1]
    kv_heads = key_states.shape[1]
    if query_heads % kv_heads:
        raise ValueError("query heads must be divisible by KV heads")
    groups = query_heads // kv_heads
    if groups == 1:
        return key_states, value_states
    return (
        key_states.repeat_interleave(groups, dim=1),
        value_states.repeat_interleave(groups, dim=1),
    )


def generate_streaming_mask(
    seq_len: int, sink_size: int, recent_size: int, device: torch.device
) -> torch.Tensor:
    """Reproduce upstream DuoAttention's dense boolean streaming mask."""

    if seq_len <= 0 or sink_size < 0 or recent_size < 0:
        raise ValueError("invalid DuoAttention streaming-mask dimensions")
    if sink_size + recent_size <= 0:
        raise ValueError("DuoAttention must retain at least one streaming token")
    rounded = (seq_len + 7) // 8 * 8
    ones = torch.ones(rounded, rounded, dtype=torch.bool, device=device)
    causal = ~torch.triu(ones, diagonal=1)
    recent = torch.triu(ones, diagonal=-recent_size + 1)
    sink = ones.clone()
    sink[:, sink_size:] = False
    return ((recent | sink) & causal).unsqueeze(0).unsqueeze(0)


def build_blocksparse_streaming_info(
    *, sink_size: int, recent_size: int, num_query_heads: int, device: torch.device
) -> torch.Tensor:
    """Build the same 128-token block descriptor as upstream DuoAttention."""

    if sink_size <= 0 or recent_size <= 0 or num_query_heads <= 0:
        raise ValueError("sink, recent, and query-head counts must be positive")
    sink_blocks = (sink_size + 127) // 128
    recent_blocks = (recent_size + 127) // 128
    return torch.tensor(
        [sink_blocks, recent_blocks] * num_query_heads,
        dtype=torch.int32,
        device=device,
    )


def full_attention_sdpa(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    _mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Causal GQA attention with upstream's [batch, sequence, head, dim] ABI."""

    query = query_states.transpose(1, 2)
    key, value = _repeat_gqa_for_sdpa(
        query, key_states.transpose(1, 2), value_states.transpose(1, 2)
    )
    output = torch.nn.functional.scaled_dot_product_attention(
        query,
        key,
        value,
        dropout_p=0.0,
        is_causal=True,
    )
    return output.transpose(1, 2)


def streaming_attention_sdpa(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Sink-plus-recent GQA attention with the same ABI as the upstream patch."""

    seq_len = query_states.shape[1]
    query = query_states.transpose(1, 2)
    key, value = _repeat_gqa_for_sdpa(
        query, key_states.transpose(1, 2), value_states.transpose(1, 2)
    )
    output = torch.nn.functional.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=mask[:, :, :seq_len, :seq_len],
        dropout_p=0.0,
    )
    return output.transpose(1, 2)


def full_attention_flash(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    _mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Use the upstream FlashAttention ABI for Qwen's full branch."""

    del _mask
    from flash_attn import flash_attn_func

    return flash_attn_func(
        query_states,
        key_states,
        value_states,
        dropout_p=0.0,
        causal=True,
    )


def streaming_attention_blocksparse(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    streaming_info: torch.Tensor,
) -> torch.Tensor:
    """Use upstream Block-Sparse-Attention for the streaming branch."""

    if query_states.device.type != "cuda":
        raise RuntimeError("official Block-Sparse-Attention requires CUDA")
    from block_sparse_attn import block_streaming_attn_func

    batch, seq_len, query_heads, head_dim = query_states.shape
    query_unpad = query_states.reshape(batch * seq_len, query_heads, head_dim)
    key_unpad = key_states.reshape(batch * seq_len, key_states.shape[2], head_dim)
    value_unpad = value_states.reshape(batch * seq_len, value_states.shape[2], head_dim)
    cu_seqlens = torch.arange(
        0,
        (batch + 1) * seq_len,
        step=seq_len,
        dtype=torch.int32,
        device=query_states.device,
    )
    head_mask_type = torch.full(
        (query_heads,), -1, dtype=torch.int32, device=query_states.device
    )
    output = block_streaming_attn_func(
        query_unpad,
        key_unpad,
        value_unpad,
        cu_seqlens,
        cu_seqlens,
        head_mask_type,
        streaming_info,
        seq_len,
        seq_len,
        p_dropout=0.0,
        is_causal=True,
    )
    return output.reshape(batch, seq_len, query_heads, head_dim)


def streaming_attention_blocksparse_with_info(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    _legacy_mask: torch.Tensor | None,
    *,
    streaming_info: torch.Tensor,
) -> torch.Tensor:
    """Adapt the Qwen four-argument ABI to the official Ulysses callback.

    Qwen's patched forward still passes its legacy dense-mask slot.  The
    Block-Sparse kernel instead receives the compact block descriptor, so the
    legacy slot must be consumed explicitly rather than forwarded as a second
    ``streaming_info`` positional argument.
    """

    return streaming_attention_blocksparse(
        query_states, key_states, value_states, streaming_info
    )


def _qwen_rotary(
    module: nn.Module,
    value_states: torch.Tensor,
    position_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bridge the project 4.45 Qwen2 API and the patched per-layer ABI."""

    try:
        return module.rotary_emb(value_states, position_ids)
    except (TypeError, RuntimeError):
        seq_len = int(position_ids.max().item()) + 1
        cos, sin = module.rotary_emb(value_states.transpose(1, 2), seq_len=seq_len)
        # The legacy per-layer rotary module returns a prefix cache [seq, dim].
        # Ulysses ranks own non-zero global positions, so select their exact
        # positions instead of broadcasting the full global prefix.
        if cos.ndim == 2:
            cos = cos[position_ids]
            sin = sin[position_ids]
        return cos, sin


def _apply_qwen_rotary(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bridge the position-id argument removed from Qwen2 in 4.45."""

    if cos.ndim == 2:
        # The legacy rotary cache is [sequence, dim], while
        # apply_rotary_pos_emb expects [batch, sequence, dim] before its
        # head-axis unsqueeze for q/k shaped [batch, heads, sequence, dim].
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
        rotated = apply_rotary_pos_emb(
            query_states.transpose(1, 2),
            key_states.transpose(1, 2),
            cos,
            sin,
            position_ids,
        )
        return rotated[0].transpose(1, 2), rotated[1].transpose(1, 2)
    return apply_rotary_pos_emb(
        query_states, key_states, cos, sin, position_ids, unsqueeze_dim=2
    )


def qwen2_duo_attention_forward_two_way(
    self: nn.Module,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    past_key_value: object | None = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    **kwargs: object,
) -> tuple[torch.Tensor, None, object | None]:
    """Compute frozen Dense and trainable streaming branches like upstream."""

    del attention_mask, output_attentions, use_cache, kwargs
    batch_x_two, seq_len, _ = hidden_states.shape
    if batch_x_two % 2:
        raise ValueError("DuoAttention two-way forward requires an even batch")
    if position_ids is None:
        position_ids = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)
    batch = batch_x_two // 2
    dense_hidden = hidden_states[:batch]
    streaming_hidden = hidden_states[batch:]

    def project(states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        query = self.q_proj(states).view(batch, seq_len, self.num_heads, self.head_dim)
        key = self.k_proj(states).view(
            batch, seq_len, self.num_key_value_heads, self.head_dim
        )
        value = self.v_proj(states).view(
            batch, seq_len, self.num_key_value_heads, self.head_dim
        )
        return query, key, value

    with torch.no_grad():
        dense_query, dense_key, dense_value = project(dense_hidden)
    stream_query, stream_key, stream_value = project(streaming_hidden)
    cos, sin = _qwen_rotary(self, dense_value, position_ids)
    with torch.no_grad():
        dense_query, dense_key = _apply_qwen_rotary(
            dense_query, dense_key, cos, sin, position_ids
        )
        dense_output = self.duo_full_attention(
            dense_query, dense_key, dense_value, None
        )
    stream_query, stream_key = _apply_qwen_rotary(
        stream_query, stream_key, cos, sin, position_ids
    )
    stream_output = self.duo_streaming_attention(
        stream_query, stream_key, stream_value, self.duo_streaming_mask
    )

    full_attention_heads = materialize_qwen_score_tensor(self.full_attention_heads)
    head_gate = (
        full_attention_heads.clamp(0, 1)
        .view(1, 1, self.num_key_value_heads, 1, 1)
        .expand(1, 1, self.num_key_value_heads, self.num_key_value_groups, 1)
        .reshape(1, 1, self.num_heads, 1)
    )
    mixed = (1 - head_gate) * stream_output + head_gate * dense_output
    with torch.no_grad():
        dense_output = self.o_proj(dense_output.reshape(batch, seq_len, self.hidden_size))
    mixed = self.o_proj(mixed.reshape(batch, seq_len, self.hidden_size))
    return torch.cat((dense_output, mixed), dim=0), None, past_key_value


def enable_qwen2_duo_attention_training(
    model: nn.Module,
    *,
    sink_size: int,
    recent_size: int,
    max_length: int,
    initial_value: float = 1.0,
    full_attention: Callable[..., torch.Tensor] = full_attention_sdpa,
    streaming_attention: Callable[..., torch.Tensor] = streaming_attention_sdpa,
) -> int:
    """Install trainable layer-by-KV-head gates on a Qwen2 causal LM."""

    if getattr(model.config, "model_type", None) != "qwen2":
        raise ValueError("Qwen2 DuoAttention patch requires model_type='qwen2'")
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    mask = generate_streaming_mask(max_length, sink_size, recent_size, device)
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        raise ValueError("Qwen2 model exposes no model.layers")
    trainable = 0
    for layer in layers:
        module = layer.self_attn
        module.forward = types.MethodType(qwen2_duo_attention_forward_two_way, module)
        module.duo_full_attention = full_attention
        module.duo_streaming_attention = streaming_attention
        module.register_buffer("duo_streaming_mask", mask, persistent=False)
        module.register_parameter(
            "full_attention_heads",
            nn.Parameter(
                torch.full(
                    (module.num_key_value_heads,),
                    initial_value,
                    device=device,
                    dtype=dtype,
                )
            ),
        )
        trainable += module.num_key_value_heads
    expected = int(model.config.num_hidden_layers) * int(
        model.config.num_key_value_heads
    )
    if trainable != expected:
        raise ValueError(f"installed {trainable} DuoAttention scores, expected {expected}")
    return trainable


def freeze_except_duo_scores(model: nn.Module) -> list[nn.Parameter]:
    """Freeze model weights and return only DuoAttention score parameters."""

    scores: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.endswith("full_attention_heads")
        if parameter.requires_grad:
            scores.append(parameter)
    expected = int(model.config.num_hidden_layers)
    if len(scores) != expected:
        raise ValueError(f"found {len(scores)} score tensors, expected {expected}")
    return scores
