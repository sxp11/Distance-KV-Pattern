"""Qwen2 compatibility for pinned official DuoAttention evaluation behavior."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import types
from typing import Callable, Mapping

import numpy as np
import torch
from transformers.cache_utils import Cache

from .patterns import (
    PINNED_UPSTREAM_COMMIT,
    PinnedUpstreamDuoFunctions,
    load_pinned_upstream_duo_functions,
)
from .qwen_training import _apply_qwen_rotary, _qwen_rotary


@dataclass(frozen=True)
class QwenDuoEvalPreparation:
    binary_pattern: torch.Tensor
    full_attention_head_counts: tuple[int, ...]
    upstream_commit: str
    source_hashes: Mapping[str, str]
    official_eval_reference_hashes: Mapping[str, str]


@dataclass(frozen=True)
class QwenDuoKVView:
    layer_idx: int
    full_key: torch.Tensor
    full_value: torch.Tensor
    streaming_key: torch.Tensor
    streaming_value: torch.Tensor
    logical_length: int
    is_initial_prefill: bool


@dataclass(frozen=True)
class QwenDuoKVState:
    full_key: torch.Tensor
    full_value: torch.Tensor
    streaming_key: torch.Tensor
    streaming_value: torch.Tensor
    logical_length: int


class QwenDuoAttentionCache(Cache):
    """Full-head plus sink/recent streaming cache matching official eval semantics."""

    def __init__(
        self,
        *,
        binary_pattern: torch.Tensor,
        sink_size: int = 64,
        recent_size: int = 256,
    ) -> None:
        super().__init__()
        if binary_pattern.ndim != 2 or binary_pattern.numel() == 0:
            raise ValueError("binary_pattern must be a non-empty layer-by-KV-head tensor")
        if not torch.all((binary_pattern == 0) | (binary_pattern == 1)):
            raise ValueError("binary_pattern must contain only zero and one")
        if sink_size < 0 or recent_size < 0 or sink_size + recent_size <= 0:
            raise ValueError("sink_size and recent_size must define a positive cache")
        normalized = binary_pattern.detach().to(dtype=torch.float32, device="cpu")
        for row in normalized:
            full_count = int(row.sum().item())
            expected = torch.cat(
                [torch.ones(full_count), torch.zeros(row.numel() - full_count)]
            )
            if not torch.equal(row, expected):
                raise ValueError("binary_pattern must place full heads first")
        self.register_buffer("binary_pattern", normalized, persistent=True)
        self.sink_size = int(sink_size)
        self.recent_size = int(recent_size)
        self._states: list[QwenDuoKVState | None] = [None] * normalized.shape[0]
        self._pending: dict[int, QwenDuoKVView] = {}

    def _validate_layer_and_states(
        self,
        layer_idx: int,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
    ) -> None:
        if not 0 <= layer_idx < self.binary_pattern.shape[0]:
            raise IndexError(f"cache layer index out of range: {layer_idx}")
        if key_states.shape != value_states.shape or key_states.ndim != 4:
            raise ValueError("key/value states must share [batch, sequence, KV-head, dim]")
        if key_states.shape[2] != self.binary_pattern.shape[1]:
            raise ValueError("KV-head count does not match binary_pattern")
        if layer_idx in self._pending:
            raise RuntimeError(f"layer {layer_idx} already has an uncommitted KV view")

    def prepare(
        self,
        *,
        layer_idx: int,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
    ) -> QwenDuoKVView:
        self._validate_layer_and_states(layer_idx, key_states, value_states)
        full_count = int(self.binary_pattern[layer_idx].sum().item())
        current_full_key = key_states[:, :, :full_count, :]
        current_full_value = value_states[:, :, :full_count, :]
        current_streaming_key = key_states[:, :, full_count:, :]
        current_streaming_value = value_states[:, :, full_count:, :]
        prior = self._states[layer_idx]
        is_initial_prefill = prior is None
        if prior is None:
            full_key = current_full_key
            full_value = current_full_value
            streaming_key = current_streaming_key
            streaming_value = current_streaming_value
            prior_length = 0
        else:
            full_key = torch.cat([prior.full_key, current_full_key], dim=1)
            full_value = torch.cat([prior.full_value, current_full_value], dim=1)
            streaming_key = torch.cat(
                [prior.streaming_key, current_streaming_key], dim=1
            )
            streaming_value = torch.cat(
                [prior.streaming_value, current_streaming_value], dim=1
            )
            prior_length = prior.logical_length
        view = QwenDuoKVView(
            layer_idx=layer_idx,
            full_key=full_key,
            full_value=full_value,
            streaming_key=streaming_key,
            streaming_value=streaming_value,
            logical_length=prior_length + key_states.shape[1],
            is_initial_prefill=is_initial_prefill,
        )
        self._pending[layer_idx] = view
        return view

    def _compress_streaming(self, states: torch.Tensor) -> torch.Tensor:
        keep = self.sink_size + self.recent_size
        if states.shape[1] <= keep:
            return states
        parts: list[torch.Tensor] = []
        if self.sink_size:
            parts.append(states[:, : self.sink_size, :, :])
        if self.recent_size:
            parts.append(states[:, -self.recent_size :, :, :])
        return torch.cat(parts, dim=1)

    def commit(self, *, layer_idx: int, view: QwenDuoKVView) -> None:
        pending = self._pending.get(layer_idx)
        if pending is not view or view.layer_idx != layer_idx:
            raise RuntimeError("commit requires the pending view returned by prepare")
        self._states[layer_idx] = QwenDuoKVState(
            full_key=view.full_key,
            full_value=view.full_value,
            streaming_key=self._compress_streaming(view.streaming_key),
            streaming_value=self._compress_streaming(view.streaming_value),
            logical_length=view.logical_length,
        )
        del self._pending[layer_idx]

    def get_layer_state(self, layer_idx: int) -> QwenDuoKVState:
        if not 0 <= layer_idx < len(self._states):
            raise IndexError(f"cache layer index out of range: {layer_idx}")
        state = self._states[layer_idx]
        if state is None:
            raise RuntimeError(f"cache layer {layer_idx} has not been committed")
        return state

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        resolved_layer_idx = 0 if layer_idx is None else layer_idx
        if not 0 <= resolved_layer_idx < len(self._states):
            raise IndexError(f"cache layer index out of range: {resolved_layer_idx}")
        state = self._states[resolved_layer_idx]
        return 0 if state is None else state.logical_length

    def get_max_length(self) -> None:
        return None

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, object] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raise RuntimeError("QwenDuoAttentionCache requires prepare()/commit()")

    def allocated_kv_bytes(self) -> int:
        total = 0
        for state in self._states:
            if state is None:
                continue
            total += sum(
                tensor.numel() * tensor.element_size()
                for tensor in (
                    state.full_key,
                    state.full_value,
                    state.streaming_key,
                    state.streaming_value,
                )
            )
        return total


def expected_official_attention_branch_counts(
    *,
    full_attention_head_counts: tuple[int, ...],
    num_key_value_heads: int,
    decode_steps: int,
) -> dict[str, int]:
    """Count branches that the official eval actually executes for a pattern."""

    if num_key_value_heads <= 0 or decode_steps < 0:
        raise ValueError("invalid KV-head count or decode step count")
    if any(
        count < 0 or count > num_key_value_heads
        for count in full_attention_head_counts
    ):
        raise ValueError("full-head count is outside the layer KV-head range")
    return {
        "prefill_calls": len(full_attention_head_counts),
        "full_decode_calls": sum(
            count > 0 for count in full_attention_head_counts
        )
        * decode_steps,
        "streaming_decode_calls": sum(
            count < num_key_value_heads for count in full_attention_head_counts
        )
        * decode_steps,
    }


def _validate_qwen_architecture(model: torch.nn.Module) -> None:
    expected = {
        "model_type": "qwen2",
        "num_hidden_layers": 28,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
    }
    actual = {name: getattr(model.config, name, None) for name in expected}
    if actual != expected:
        raise ValueError(f"unsupported Qwen DuoAttention architecture: {actual}")
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None or len(layers) != expected["num_hidden_layers"]:
        raise ValueError("Qwen model layer structure does not match its config")


def _reorder_attention_module(
    module: torch.nn.Module,
    layer_pattern: torch.Tensor,
    upstream: PinnedUpstreamDuoFunctions,
) -> torch.Tensor:
    if hasattr(module, "full_attention_heads"):
        raise ValueError("Qwen attention module is already DuoAttention-reordered")
    repeat_q = int(module.num_key_value_groups) * int(module.head_dim)
    repeat_kv = int(module.head_dim)
    upstream.reorder_linear_weights(module.q_proj, layer_pattern, repeat_q, "out")
    upstream.reorder_linear_weights(module.k_proj, layer_pattern, repeat_kv, "out")
    upstream.reorder_linear_weights(module.v_proj, layer_pattern, repeat_kv, "out")
    upstream.reorder_linear_weights(module.o_proj, layer_pattern, repeat_q, "in")
    reordered = upstream.reorder_full_attn_heads(layer_pattern)
    module.register_buffer("full_attention_heads", reordered)
    return reordered


def prepare_qwen_duo_eval_pattern(
    *,
    model: torch.nn.Module,
    continuous_pattern_dir: Path,
    upstream_root: Path,
    sparsity: float,
    seed: int,
) -> QwenDuoEvalPreparation:
    """Load, sparsify and reorder a Qwen pattern through exact upstream functions."""

    _validate_qwen_architecture(model)
    if not 0.0 <= sparsity <= 1.0:
        raise ValueError("sparsity must be within [0, 1]")
    upstream = load_pinned_upstream_duo_functions(upstream_root)
    scores, _search_sink_size, _search_recent_size = upstream.load_attn_pattern(
        continuous_pattern_dir
    )
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (28, 4):
        raise ValueError(
            f"Qwen DuoAttention score shape mismatch: expected=(28, 4), actual={scores.shape}"
        )
    np.random.seed(seed)
    binary, _actual_sparsity = upstream.sparsify_attention_heads(
        scores.copy(), sparsity=sparsity
    )
    binary = np.asarray(binary)
    if not np.isin(binary, (0.0, 1.0)).all():
        raise ValueError("official DuoAttention sparsification returned non-binary values")

    reordered_rows: list[torch.Tensor] = []
    layers = model.model.layers
    for layer, row in zip(layers, binary, strict=True):
        module = layer.self_attn
        layer_pattern = torch.tensor(
            row,
            device=module.q_proj.weight.device,
            dtype=module.q_proj.weight.dtype,
        )
        reordered = _reorder_attention_module(module, layer_pattern, upstream)
        full_count = int(reordered.sum().item())
        if not torch.equal(reordered[:full_count], torch.ones_like(reordered[:full_count])):
            raise ValueError("official reorder did not place full heads first")
        if not torch.equal(reordered[full_count:], torch.zeros_like(reordered[full_count:])):
            raise ValueError("official reorder did not place streaming heads last")
        reordered_rows.append(reordered.detach().cpu())

    binary_pattern = torch.stack(reordered_rows)
    return QwenDuoEvalPreparation(
        binary_pattern=binary_pattern,
        full_attention_head_counts=tuple(
            int(row.sum().item()) for row in binary_pattern
        ),
        upstream_commit=PINNED_UPSTREAM_COMMIT,
        source_hashes=upstream.source_hashes,
        official_eval_reference_hashes=upstream.official_eval_reference_hashes,
    )


def qwen2_duo_attention_forward_one_way_reordered(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    past_key_value: Cache | None = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: torch.LongTensor | None = None,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    **kwargs: object,
) -> tuple[torch.Tensor, None, Cache]:
    """Qwen API bridge for upstream one-way reordered DuoAttention eval."""

    del cache_position, kwargs
    if output_attentions:
        raise ValueError("official DuoAttention eval does not return attention weights")
    if not use_cache:
        raise ValueError("official DuoAttention eval requires use_cache=True")
    if not isinstance(past_key_value, QwenDuoAttentionCache):
        raise TypeError(
            "official Qwen DuoAttention eval requires QwenDuoAttentionCache"
        )
    if attention_mask is not None:
        raise ValueError(
            "padding attention masks are unsupported by this official kernel path"
        )
    if not hasattr(self, "duo_flash_attention_func"):
        raise RuntimeError("Qwen attention module has no official FlashAttention function")
    self.duo_prefill_calls = int(getattr(self, "duo_prefill_calls", 0))
    self.duo_full_decode_calls = int(getattr(self, "duo_full_decode_calls", 0))
    self.duo_streaming_decode_calls = int(
        getattr(self, "duo_streaming_decode_calls", 0)
    )

    batch_size, query_length, _ = hidden_states.shape
    query_states = self.q_proj(hidden_states).view(
        batch_size, query_length, self.num_heads, self.head_dim
    )
    key_states = self.k_proj(hidden_states).view(
        batch_size, query_length, self.num_key_value_heads, self.head_dim
    )
    value_states = self.v_proj(hidden_states).view(
        batch_size, query_length, self.num_key_value_heads, self.head_dim
    )

    if position_ids is None:
        start = past_key_value.get_seq_length(self.layer_idx)
        position_ids = torch.arange(
            start,
            start + query_length,
            device=hidden_states.device,
            dtype=torch.long,
        ).unsqueeze(0)
    if position_embeddings is None:
        cos, sin = _qwen_rotary(self, value_states, position_ids)
    else:
        cos, sin = position_embeddings
    query_states, key_states = _apply_qwen_rotary(
        query_states, key_states, cos, sin, position_ids
    )

    view = past_key_value.prepare(
        layer_idx=self.layer_idx,
        key_states=key_states,
        value_states=value_states,
    )
    flash_attention = self.duo_flash_attention_func
    if view.is_initial_prefill:
        attention_output = flash_attention(
            query_states,
            key_states,
            value_states,
            dropout_p=0.0,
            causal=True,
        )
        self.duo_prefill_calls = int(getattr(self, "duo_prefill_calls", 0)) + 1
    else:
        num_full_kv_heads = int(self.full_attention_heads.sum().item())
        num_full_query_heads = num_full_kv_heads * self.num_key_value_groups
        full_output = None
        streaming_output = None
        if num_full_query_heads:
            full_output = flash_attention(
                query_states[:, :, :num_full_query_heads, :],
                view.full_key,
                view.full_value,
                dropout_p=0.0,
                causal=True,
            )
            self.duo_full_decode_calls = int(
                getattr(self, "duo_full_decode_calls", 0)
            ) + 1
        if num_full_query_heads < self.num_heads:
            streaming_output = flash_attention(
                query_states[:, :, num_full_query_heads:, :],
                view.streaming_key,
                view.streaming_value,
                dropout_p=0.0,
                causal=True,
            )
            self.duo_streaming_decode_calls = int(
                getattr(self, "duo_streaming_decode_calls", 0)
            ) + 1
        if full_output is None:
            if streaming_output is None:
                raise RuntimeError("DuoAttention pattern contains no query heads")
            attention_output = streaming_output
        elif streaming_output is None:
            attention_output = full_output
        else:
            attention_output = torch.cat([full_output, streaming_output], dim=2)

    past_key_value.commit(layer_idx=self.layer_idx, view=view)
    expected_shape = (
        batch_size,
        query_length,
        self.num_heads,
        self.head_dim,
    )
    if tuple(attention_output.shape) != expected_shape:
        raise ValueError(
            f"official FlashAttention output shape mismatch: "
            f"expected={expected_shape}, actual={tuple(attention_output.shape)}"
        )
    attention_output = attention_output.reshape(
        batch_size, query_length, self.hidden_size
    )
    return self.o_proj(attention_output), None, past_key_value


def enable_qwen2_duo_attention_eval(
    *,
    model: torch.nn.Module,
    continuous_pattern_dir: Path,
    upstream_root: Path,
    sparsity: float = 0.5,
    seed: int = 42,
    sink_size: int = 64,
    recent_size: int = 256,
    flash_attention_func: Callable[..., torch.Tensor] | None = None,
) -> QwenDuoEvalPreparation:
    """Install Qwen compatibility around the pinned official eval behavior."""

    prepared = prepare_qwen_duo_eval_pattern(
        model=model,
        continuous_pattern_dir=continuous_pattern_dir,
        upstream_root=upstream_root,
        sparsity=sparsity,
        seed=seed,
    )
    if flash_attention_func is None:
        from flash_attn import flash_attn_func

        flash_attention_func = flash_attn_func
    for layer in model.model.layers:
        module = layer.self_attn
        module.forward = types.MethodType(
            qwen2_duo_attention_forward_one_way_reordered, module
        )
        module.duo_flash_attention_func = flash_attention_func
        module.sink_size = int(sink_size)
        module.recent_size = int(recent_size)
        module.duo_prefill_calls = 0
        module.duo_full_decode_calls = 0
        module.duo_streaming_decode_calls = 0
    return prepared
