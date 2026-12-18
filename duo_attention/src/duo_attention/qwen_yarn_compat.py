"""Static YaRN adapter for per-layer Qwen2 rotary calls on Transformers 4.45."""

from __future__ import annotations

import torch
from torch import nn
from transformers.modeling_rope_utils import _compute_yarn_parameters

from .registry import ModelRegistryError


class Qwen2StaticYarnRotaryEmbedding(nn.Module):
    """Per-layer Qwen2 rotary ABI backed by Transformers' YaRN formula."""

    def __init__(self, config: object, *, device: torch.device | None = None):
        super().__init__()
        rope_scaling = getattr(config, "rope_scaling", None)
        if not isinstance(rope_scaling, dict):
            raise ModelRegistryError("Qwen2 static YaRN requires config.rope_scaling")
        rope_type = rope_scaling.get("rope_type", rope_scaling.get("type"))
        if rope_type != "yarn":
            raise ModelRegistryError(f"expected YaRN rope type, found {rope_type!r}")
        inv_freq, attention_scaling = _compute_yarn_parameters(config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.attention_scaling = float(attention_scaling)
        self.max_position_embeddings = int(config.max_position_embeddings)
        self._set_cos_sin_cache(
            seq_len=self.max_position_embeddings,
            device=self.inv_freq.device,
            dtype=torch.get_default_dtype(),
        )

    def _set_cos_sin_cache(
        self,
        *,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.max_seq_len_cached = int(seq_len)
        positions = torch.arange(
            self.max_seq_len_cached, device=device, dtype=torch.int64
        ).type_as(self.inv_freq)
        frequencies = torch.outer(positions, self.inv_freq)
        embedding = torch.cat((frequencies, frequencies), dim=-1)
        scale = self.attention_scaling
        self.register_buffer(
            "cos_cached", (embedding.cos() * scale).to(dtype), persistent=False
        )
        self.register_buffer(
            "sin_cached", (embedding.sin() * scale).to(dtype), persistent=False
        )

    def forward(
        self, x: torch.Tensor, seq_len: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len is None:
            raise ValueError("Qwen2 rotary sequence length must be provided")
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(
                seq_len=seq_len,
                device=x.device,
                dtype=x.dtype,
            )
        return (
            self.cos_cached[:seq_len].to(dtype=x.dtype),
            self.sin_cached[:seq_len].to(dtype=x.dtype),
        )


def install_qwen2_static_yarn(model: object, config: object) -> int:
    """Install one shared YaRN rotary cache across every Qwen2 layer."""

    base_model = getattr(model, "model", None)
    layers = getattr(base_model, "layers", None)
    if layers is None:
        raise ModelRegistryError("Qwen2 model exposes no model.layers collection")
    shared_rotary = Qwen2StaticYarnRotaryEmbedding(config)
    count = 0
    for layer in layers:
        attention = getattr(layer, "self_attn", None)
        if attention is None or not hasattr(attention, "rotary_emb"):
            raise ModelRegistryError("Qwen2 layer is missing self_attn.rotary_emb")
        attention.rotary_emb = shared_rotary
        count += 1
    expected = int(config.num_hidden_layers)
    if count != expected:
        raise ModelRegistryError(
            f"installed Qwen2 YaRN on {count} layers, expected {expected}"
        )
    return count
