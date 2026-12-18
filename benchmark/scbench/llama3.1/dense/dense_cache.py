"""Dense Hugging Face cache adapter for SCBench shared-context evaluation."""

from __future__ import annotations

from collections.abc import Callable
from types import MethodType

import torch
from transformers.cache_utils import DynamicCache


class SharedContextDynamicCache(DynamicCache):
    """Keep shared-context KV while making query/answer KV disposable."""

    def __init__(
        self,
        update_global_getter: Callable[[], bool],
        num_hidden_layers: int | None = None,
    ) -> None:
        super().__init__(num_hidden_layers=num_hidden_layers)
        self._update_global_getter = update_global_getter
        self.temp_key_cache: list[torch.Tensor | list] = []
        self.temp_value_cache: list[torch.Tensor | list] = []

    @staticmethod
    def _append(
        cache: list[torch.Tensor | list], layer_idx: int, states: torch.Tensor
    ) -> None:
        while len(cache) <= layer_idx:
            cache.append([])
        if isinstance(cache[layer_idx], list):
            cache[layer_idx] = states
        else:
            cache[layer_idx] = torch.cat((cache[layer_idx], states), dim=-2)

    @staticmethod
    def _has_layer(cache: list[torch.Tensor | list], layer_idx: int) -> bool:
        return layer_idx < len(cache) and not isinstance(cache[layer_idx], list)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del cache_kwargs
        if layer_idx == 0:
            self._seen_tokens += key_states.shape[-2]

        if self._update_global_getter():
            if any(not isinstance(item, list) for item in self.temp_key_cache):
                raise RuntimeError(
                    "temporary KV must be cleared before extending shared context"
                )
            self._append(self.key_cache, layer_idx, key_states)
            self._append(self.value_cache, layer_idx, value_states)
        else:
            self._append(self.temp_key_cache, layer_idx, key_states)
            self._append(self.temp_value_cache, layer_idx, value_states)

        if self._has_layer(self.temp_key_cache, layer_idx):
            return (
                torch.cat(
                    (self.key_cache[layer_idx], self.temp_key_cache[layer_idx]), dim=-2
                ),
                torch.cat(
                    (self.value_cache[layer_idx], self.temp_value_cache[layer_idx]),
                    dim=-2,
                ),
            )
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        if layer_idx is None or not self._has_layer(self.key_cache, layer_idx):
            return 0
        return self._seen_tokens

    def clear_temp_kv_cache(self) -> None:
        if self._has_layer(self.temp_key_cache, 0):
            self._seen_tokens -= self.temp_key_cache[0].shape[-2]
        self.temp_key_cache = []
        self.temp_value_cache = []


def patch_model_for_shared_context(model):
    """Make native Transformers generation allocate the SCBench cache adapter."""

    attention = model.model.layers[0].self_attn

    def update_global_getter() -> bool:
        return getattr(attention, "update_global_past_kv", True)

    def new_cache() -> SharedContextDynamicCache:
        return SharedContextDynamicCache(
            update_global_getter=update_global_getter,
            num_hidden_layers=model.config.num_hidden_layers,
        )

    def prepare_cache_for_generation(self, generation_config, model_kwargs, *args):
        del self, generation_config, args
        model_kwargs["past_key_values"] = new_cache()

    original_prepare_inputs = model.prepare_inputs_for_generation
    original_forward = model.forward

    def prepare_inputs_for_generation(self, *args, **kwargs):
        outputs = original_prepare_inputs(*args, **kwargs)
        if kwargs.get("use_cache", True) and not isinstance(
            outputs.get("past_key_values"), SharedContextDynamicCache
        ):
            outputs["past_key_values"] = new_cache()
        return outputs

    def forward(self, *args, **kwargs):
        del self
        if "logits_to_keep" in kwargs:
            kwargs["num_logits_to_keep"] = kwargs.pop("logits_to_keep")
        return original_forward(*args, **kwargs)

    model._prepare_cache_for_generation = MethodType(
        prepare_cache_for_generation, model
    )
    model.prepare_inputs_for_generation = MethodType(
        prepare_inputs_for_generation, model
    )
    model.forward = MethodType(forward, model)
    return model
