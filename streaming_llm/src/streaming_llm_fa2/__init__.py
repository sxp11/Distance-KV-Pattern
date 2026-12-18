from streaming_llm.enable_streaming_llm import enable_streaming_llm as _enable_official
from streaming_llm.kv_cache import StartRecentKVCache

from .llama_flash_attention import enable_llama_flash_attention
from .qwen_flash_attention import enable_qwen_flash_attention


def enable_streaming_llm_flash(model, start_size=4, recent_size=256):
    if "llama" in model.config.model_type:
        kv_cache = _enable_official(
            model,
            start_size=start_size,
            recent_size=recent_size,
        )
        enable_llama_flash_attention(model)
    elif model.config.model_type == "qwen2":
        kv_cache = StartRecentKVCache(
            start_size=start_size,
            recent_size=recent_size,
            k_seq_dim=2,
            v_seq_dim=2,
        )
        enable_qwen_flash_attention(model)
    else:
        raise ValueError(f"got {model.config.model_type}")
    return kv_cache


enable_streaming_llm = enable_streaming_llm_flash


__all__ = [
    "enable_streaming_llm_flash",
    "enable_streaming_llm",
    "enable_llama_flash_attention",
    "enable_qwen_flash_attention",
]
