"""Model-profile resolution and native Hugging Face loading helpers.

This module contains no attention or KV algorithm.  Dense evaluators call the
Hugging Face model directly; the helpers here only validate the selected local
checkpoint and apply the registered model-loading configuration.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from .qwen_yarn_compat import install_qwen2_static_yarn
from .registry import ModelProfile, ModelRegistryError, load_model_profile


DEFAULT_MODEL_ID = "llama31_8b_128k"
TOGETHER_LLAMA2_INST_CHAT_TEMPLATE = (
    "{% for message in messages %}{% if message['role'] == 'user' %}"
    "{{ bos_token + '[INST]\\n' + message['content'] + '\\n[/INST]\\n\\n' }}"
    "{% elif message['role'] == 'assistant' %}"
    "{{ message['content'] + eos_token }}"
    "{% else %}"
    "{{ raise_exception('Together Llama-2 template supports user/assistant roles only') }}"
    "{% endif %}{% endfor %}"
)


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ResolvedModel:
    """A validated model profile resolved to a concrete local checkpoint."""

    profile: ModelProfile
    model_path: Path
    torch_dtype_name: str
    attn_implementation: str

    @property
    def model_id(self) -> str:
        return self.profile.model_id

    @property
    def trust_remote_code(self) -> bool:
        return bool(self.profile.payload["loading"]["trust_remote_code"])

    def provenance(self) -> dict[str, Any]:
        local_config = self.model_path / "config.json"
        payload = self.profile.payload
        return {
            "model_id": self.model_id,
            "display_name": payload["display_name"],
            "source_model_id": payload["source_model_id"],
            "source_revision": payload.get("source_revision"),
            "model_name_or_path": str(self.model_path),
            "model_profile": str(self.profile.path),
            "model_profile_sha256": _file_sha256(self.profile.path),
            "local_config_sha256": (
                _file_sha256(local_config) if local_config.is_file() else None
            ),
            "family": payload["family"],
            "architecture": payload["architecture"],
            "attention": self.profile.attention,
            "context": self.profile.context,
            "torch_dtype": self.torch_dtype_name,
            "attn_implementation": self.attn_implementation,
            "trust_remote_code": self.trust_remote_code,
        }


def add_model_arguments(
    parser: argparse.ArgumentParser, *, default_model_id: str = DEFAULT_MODEL_ID
) -> None:
    """Add stable model-profile selection arguments to a CLI parser."""

    parser.add_argument(
        "--model-id",
        default=default_model_id,
        help="Stable ID from configs/models/*.json.",
    )
    parser.add_argument(
        "--model-name-or-path",
        default=None,
        help=(
            "Optional local checkpoint override for the selected model ID. "
            "The checkpoint architecture is validated before model loading."
        ),
    )


def resolve_model_from_args(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> ResolvedModel:
    """Resolve CLI model settings and fill profile-backed loading defaults."""

    try:
        profile = load_model_profile(str(args.model_id))
        if args.model_name_or_path is None:
            model_path = profile.require_local_model()
        else:
            model_path = Path(args.model_name_or_path).expanduser().resolve()
            if not model_path.is_dir():
                raise ModelRegistryError(
                    f"model path override does not exist: {model_path}"
                )
        loading = profile.payload["loading"]
        dtype_name = (
            str(args.torch_dtype)
            if getattr(args, "torch_dtype", None) is not None
            else str(loading["torch_dtype"])
        )
        attn_implementation = (
            str(args.attn_implementation)
            if getattr(args, "attn_implementation", None) is not None
            else str(loading["attn_implementation"])
        )
        args.model_name_or_path = str(model_path)
        args.torch_dtype = dtype_name
        args.attn_implementation = attn_implementation
        resolved = ResolvedModel(
            profile=profile,
            model_path=model_path,
            torch_dtype_name=dtype_name,
            attn_implementation=attn_implementation,
        )
        args.resolved_model = resolved
        return resolved
    except ModelRegistryError as exc:
        parser.error(str(exc))
        raise AssertionError("argparse.error must not return") from exc


def resolve_torch_dtype(name: str) -> torch.dtype:
    try:
        return {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[name]
    except KeyError as exc:
        raise ModelRegistryError(f"unsupported torch dtype: {name!r}") from exc


def _config_value(config: object, name: str) -> object:
    value = getattr(config, name, None)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ModelRegistryError(f"loaded config has invalid {name}: {value!r}")
    return value


def validate_loaded_config(config: object, resolved: ResolvedModel) -> None:
    profile = resolved.profile.payload
    attention = resolved.profile.attention
    expected = {
        "num_hidden_layers": int(attention["num_hidden_layers"]),
        "num_attention_heads": int(attention["num_attention_heads"]),
        "num_key_value_heads": int(attention["num_key_value_heads"]),
    }
    actual = {name: _config_value(config, name) for name in expected}
    if actual != expected:
        raise ModelRegistryError(
            f"model {resolved.model_id!r} architecture mismatch: "
            f"expected={expected}, actual={actual}"
        )
    if getattr(config, "model_type", None) != profile["family"]:
        raise ModelRegistryError(
            f"model {resolved.model_id!r} family mismatch: "
            f"expected={profile['family']!r}, actual={getattr(config, 'model_type', None)!r}"
        )
    max_positions = _config_value(config, "max_position_embeddings")
    context = resolved.profile.context
    expected_positions = int(
        context["checkpoint_max_tokens"]
        if context["extension"] == "static_yarn"
        else context["evaluation_max_tokens"]
    )
    if max_positions != expected_positions:
        raise ModelRegistryError(
            f"model {resolved.model_id!r} context mismatch: "
            f"expected={expected_positions}, actual={max_positions}"
        )


def load_model_config(resolved: ResolvedModel) -> object:
    """Load and validate the profile-specific Hugging Face config."""

    overrides = dict(resolved.profile.context["runtime_config_overrides"])
    config = AutoConfig.from_pretrained(
        resolved.model_path,
        local_files_only=True,
        trust_remote_code=resolved.trust_remote_code,
    )
    for name, value in overrides.items():
        setattr(config, name, value)
    validate_loaded_config(config, resolved)
    return config


def load_tokenizer(resolved: ResolvedModel, *, use_fast: bool = True) -> object:
    tokenizer = AutoTokenizer.from_pretrained(
        resolved.model_path,
        local_files_only=True,
        trust_remote_code=resolved.trust_remote_code,
        use_fast=use_fast,
    )
    chat_policy = resolved.profile.payload["prompting"]["chat_template"]
    if chat_policy == "together_llama2_inst_v1":
        tokenizer.chat_template = TOGETHER_LLAMA2_INST_CHAT_TEMPLATE
    elif chat_policy == "tokenizer" and not tokenizer.chat_template:
        raise ModelRegistryError(
            f"model {resolved.model_id!r} requires a tokenizer-provided chat template"
        )
    return tokenizer


def load_causal_lm(resolved: ResolvedModel) -> object:
    """Load a native Hugging Face causal LM using the registered model config."""

    config = load_model_config(resolved)
    model = AutoModelForCausalLM.from_pretrained(
        resolved.model_path,
        config=config,
        torch_dtype=resolve_torch_dtype(resolved.torch_dtype_name),
        attn_implementation=resolved.attn_implementation,
        trust_remote_code=resolved.trust_remote_code,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    if resolved.profile.context["extension"] == "static_yarn":
        if resolved.profile.payload["family"] != "qwen2":
            raise ModelRegistryError(
                "the pinned static-YaRN compatibility path currently supports Qwen2 only"
            )
        install_qwen2_static_yarn(model, config)
    return model


def write_resolved_model_json(path: Path, resolved: ResolvedModel) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(resolved.provenance(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
