"""Validated model profiles shared by Dense and sparse baselines."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any


METHOD_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_CONFIG_DIR = METHOD_ROOT / "configs" / "models"
_MODEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")


class ModelRegistryError(ValueError):
    """Raised when a model profile violates the project contract."""


def _mapping(payload: dict[str, Any], key: str, source: Path) -> dict[str, Any]:
    value = payload.get(key)
    if not isinstance(value, dict):
        raise ModelRegistryError(f"{source}: {key!r} must be an object")
    return value


def _positive_int(payload: dict[str, Any], key: str, source: Path) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ModelRegistryError(f"{source}: {key!r} must be a positive integer")
    return value


@dataclass(frozen=True)
class ModelProfile:
    """A validated immutable handle around a JSON model profile."""

    path: Path
    payload: dict[str, Any]

    @property
    def model_id(self) -> str:
        return str(self.payload["model_id"])

    @property
    def model_name_or_path(self) -> str | None:
        value = self.payload["model_name_or_path"]
        return None if value is None else str(value)

    @property
    def availability(self) -> str:
        return str(self.payload["availability"])

    @property
    def attention(self) -> dict[str, Any]:
        return dict(self.payload["attention"])

    @property
    def context(self) -> dict[str, Any]:
        return dict(self.payload["context"])

    @property
    def q_heads_per_kv_head(self) -> int:
        attention = self.attention
        return int(attention["num_attention_heads"]) // int(
            attention["num_key_value_heads"]
        )

    def require_local_model(self) -> Path:
        """Return the local model directory or fail before a real GPU job."""

        if self.availability != "available" or self.model_name_or_path is None:
            raise ModelRegistryError(
                f"model {self.model_id!r} is not locally available; "
                f"source={self.payload['source_model_id']!r}"
            )
        path = Path(self.model_name_or_path)
        if not path.is_absolute():
            raise ModelRegistryError(
                f"model {self.model_id!r} must use an absolute local path"
            )
        if not path.is_dir():
            raise ModelRegistryError(
                f"model directory for {self.model_id!r} does not exist: {path}"
            )
        return path


def _validate_profile(payload: dict[str, Any], source: Path) -> None:
    if payload.get("schema_version") != 1:
        raise ModelRegistryError(f"{source}: unsupported schema_version")

    model_id = payload.get("model_id")
    if not isinstance(model_id, str) or _MODEL_ID_RE.fullmatch(model_id) is None:
        raise ModelRegistryError(f"{source}: invalid model_id {model_id!r}")
    if source.stem != model_id:
        raise ModelRegistryError(
            f"{source}: filename must match model_id {model_id!r}"
        )

    for key in ("display_name", "source_model_id", "family", "architecture"):
        if not isinstance(payload.get(key), str) or not payload[key].strip():
            raise ModelRegistryError(f"{source}: {key!r} must be a non-empty string")

    availability = payload.get("availability")
    if availability not in {"available", "missing"}:
        raise ModelRegistryError(f"{source}: invalid availability {availability!r}")
    local_path = payload.get("model_name_or_path")
    if availability == "available":
        if not isinstance(local_path, str) or not Path(local_path).is_absolute():
            raise ModelRegistryError(
                f"{source}: available models require an absolute model_name_or_path"
            )
    elif local_path is not None:
        raise ModelRegistryError(
            f"{source}: missing models must use null model_name_or_path"
        )

    attention = _mapping(payload, "attention", source)
    attention_type = attention.get("type")
    if attention_type not in {"mha", "gqa"}:
        raise ModelRegistryError(f"{source}: unsupported attention type")
    _positive_int(attention, "num_hidden_layers", source)
    q_heads = _positive_int(attention, "num_attention_heads", source)
    kv_heads = _positive_int(attention, "num_key_value_heads", source)
    if q_heads % kv_heads != 0:
        raise ModelRegistryError(f"{source}: Q heads must be divisible by KV heads")
    if attention_type == "mha" and q_heads != kv_heads:
        raise ModelRegistryError(f"{source}: MHA requires equal Q and KV head counts")
    if attention_type == "gqa" and q_heads <= kv_heads:
        raise ModelRegistryError(f"{source}: GQA requires fewer KV heads than Q heads")

    context = _mapping(payload, "context", source)
    checkpoint_max = _positive_int(context, "checkpoint_max_tokens", source)
    evaluation_max = _positive_int(context, "evaluation_max_tokens", source)
    extension = context.get("extension")
    overrides = context.get("runtime_config_overrides")
    if not isinstance(extension, str) or not extension:
        raise ModelRegistryError(f"{source}: context extension must be a string")
    if not isinstance(overrides, dict):
        raise ModelRegistryError(
            f"{source}: runtime_config_overrides must be an object"
        )
    if evaluation_max > checkpoint_max and extension == "native":
        raise ModelRegistryError(
            f"{source}: extended context requires an explicit extension policy"
        )
    if extension == "static_yarn":
        rope_scaling = overrides.get("rope_scaling")
        if not isinstance(rope_scaling, dict) or rope_scaling.get("type") != "yarn":
            raise ModelRegistryError(f"{source}: static_yarn requires YaRN overrides")
        if "max_position_embeddings" in overrides:
            raise ModelRegistryError(
                f"{source}: static YaRN keeps the checkpoint's original "
                "max_position_embeddings"
            )
        if rope_scaling.get("original_max_position_embeddings") != checkpoint_max:
            raise ModelRegistryError(
                f"{source}: YaRN original length must match the checkpoint"
            )
        factor = rope_scaling.get("factor")
        if not isinstance(factor, (int, float)) or factor < 1:
            raise ModelRegistryError(f"{source}: YaRN factor must be >= 1")
        if checkpoint_max * float(factor) < evaluation_max:
            raise ModelRegistryError(
                f"{source}: YaRN factor does not cover the evaluation length"
            )

    loading = _mapping(payload, "loading", source)
    if loading.get("torch_dtype") not in {"bfloat16", "float16", "float32"}:
        raise ModelRegistryError(f"{source}: unsupported torch_dtype")
    if not isinstance(loading.get("attn_implementation"), str):
        raise ModelRegistryError(f"{source}: attn_implementation must be a string")
    if not isinstance(loading.get("trust_remote_code"), bool):
        raise ModelRegistryError(f"{source}: trust_remote_code must be boolean")

    prompting = _mapping(payload, "prompting", source)
    if prompting.get("chat_template") not in {
        "tokenizer",
        "none",
        "together_llama2_inst_v1",
    }:
        raise ModelRegistryError(f"{source}: unsupported chat_template policy")
    if not isinstance(prompting.get("helmet_requires_tokenizer_specific_manifest"), bool):
        raise ModelRegistryError(
            f"{source}: HELMET manifest ownership must be explicit"
        )


def load_model_profile(
    model_id: str,
    *,
    config_dir: Path | str = DEFAULT_MODEL_CONFIG_DIR,
    require_local: bool = False,
) -> ModelProfile:
    """Load and validate a registered model by stable project ID."""

    if _MODEL_ID_RE.fullmatch(model_id) is None:
        raise ModelRegistryError(f"invalid model_id {model_id!r}")
    path = Path(config_dir) / f"{model_id}.json"
    if not path.is_file():
        raise ModelRegistryError(f"unknown model_id {model_id!r}: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelRegistryError(f"cannot read model profile {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ModelRegistryError(f"{path}: profile root must be an object")
    _validate_profile(payload, path)
    profile = ModelProfile(path=path, payload=payload)
    if require_local:
        profile.require_local_model()
    return profile


def list_model_profiles(
    *, config_dir: Path | str = DEFAULT_MODEL_CONFIG_DIR
) -> tuple[ModelProfile, ...]:
    """Return all registered profiles in deterministic model-ID order."""

    directory = Path(config_dir)
    profiles = [
        load_model_profile(path.stem, config_dir=directory)
        for path in sorted(directory.glob("*.json"))
    ]
    model_ids = [profile.model_id for profile in profiles]
    if len(model_ids) != len(set(model_ids)):
        raise ModelRegistryError(f"duplicate model IDs in {directory}")
    return tuple(sorted(profiles, key=lambda profile: profile.model_id))
