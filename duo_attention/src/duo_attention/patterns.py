"""Deterministic DuoAttention pattern auditing and cost accounting."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch

from .registry import ModelProfile, ModelRegistryError


class DuoAttentionPatternError(ValueError):
    """Raised when an upstream DuoAttention pattern violates its contract."""


PINNED_UPSTREAM_COMMIT = "fe93c314ae87306ef6629dc16713250b4718ffe7"
PINNED_UPSTREAM_FILE_HASHES = {
    "duo_attn/utils.py": "cd68de20d6928b90dad242811b61ef3358917d4fadd687b347055d32a9849c7c",
    "duo_attn/patch/utils.py": "139ed8b7b0080a2ff49df768d48b87ca2093f3e7374a84307c29d61432b88069",
    "duo_attn/patch/llama.py": "632451d937c8d25e7e090bf2542e2c84d5a09ba4704bac251ab904ff09035bc0",
}
PINNED_UPSTREAM_FUNCTION_HASHES = {
    "load_attn_pattern": "52688e1457073d8d9a40d2aee9d99418bb6602508a65ac7929bf35a8f95a908c",
    "sparsify_attention_heads": "4dcc0efc1b254cf6fe0bbe9b2dd9fc826e33776f934c16d404d5575732a297d2",
    "reorder_linear_weights": "f2c5ad9db01c06d186b67b61ccbe528100f1c1c1ec0d70863252bc43b673dc93",
    "reorder_full_attn_heads": "23caa60ad32b8c52cd77f4438735fabc79d727ef0ead07e0d83cc64ce0fbf5ec",
    "llama_duo_attention_forward_one_way_reordered": "b4159b6656bb7dcceca7a61e9d7e306a9e2b73da93571e81a9c8b294c25fb042",
}


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class PinnedUpstreamDuoFunctions:
    """Exact functions compiled from the pinned DuoAttention source files."""

    load_attn_pattern: Callable[..., object]
    sparsify_attention_heads: Callable[..., object]
    reorder_linear_weights: Callable[..., object]
    reorder_full_attn_heads: Callable[..., object]
    source_hashes: Mapping[str, str]
    official_eval_reference_hashes: Mapping[str, str]


def _extract_pinned_functions(
    *,
    path: Path,
    relative_path: str,
    required_names: tuple[str, ...],
    namespace: dict[str, object],
) -> tuple[dict[str, Callable[..., object]], dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual_file_hash = file_sha256(path)
    expected_file_hash = PINNED_UPSTREAM_FILE_HASHES[relative_path]
    if actual_file_hash != expected_file_hash:
        raise DuoAttentionPatternError(
            f"pinned upstream file hash mismatch for {relative_path}: "
            f"expected={expected_file_hash}, actual={actual_file_hash}"
        )

    source = path.read_text(encoding="utf-8")
    definitions: dict[str, ast.FunctionDef] = {}
    function_hashes: dict[str, str] = {}
    for node in ast.parse(source, filename=str(path)).body:
        if isinstance(node, ast.FunctionDef) and node.name in required_names:
            segment = ast.get_source_segment(source, node)
            if segment is None:
                raise DuoAttentionPatternError(
                    f"cannot isolate pinned upstream function {node.name}"
                )
            actual_function_hash = sha256(segment.encode("utf-8")).hexdigest()
            expected_function_hash = PINNED_UPSTREAM_FUNCTION_HASHES[node.name]
            if actual_function_hash != expected_function_hash:
                raise DuoAttentionPatternError(
                    f"pinned upstream function hash mismatch for {node.name}: "
                    f"expected={expected_function_hash}, actual={actual_function_hash}"
                )
            definitions[node.name] = node
            function_hashes[node.name] = actual_function_hash

    missing = [name for name in required_names if name not in definitions]
    if missing:
        raise DuoAttentionPatternError(
            f"missing pinned upstream function definitions: {missing}"
        )
    module = ast.fix_missing_locations(
        ast.Module(body=[definitions[name] for name in required_names], type_ignores=[])
    )
    exec_namespace = dict(namespace)
    exec(compile(module, str(path), "exec"), exec_namespace)
    functions = {name: exec_namespace[name] for name in required_names}
    return functions, function_hashes


def load_pinned_upstream_duo_functions(
    upstream_root: Path,
) -> PinnedUpstreamDuoFunctions:
    """Load only audited official functions, avoiding unrelated upstream imports."""

    upstream_root = upstream_root.resolve()
    pattern_relative = "duo_attn/utils.py"
    reorder_relative = "duo_attn/patch/utils.py"
    llama_relative = "duo_attn/patch/llama.py"
    pattern_functions, pattern_hashes = _extract_pinned_functions(
        path=upstream_root / pattern_relative,
        relative_path=pattern_relative,
        required_names=("load_attn_pattern", "sparsify_attention_heads"),
        namespace={"json": json, "np": np, "os": os},
    )
    reorder_functions, reorder_hashes = _extract_pinned_functions(
        path=upstream_root / reorder_relative,
        relative_path=reorder_relative,
        required_names=("reorder_linear_weights", "reorder_full_attn_heads"),
        namespace={"torch": torch, "np": np, "os": os},
    )

    llama_path = upstream_root / llama_relative
    actual_llama_hash = file_sha256(llama_path)
    expected_llama_hash = PINNED_UPSTREAM_FILE_HASHES[llama_relative]
    if actual_llama_hash != expected_llama_hash:
        raise DuoAttentionPatternError(
            f"pinned upstream file hash mismatch for {llama_relative}: "
            f"expected={expected_llama_hash}, actual={actual_llama_hash}"
        )
    llama_source = llama_path.read_text(encoding="utf-8")
    llama_function_hash = None
    for node in ast.parse(llama_source, filename=str(llama_path)).body:
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "llama_duo_attention_forward_one_way_reordered"
        ):
            segment = ast.get_source_segment(llama_source, node)
            if segment is not None:
                llama_function_hash = sha256(segment.encode("utf-8")).hexdigest()
            break
    expected_llama_function_hash = PINNED_UPSTREAM_FUNCTION_HASHES[
        "llama_duo_attention_forward_one_way_reordered"
    ]
    if llama_function_hash != expected_llama_function_hash:
        raise DuoAttentionPatternError(
            "pinned upstream official eval function hash mismatch: "
            f"expected={expected_llama_function_hash}, actual={llama_function_hash}"
        )

    return PinnedUpstreamDuoFunctions(
        load_attn_pattern=pattern_functions["load_attn_pattern"],
        sparsify_attention_heads=pattern_functions["sparsify_attention_heads"],
        reorder_linear_weights=reorder_functions["reorder_linear_weights"],
        reorder_full_attn_heads=reorder_functions["reorder_full_attn_heads"],
        source_hashes={
            pattern_relative: PINNED_UPSTREAM_FILE_HASHES[pattern_relative],
            reorder_relative: PINNED_UPSTREAM_FILE_HASHES[reorder_relative],
            **pattern_hashes,
            **reorder_hashes,
        },
        official_eval_reference_hashes={
            llama_relative: actual_llama_hash,
            "llama_duo_attention_forward_one_way_reordered": llama_function_hash,
        },
    )


@dataclass(frozen=True)
class DuoAttentionScores:
    """An upstream layer-by-KV-head score matrix and its training metadata."""

    source_dir: Path
    scores: np.ndarray
    config: dict[str, Any]

    @property
    def sink_size(self) -> int:
        return int(self.config["sink_size"])

    @property
    def recent_size(self) -> int:
        return int(self.config["recent_size"])


def load_official_scores(source_dir: Path, profile: ModelProfile) -> DuoAttentionScores:
    """Load and structurally validate an official DuoAttention score matrix."""

    score_path = source_dir / "full_attention_heads.tsv"
    config_path = source_dir / "config.json"
    if not score_path.is_file() or not config_path.is_file():
        raise DuoAttentionPatternError(f"incomplete DuoAttention pattern: {source_dir}")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        scores = np.loadtxt(score_path, dtype=np.float64, delimiter="\t", ndmin=2)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise DuoAttentionPatternError(f"cannot load {source_dir}: {exc}") from exc
    expected_shape = (
        int(profile.attention["num_hidden_layers"]),
        int(profile.attention["num_key_value_heads"]),
    )
    if scores.shape != expected_shape:
        raise DuoAttentionPatternError(
            f"pattern shape mismatch for {profile.model_id}: "
            f"expected={expected_shape}, actual={scores.shape}"
        )
    if not np.isfinite(scores).all():
        raise DuoAttentionPatternError("DuoAttention scores contain non-finite values")
    for key in ("sink_size", "recent_size", "seed"):
        value = config.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise DuoAttentionPatternError(f"invalid upstream {key}: {value!r}")
    if config["sink_size"] + config["recent_size"] <= 0:
        raise DuoAttentionPatternError("streaming cache must retain at least one token")
    return DuoAttentionScores(source_dir=source_dir, scores=scores, config=config)


def sparsify_like_upstream(
    scores: np.ndarray, *, full_kv_head_ratio: float, seed: int
) -> tuple[np.ndarray, float]:
    """Reproduce upstream seeded noise, quantile, and binary thresholding."""

    if not 0.0 <= full_kv_head_ratio <= 1.0:
        raise DuoAttentionPatternError("full_kv_head_ratio must be within [0, 1]")
    sparsity = 1.0 - full_kv_head_ratio
    rng = np.random.RandomState(seed)
    perturbed = np.clip(scores, 0.0, 1.0).copy()
    perturbed += rng.uniform(0.0, 1e-6, perturbed.shape)
    if sparsity >= 1.0:
        threshold = 2.0
    elif sparsity <= 0.0:
        threshold = -1.0
    else:
        threshold = float(np.quantile(perturbed, sparsity))
    binary = (perturbed >= threshold).astype(np.uint8)
    return binary, threshold


def pattern_cost(
    binary: np.ndarray,
    profile: ModelProfile,
    *,
    context_tokens: int,
    sink_size: int,
    recent_size: int,
) -> dict[str, Any]:
    """Compute physical KV storage for an already-binarized pattern."""

    if context_tokens <= 0:
        raise DuoAttentionPatternError("context_tokens must be positive")
    layers, kv_heads = binary.shape
    expected = (
        int(profile.attention["num_hidden_layers"]),
        int(profile.attention["num_key_value_heads"]),
    )
    if (layers, kv_heads) != expected:
        raise DuoAttentionPatternError("binary pattern no longer matches model profile")
    streaming_tokens = min(context_tokens, sink_size + recent_size)
    full_kv_heads = int(binary.sum())
    total_layer_kv_heads = layers * kv_heads
    streaming_kv_heads = total_layer_kv_heads - full_kv_heads
    retained_token_kv_head_pairs = (
        full_kv_heads * context_tokens + streaming_kv_heads * streaming_tokens
    )
    dense_token_kv_head_pairs = total_layer_kv_heads * context_tokens
    q_per_kv = profile.q_heads_per_kv_head
    return {
        "context_tokens": context_tokens,
        "sink_size": sink_size,
        "recent_size": recent_size,
        "streaming_cache_tokens": streaming_tokens,
        "full_kv_heads_across_layers": full_kv_heads,
        "streaming_kv_heads_across_layers": streaming_kv_heads,
        "full_q_heads_across_layers": full_kv_heads * q_per_kv,
        "q_heads_per_kv_head": q_per_kv,
        "retained_token_kv_head_pairs": retained_token_kv_head_pairs,
        "dense_token_kv_head_pairs": dense_token_kv_head_pairs,
        "physical_kv_keep_ratio": retained_token_kv_head_pairs
        / dense_token_kv_head_pairs,
    }


def build_pattern_artifact(
    official: DuoAttentionScores,
    profile: ModelProfile,
    *,
    full_kv_head_ratio: float,
    seed: int,
    upstream_repository: str,
    upstream_commit: str,
    checkpoint_match: str,
    search_training_sink_size: int,
    search_training_recent_size: int,
    deployment_sink_size: int,
    deployment_recent_size: int,
) -> dict[str, Any]:
    """Build a portable, deterministic artifact from official soft scores."""

    binary, threshold = sparsify_like_upstream(
        official.scores, full_kv_head_ratio=full_kv_head_ratio, seed=seed
    )
    score_path = official.source_dir / "full_attention_heads.tsv"
    config_path = official.source_dir / "config.json"
    context_tokens = int(profile.context["evaluation_max_tokens"])
    return {
        "schema_version": 1,
        "method_id": "duo_attention",
        "model_id": profile.model_id,
        "pattern_semantics": "layer_by_kv_head; 1=full, 0=sink_plus_recent",
        "source": {
            "repository": upstream_repository,
            "commit": upstream_commit,
            "pattern_directory": str(official.source_dir),
            "score_sha256": file_sha256(score_path),
            "training_config_sha256": file_sha256(config_path),
            "checkpoint_match": checkpoint_match,
        },
        "generation": {
            "full_kv_head_ratio": full_kv_head_ratio,
            "upstream_sparsity": 1.0 - full_kv_head_ratio,
            "sparsification_seed": seed,
            "upstream_seed": int(official.config["seed"]),
            "threshold_after_seeded_tie_break": threshold,
            "search_training_window": {
                "sink_size": search_training_sink_size,
                "recent_size": search_training_recent_size,
            },
            "official_deployment_window": {
                "sink_size": deployment_sink_size,
                "recent_size": deployment_recent_size,
            },
        },
        "shape": {
            "num_hidden_layers": int(binary.shape[0]),
            "num_key_value_heads": int(binary.shape[1]),
            "num_attention_heads": int(profile.attention["num_attention_heads"]),
        },
        "full_kv_head_indices_by_layer": [
            np.flatnonzero(row).astype(int).tolist() for row in binary
        ],
        "cost_at_model_context": pattern_cost(
            binary,
            profile,
            context_tokens=context_tokens,
            sink_size=deployment_sink_size,
            recent_size=deployment_recent_size,
        ),
    }


def validate_artifact(payload: dict[str, Any], profile: ModelProfile) -> None:
    """Reject a portable artifact that does not match its registered model."""

    if payload.get("schema_version") != 1 or payload.get("method_id") != "duo_attention":
        raise DuoAttentionPatternError("unsupported DuoAttention artifact")
    if payload.get("model_id") != profile.model_id:
        raise ModelRegistryError("DuoAttention artifact model_id mismatch")
    shape = payload.get("shape")
    expected = {
        "num_hidden_layers": int(profile.attention["num_hidden_layers"]),
        "num_key_value_heads": int(profile.attention["num_key_value_heads"]),
        "num_attention_heads": int(profile.attention["num_attention_heads"]),
    }
    if shape != expected:
        raise DuoAttentionPatternError(
            f"DuoAttention artifact architecture mismatch: expected={expected}, actual={shape}"
        )
    rows = payload.get("full_kv_head_indices_by_layer")
    if not isinstance(rows, list) or len(rows) != expected["num_hidden_layers"]:
        raise DuoAttentionPatternError("invalid number of pattern layers")
    for row in rows:
        if not isinstance(row, list) or any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
            or value >= expected["num_key_value_heads"]
            for value in row
        ):
            raise DuoAttentionPatternError("invalid KV-head index in pattern")
        if row != sorted(set(row)):
            raise DuoAttentionPatternError("KV-head indices must be sorted and unique")
