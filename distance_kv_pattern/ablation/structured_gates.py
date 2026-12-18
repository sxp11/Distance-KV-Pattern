"""Hard Concrete gates with ablation-specific parameter sharing."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import torch
from torch import nn

from distance_kv_pattern.training.pattern_learning.hard_concrete import (
    HardConcreteConfig,
    HardConcreteEndpointMass,
    HardConcreteSample,
    QHeadHardConcreteGates,
    hard_concrete_log_alpha_from_keep_probability,
)
from distance_kv_pattern.training.pattern_learning.q_head_trainer import (
    exact_topk_mask,
)
from distance_kv_pattern.training.pattern_learning.training_step import (
    QHeadGateInitialization,
    retrieval_scores_to_keep_probability,
)
from distance_kv_pattern.training.retrieval_initialization.retrieval_init import (
    load_retrieval_head_scores,
)


PatternStructure = Literal["head_only", "distance_only"]


class StructuredQHeadHardConcreteGates(QHeadHardConcreteGates):
    """Learn only the independent entries allowed by a structural ablation.

    The public ``shape`` remains the full layer-by-Q-head-by-distance shape
    expected by the frozen suffix runner. The trainable ``log_alpha`` tensor
    contains only independent entries and ``forward`` expands a sampled gate
    to the full shape.
    """

    head_granularity = "q_head"

    def __init__(
        self,
        full_shape: tuple[int, int, int],
        *,
        pattern_structure: PatternStructure,
        initial_keep_probability: torch.Tensor,
        head_group_size: int = 1,
        config: HardConcreteConfig | None = None,
    ) -> None:
        nn.Module.__init__(self)
        num_layers, num_q_heads, num_distances = full_shape
        self.num_layers = int(num_layers)
        self.num_heads = int(num_q_heads)
        self.num_distances = int(num_distances)
        self.pattern_structure = pattern_structure
        self.head_group_size = int(head_group_size)
        self.config = config if config is not None else HardConcreteConfig()

        if pattern_structure == "head_only":
            if self.num_q_heads % self.head_group_size:
                raise ValueError("head_group_size must divide the number of Q heads")
            parameter_shape = (
                self.num_layers,
                self.num_q_heads // self.head_group_size,
                1,
            )
        elif pattern_structure == "distance_only":
            if self.head_group_size != 1:
                raise ValueError("distance_only requires head_group_size=1")
            parameter_shape = (self.num_layers, 1, self.num_distances)
        else:
            raise ValueError(f"unsupported pattern structure: {pattern_structure}")

        probability = torch.as_tensor(initial_keep_probability, dtype=torch.float32)
        if tuple(probability.shape) != parameter_shape:
            raise ValueError(
                "initial_keep_probability has shape "
                f"{tuple(probability.shape)}, expected {parameter_shape}"
            )
        log_alpha = hard_concrete_log_alpha_from_keep_probability(
            probability,
            beta=self.config.beta,
            gamma=self.config.gamma,
            zeta=self.config.zeta,
        )
        self.log_alpha = nn.Parameter(log_alpha.contiguous())

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.num_layers, self.num_q_heads, self.num_distances

    @property
    def parameter_shape(self) -> tuple[int, int, int]:
        return tuple(self.log_alpha.shape)

    def _checked_log_alpha(self) -> torch.Tensor:
        if self.log_alpha.dtype != torch.float32:
            raise RuntimeError("structured gate logits must remain FP32")
        return self.log_alpha

    def keep_probability(self) -> torch.Tensor:
        offset = self.config.beta * math.log(
            -self.config.gamma / self.config.zeta
        )
        return torch.sigmoid(self._checked_log_alpha() - offset)

    def endpoint_mass(self) -> HardConcreteEndpointMass:
        log_alpha = self._checked_log_alpha()
        nonzero = self.keep_probability()
        one_offset = self.config.beta * math.log(
            (1.0 - self.config.gamma) / (self.config.zeta - 1.0)
        )
        one = torch.sigmoid(log_alpha - one_offset)
        zero = 1.0 - nonzero
        return HardConcreteEndpointMass(
            zero=zero,
            interior=nonzero - one,
            one=one,
        )

    def _independent_uniform(self, uniform: torch.Tensor) -> torch.Tensor:
        if tuple(uniform.shape) != self.shape:
            raise ValueError(
                f"uniform has shape {tuple(uniform.shape)}, expected {self.shape}"
            )
        if self.pattern_structure == "head_only":
            return uniform[:, :: self.head_group_size, :1]
        return uniform[:, :1, :]

    def expand(self, tensor: torch.Tensor) -> torch.Tensor:
        if tuple(tensor.shape) != self.parameter_shape:
            raise ValueError(
                f"tensor has shape {tuple(tensor.shape)}, expected {self.parameter_shape}"
            )
        if self.pattern_structure == "head_only":
            tensor = tensor.repeat_interleave(self.head_group_size, dim=1)
            return tensor.expand(-1, -1, self.num_distances)
        return tensor.expand(-1, self.num_q_heads, -1)

    def sample(self, *, uniform: torch.Tensor) -> HardConcreteSample:
        independent_uniform = self._independent_uniform(uniform).to(
            device=self.log_alpha.device,
            dtype=torch.float32,
        )
        epsilon = self.config.uniform_epsilon
        independent_uniform = independent_uniform.clamp(epsilon, 1.0 - epsilon)
        concrete = torch.sigmoid(
            (torch.logit(independent_uniform) + self._checked_log_alpha())
            / self.config.beta
        )
        stretched = concrete * (self.config.zeta - self.config.gamma) + self.config.gamma
        independent_gate = stretched.clamp(0.0, 1.0)
        return HardConcreteSample(
            gate=self.expand(independent_gate),
            keep_probability=self.keep_probability(),
        )

    def forward(self, uniform: torch.Tensor) -> torch.Tensor:
        return self.sample(uniform=uniform).gate


def initialize_structured_gates_from_retrieval(
    checkpoint: str | Path,
    *,
    pattern_structure: PatternStructure,
    head_group_size: int,
    metric: str,
    expected_shape: tuple[int, int, int],
    keep_floor: float,
    keep_gain: float,
    mapping: Literal["linear", "logistic"],
    target_mean: float,
    score_slope: float,
    probability_min: float,
    probability_max: float,
    config: HardConcreteConfig | None = None,
    device: torch.device | str | None = None,
) -> QHeadGateInitialization:
    """Aggregate retrieval scores over the dimension removed by the ablation."""

    score, coverage = load_retrieval_head_scores(
        Path(checkpoint),
        metric=metric,
        head_granularity="q_head",
        expected_shape=expected_shape,
    )
    if pattern_structure == "head_only":
        layers, q_heads, distances = score.shape
        if q_heads % head_group_size:
            raise ValueError("head_group_size must divide the retrieval-score Q heads")
        reduced_score = score.reshape(
            layers,
            q_heads // head_group_size,
            head_group_size,
            distances,
        ).mean(dim=(2, 3), keepdim=False).unsqueeze(-1)
    elif pattern_structure == "distance_only":
        reduced_score = score.mean(dim=1, keepdim=True)
    else:
        raise ValueError(f"unsupported pattern structure: {pattern_structure}")

    probability = retrieval_scores_to_keep_probability(
        reduced_score,
        keep_floor=keep_floor,
        keep_gain=keep_gain,
        mapping=mapping,
        target_mean=target_mean,
        score_slope=score_slope,
        probability_min=probability_min,
        probability_max=probability_max,
    )
    gates = StructuredQHeadHardConcreteGates(
        expected_shape,
        pattern_structure=pattern_structure,
        head_group_size=head_group_size,
        initial_keep_probability=probability,
        config=config,
    )
    if device is not None:
        gates.to(device=torch.device(device))
    return QHeadGateInitialization(
        gates=gates,
        retrieval_score=score,
        coverage_count=coverage,
        initial_keep_probability=probability,
    )


def structured_exact_topk_mask(
    scores: torch.Tensor,
    keep_ratio: float,
    *,
    gates: StructuredQHeadHardConcreteGates,
) -> torch.Tensor:
    """Select independent entries, then expand them to the runner's full shape."""

    independent_mask = exact_topk_mask(scores, keep_ratio)
    return gates.expand(independent_mask)


def structured_shared_kv_gates(
    relaxed_gate: torch.Tensor,
    binary_gate: torch.Tensor | None,
    *,
    num_kv_heads: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Preserve one shared decision instead of applying an independent soft OR."""

    group_size = relaxed_gate.shape[-2] // num_kv_heads
    effective_relaxed = relaxed_gate.reshape(
        *relaxed_gate.shape[:-2],
        num_kv_heads,
        group_size,
        relaxed_gate.shape[-1],
    )[..., :1, :].expand(
        *relaxed_gate.shape[:-2],
        num_kv_heads,
        group_size,
        relaxed_gate.shape[-1],
    ).reshape_as(relaxed_gate)
    if binary_gate is None:
        return effective_relaxed, None
    effective_binary = binary_gate.reshape(
        *binary_gate.shape[:-2],
        num_kv_heads,
        group_size,
        binary_gate.shape[-1],
    )[..., :1, :].expand(
        *binary_gate.shape[:-2],
        num_kv_heads,
        group_size,
        binary_gate.shape[-1],
    ).reshape_as(binary_gate)
    return effective_relaxed, effective_binary
