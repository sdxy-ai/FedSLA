from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import torch


@dataclass(frozen=True)
class GainStatistics:
    n: int
    mean: float
    std: float
    se: float
    z_value: float
    lcb: float
    positive_rate: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "n": float(self.n),
            "mean_gain": float(self.mean),
            "std_gain": float(self.std),
            "se_gain": float(self.se),
            "z_value": float(self.z_value),
            "lcb_gain": float(self.lcb),
            "positive_rate": float(self.positive_rate),
        }


@dataclass(frozen=True)
class TemporalEstimate:
    posterior_mean: float
    posterior_variance: float
    current_weight: float
    prior_mean: float
    prior_variance: float
    observation_variance: float
    count: int

    def as_dict(self) -> Dict[str, float]:
        return {
            "posterior_mean_gain": float(self.posterior_mean),
            "posterior_variance": float(self.posterior_variance),
            "temporal_current_weight": float(self.current_weight),
            "temporal_prior_mean": float(self.prior_mean),
            "temporal_prior_variance": float(self.prior_variance),
            "temporal_observation_variance": float(
                self.observation_variance
            ),
            "temporal_count": float(self.count),
        }


def parse_float_candidates(raw: str) -> List[float]:
    values: List[float] = []
    seen = set()
    for token in str(raw).replace(";", ",").split(","):
        token = token.strip()
        if not token:
            continue
        value = float(token)
        if not math.isfinite(value):
            raise ValueError("candidate values must be finite")
        key = round(value, 15)
        if key not in seen:
            values.append(value)
            seen.add(key)
    if not values:
        raise ValueError("at least one candidate is required")
    return sorted(values)


def bonferroni_one_sided_z(
    alpha: float,
    candidate_count: int,
) -> float:
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0,1)")
    if candidate_count < 1:
        raise ValueError("candidate_count must be positive")
    adjusted_alpha = alpha / float(candidate_count)
    probability = min(
        1.0 - 1e-12,
        max(0.5 + 1e-12, 1.0 - adjusted_alpha),
    )
    return float(NormalDist().inv_cdf(probability))


def paired_gain_statistics(
    base_losses: torch.Tensor,
    candidate_losses: torch.Tensor,
    *,
    z_value: float,
) -> GainStatistics:
    base = torch.as_tensor(base_losses, dtype=torch.float64).reshape(-1)
    candidate = torch.as_tensor(
        candidate_losses,
        dtype=torch.float64,
    ).reshape(-1)
    if base.numel() != candidate.numel():
        raise ValueError("paired losses must have equal length")
    if z_value < 0.0 or not math.isfinite(z_value):
        raise ValueError("z_value must be finite and non-negative")
    if base.numel() == 0:
        return GainStatistics(
            n=0,
            mean=0.0,
            std=0.0,
            se=math.inf,
            z_value=float(z_value),
            lcb=-math.inf,
            positive_rate=0.0,
        )
    if not torch.isfinite(base).all() or not torch.isfinite(candidate).all():
        raise ValueError("paired losses contain non-finite values")
    gains = base - candidate
    n = int(gains.numel())
    mean = float(gains.mean().item())
    if n > 1:
        std = float(gains.std(unbiased=True).item())
        se = std / math.sqrt(float(n))
    else:
        std = 0.0
        se = math.inf
    lcb = (
        mean - float(z_value) * se
        if math.isfinite(se)
        else -math.inf
    )
    positive_rate = float((gains > 0.0).double().mean().item())
    return GainStatistics(
        n=n,
        mean=mean,
        std=std,
        se=se,
        z_value=float(z_value),
        lcb=float(lcb),
        positive_rate=positive_rate,
    )


def variance_adaptive_update(
    observation_mean: float,
    observation_se: float,
    previous: Optional[Mapping[str, float]],
    *,
    variance_floor: float,
    process_noise: float,
    enabled: bool,
) -> TemporalEstimate:
    if variance_floor <= 0.0:
        raise ValueError("variance_floor must be positive")
    if process_noise < 0.0:
        raise ValueError("process_noise must be non-negative")
    if not math.isfinite(observation_mean):
        raise ValueError("observation_mean must be finite")
    obs_var = (
        max(float(observation_se) ** 2, variance_floor)
        if math.isfinite(observation_se)
        else max(1.0, variance_floor)
    )
    if not enabled or not previous:
        return TemporalEstimate(
            posterior_mean=float(observation_mean),
            posterior_variance=float(obs_var),
            current_weight=1.0,
            prior_mean=float(observation_mean),
            prior_variance=float(obs_var),
            observation_variance=float(obs_var),
            count=1,
        )

    prior_mean = float(previous.get("mean", observation_mean))
    prior_variance = max(
        float(previous.get("variance", obs_var)) + process_noise,
        variance_floor,
    )
    prior_count = int(previous.get("count", 0))
    denominator = prior_variance + obs_var
    current_weight = (
        prior_variance / denominator
        if denominator > 0.0
        else 1.0
    )
    current_weight = min(1.0, max(0.0, current_weight))
    posterior_mean = (
        (1.0 - current_weight) * prior_mean
        + current_weight * observation_mean
    )
    posterior_variance = max(
        (1.0 - current_weight) * prior_variance,
        variance_floor,
    )
    return TemporalEstimate(
        posterior_mean=float(posterior_mean),
        posterior_variance=float(posterior_variance),
        current_weight=float(current_weight),
        prior_mean=float(prior_mean),
        prior_variance=float(prior_variance),
        observation_variance=float(obs_var),
        count=prior_count + 1,
    )


def choose_candidate(
    records: Sequence[Mapping[str, float]],
    *,
    rule: str,
    gain_margin: float,
    f1_tolerance: float,
    min_graphs: int,
) -> Optional[Mapping[str, float]]:
    if rule not in {"naive", "lcb"}:
        raise ValueError("rule must be naive or lcb")
    eligible = []
    for record in records:
        gamma = float(record.get("gamma", 0.0))
        n = int(record.get("n", 0))
        mean = float(record.get("mean_gain", -math.inf))
        lcb = float(record.get("lcb_gain", -math.inf))
        base_f1 = float(record.get("base_macro_f1", 0.0))
        candidate_f1 = float(record.get("candidate_macro_f1", 0.0))
        evidence = mean if rule == "naive" else lcb
        if (
            gamma > 0.0
            and n >= min_graphs
            and evidence > gain_margin
            and candidate_f1 + f1_tolerance >= base_f1
        ):
            eligible.append(record)
    if not eligible:
        return None

    if rule == "naive":
        return max(
            eligible,
            key=lambda row: (
                float(row.get("mean_gain", -math.inf)),
                float(row.get("candidate_macro_f1", 0.0)),
                -float(row.get("gamma", 0.0)),
            ),
        )
    return max(
        eligible,
        key=lambda row: (
            float(
                row.get(
                    "posterior_mean_gain",
                    row.get("lcb_gain", -math.inf),
                )
            ),
            float(row.get("lcb_gain", -math.inf)),
            float(row.get("candidate_macro_f1", 0.0)),
            -float(row.get("gamma", 0.0)),
        ),
    )


def safe_float(value, default: float = 0.0) -> float:
    try:
        resolved = float(value)
    except (TypeError, ValueError):
        return float(default)
    return resolved if math.isfinite(resolved) else float(default)


__all__ = [
    "GainStatistics",
    "TemporalEstimate",
    "bonferroni_one_sided_z",
    "choose_candidate",
    "paired_gain_statistics",
    "parse_float_candidates",
    "safe_float",
    "variance_adaptive_update",
]
