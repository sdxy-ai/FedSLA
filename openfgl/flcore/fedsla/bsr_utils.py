from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F


def parse_band_edges(text: str) -> List[float]:
    edges = [
        float(item.strip())
        for item in str(text).split(",")
        if item.strip()
    ]

    if len(edges) < 3:
        raise ValueError(
            "bsr_band_edges must contain at least "
            "three comma-separated boundaries"
        )

    if abs(edges[0] - 0.0) > 1e-6:
        raise ValueError(
            "bsr_band_edges must start at 0"
        )

    if abs(edges[-1] - 2.0) > 1e-6:
        raise ValueError(
            "bsr_band_edges must end at 2"
        )

    if any(
        right <= left
        for left, right in zip(
            edges[:-1],
            edges[1:],
        )
    ):
        raise ValueError(
            "bsr_band_edges must be strictly increasing"
        )

    return edges


def build_chebyshev_response_matrix(
    grid_size: int,
    order: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if grid_size < order:
        raise ValueError(
            "bsr_grid_size must be >= Chebyshev order"
        )

    if order < 1:
        raise ValueError(
            "Chebyshev order must be positive"
        )

    lambdas = torch.linspace(
        0.0,
        2.0,
        grid_size,
        device=device,
        dtype=dtype,
    )
    x = lambdas - 1.0

    matrix = torch.zeros(
        grid_size,
        order,
        device=device,
        dtype=dtype,
    )
    matrix[:, 0] = 1.0

    if order > 1:
        matrix[:, 1] = x

    for index in range(2, order):
        matrix[:, index] = (
            2.0 * x * matrix[:, index - 1]
            - matrix[:, index - 2]
        )

    return lambdas, matrix


def build_band_masks(
    lambdas: torch.Tensor,
    edges: Sequence[float],
) -> List[torch.Tensor]:
    masks: List[torch.Tensor] = []

    for band_index in range(len(edges) - 1):
        left = float(edges[band_index])
        right = float(edges[band_index + 1])

        if band_index == len(edges) - 2:
            mask = (
                (lambdas >= left)
                & (lambdas <= right)
            )
        else:
            mask = (
                (lambdas >= left)
                & (lambdas < right)
            )

        if int(mask.sum().item()) == 0:
            raise ValueError(
                f"Empty BSR band [{left}, {right}]"
            )

        masks.append(mask)

    coverage = torch.stack(
        [mask.to(torch.int64) for mask in masks],
        dim=0,
    ).sum(dim=0)

    if not torch.all(coverage == 1):
        raise ValueError(
            "BSR bands must cover every spectral "
            "grid point exactly once"
        )

    return masks


def project_chebyshev_response(
    theta: torch.Tensor,
    matrix: torch.Tensor,
) -> torch.Tensor:
    if theta.dim() == 3:
        return torch.einsum(
            "gk,kio->gio",
            matrix,
            theta,
        )

    if theta.dim() == 4:
        return torch.einsum(
            "gk,mkio->mgio",
            matrix,
            theta,
        )

    raise ValueError(
        "theta must have shape [K,I,O] "
        "or [M,K,I,O]"
    )


def reconstruct_chebyshev_coefficients(
    matrix: torch.Tensor,
    target_response: torch.Tensor,
    average_theta: torch.Tensor,
    ridge: float,
) -> Tuple[torch.Tensor, float]:
    if ridge < 0.0:
        raise ValueError(
            "bsr_recon_ridge must be nonnegative"
        )

    order = matrix.size(1)
    eye = torch.eye(
        order,
        device=matrix.device,
        dtype=matrix.dtype,
    )

    target_flat = target_response.reshape(
        target_response.size(0),
        -1,
    )
    average_flat = average_theta.reshape(
        order,
        -1,
    )

    lhs = (
        matrix.transpose(0, 1) @ matrix
        + float(ridge) * eye
    )
    rhs = (
        matrix.transpose(0, 1)
        @ target_flat
        + float(ridge) * average_flat
    )

    theta_flat = torch.linalg.solve(
        lhs,
        rhs,
    )
    theta = theta_flat.reshape_as(
        average_theta
    )

    reconstructed = (
        matrix @ theta_flat
    ).reshape_as(target_response)

    relative_error = (
        torch.norm(
            reconstructed - target_response,
            p=2,
        )
        / (
            torch.norm(
                target_response,
                p=2,
            )
            + 1e-12
        )
    )

    return theta, float(
        relative_error.item()
    )


def compute_band_routes(
    delta_responses: torch.Tensor,
    band_masks: Sequence[torch.Tensor],
    base_weights: Sequence[float],
    *,
    tau: float,
    similarity_mode: str,
    direction_weight: float,
    energy_tau: float,
    include_sample_weight: bool,
    mask_self: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if delta_responses.dim() != 4:
        raise ValueError(
            "delta_responses must be [M,G,I,O]"
        )

    if tau <= 0.0:
        raise ValueError(
            "supa_tau must be positive"
        )

    if energy_tau <= 0.0:
        raise ValueError(
            "bsr_energy_tau must be positive"
        )

    if not 0.0 <= direction_weight <= 1.0:
        raise ValueError(
            "bsr_direction_weight must be in [0,1]"
        )

    similarity_mode = str(
        similarity_mode
    ).lower()

    if similarity_mode not in {
        "energy",
        "direction",
        "hybrid",
    }:
        raise ValueError(
            f"Unsupported BSR similarity: "
            f"{similarity_mode}"
        )

    num_clients = delta_responses.size(0)
    num_bands = len(band_masks)

    flattened = []
    raw_energy = []

    for mask in band_masks:
        values = delta_responses[
            :,
            mask,
            :,
            :,
        ].reshape(
            num_clients,
            -1,
        )
        flattened.append(values)
        raw_energy.append(
            torch.norm(
                values,
                p=2,
                dim=1,
            )
        )

    raw_energy_tensor = torch.stack(
        raw_energy,
        dim=1,
    )
    normalized_energy = (
        raw_energy_tensor
        / (
            raw_energy_tensor.sum(
                dim=1,
                keepdim=True,
            )
            + 1e-12
        )
    )

    routes = []
    direction_matrices = []

    base = torch.tensor(
        list(base_weights),
        dtype=delta_responses.dtype,
        device=delta_responses.device,
    )

    for band_index in range(num_bands):
        vectors = flattened[band_index]
        normalized_vectors = F.normalize(
            vectors,
            p=2,
            dim=1,
            eps=1e-12,
        )
        direction = (
            normalized_vectors
            @ normalized_vectors.transpose(0, 1)
        )
        direction_matrices.append(direction)

        energy = normalized_energy[
            :,
            band_index,
        ]
        energy_distance = torch.abs(
            energy.view(-1, 1)
            - energy.view(1, -1)
        )
        energy_similarity = torch.exp(
            -energy_distance
            / float(energy_tau)
        )

        if similarity_mode == "energy":
            similarity = energy_similarity
        elif similarity_mode == "direction":
            similarity = direction
        else:
            similarity = (
                float(direction_weight) * direction
                + (
                    1.0
                    - float(direction_weight)
                )
                * energy_similarity
            )

        logits = similarity / float(tau)

        if mask_self and num_clients > 1:
            identity = torch.eye(
                num_clients,
                dtype=torch.bool,
                device=logits.device,
            )
            logits = logits.masked_fill(
                identity,
                -1e9,
            )

        if include_sample_weight:
            if mask_self and num_clients > 1:
                base_matrix = (
                    base.view(1, -1)
                    .repeat(num_clients, 1)
                )
                identity = torch.eye(
                    num_clients,
                    dtype=torch.bool,
                    device=logits.device,
                )
                base_matrix = base_matrix.masked_fill(
                    identity,
                    0.0,
                )
                base_matrix = (
                    base_matrix
                    / (
                        base_matrix.sum(
                            dim=1,
                            keepdim=True,
                        )
                        + 1e-12
                    )
                )
                logits = (
                    logits
                    + torch.log(
                        base_matrix + 1e-12
                    )
                )
            else:
                logits = (
                    logits
                    + torch.log(
                        base.view(1, -1)
                        + 1e-12
                    )
                )

        routes.append(
            torch.softmax(
                logits,
                dim=1,
            )
        )

    return (
        torch.stack(routes, dim=0),
        normalized_energy,
        torch.stack(
            direction_matrices,
            dim=0,
        ),
    )


def compute_band_betas(
    routes: torch.Tensor,
    *,
    beta_max: float,
    beta_min: float,
    band_gate: bool,
    conf_threshold: float,
    fallback_client_beta: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    num_bands = routes.size(0)
    num_clients = routes.size(1)

    entropy = -(
        routes
        * torch.log(
            routes + 1e-12
        )
    ).sum(dim=2)

    if not band_gate:
        beta = (
            fallback_client_beta
            .view(1, -1)
            .repeat(num_bands, 1)
        )
        return beta, entropy

    if num_clients <= 1:
        beta = torch.full(
            (num_bands, num_clients),
            fill_value=float(beta_max),
            dtype=routes.dtype,
            device=routes.device,
        )
        return beta, entropy

    max_entropy = math.log(
        float(num_clients)
    )
    confidence = (
        1.0
        - entropy
        / (
            max_entropy
            + 1e-12
        )
    )
    confidence = torch.clamp(
        confidence,
        min=0.0,
        max=1.0,
    )

    beta = (
        float(beta_min)
        + (
            float(beta_max)
            - float(beta_min)
        )
        * confidence
    )
    beta = torch.clamp(
        beta,
        min=float(beta_min),
        max=float(beta_max),
    )

    if conf_threshold > 0.0:
        beta = torch.where(
            confidence
            >= float(conf_threshold),
            beta,
            torch.zeros_like(beta),
        )

    return beta, entropy


def combine_classifier_routes(
    routes: torch.Tensor,
    band_betas: torch.Tensor,
    normalized_energy: torch.Tensor,
    mode: str,
):
    mode = str(mode).lower()

    if mode == "global":
        return None, None

    if mode == "mean":
        route = routes.mean(dim=0)
        beta = band_betas.mean(dim=0)
    elif mode == "energy_weighted":
        route_by_client = routes.permute(
            1,
            0,
            2,
        )
        route = (
            normalized_energy.unsqueeze(-1)
            * route_by_client
        ).sum(dim=1)

        beta_by_client = band_betas.transpose(
            0,
            1,
        )
        beta = (
            normalized_energy
            * beta_by_client
        ).sum(dim=1)
    else:
        raise ValueError(
            f"Unsupported classifier route: {mode}"
        )

    route = (
        route
        / (
            route.sum(
                dim=1,
                keepdim=True,
            )
            + 1e-12
        )
    )

    return route, beta


def route_diversity_l1(
    routes: torch.Tensor,
) -> float:
    num_bands = routes.size(0)

    if num_bands <= 1:
        return 0.0

    values = []

    for left in range(num_bands):
        for right in range(
            left + 1,
            num_bands,
        ):
            values.append(
                torch.mean(
                    torch.abs(
                        routes[left]
                        - routes[right]
                    )
                )
            )

    return float(
        torch.stack(values).mean().item()
    )