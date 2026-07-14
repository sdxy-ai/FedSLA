from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, MutableMapping, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F


NeighborHistory = MutableMapping[Tuple[int, int], Set[int]]


def remove_weighted_consensus(
    delta_responses: torch.Tensor,
    base_weights: Sequence[float],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Remove the common client update direction.

    Args:
        delta_responses: [M, G, I, O].
        base_weights: length-M sample/FedAvg weights.

    Returns:
        residuals: [M, G, I, O].
        consensus: [G, I, O].
    """
    if delta_responses.dim() != 4:
        raise ValueError("delta_responses must have shape [M,G,I,O]")

    num_clients = delta_responses.size(0)
    if len(base_weights) != num_clients:
        raise ValueError("base_weights length must equal num_clients")

    weights = torch.as_tensor(
        list(base_weights),
        device=delta_responses.device,
        dtype=delta_responses.dtype,
    )
    if not torch.isfinite(weights).all() or float(weights.sum().item()) <= 0.0:
        weights = torch.ones_like(weights)
    weights = weights / (weights.sum() + 1e-12)

    consensus = torch.einsum("m,mgio->gio", weights, delta_responses)
    residuals = delta_responses - consensus.unsqueeze(0)
    return residuals, consensus


def update_ema_by_client(
    current_residuals: torch.Tensor,
    client_ids: Sequence[int],
    ema_store: MutableMapping[int, torch.Tensor],
    mu: float,
) -> torch.Tensor:
    """Update client-keyed EMA fingerprints and return aligned tensors."""
    if current_residuals.dim() != 4:
        raise ValueError("current_residuals must have shape [M,G,I,O]")
    if len(client_ids) != current_residuals.size(0):
        raise ValueError("client_ids length must equal current_residuals.size(0)")
    if not 0.0 <= float(mu) < 1.0:
        raise ValueError("ema mu must be in [0,1)")

    updated = []
    for row, client_id in enumerate(client_ids):
        current = current_residuals[row].detach()
        previous = ema_store.get(int(client_id))
        if previous is None or tuple(previous.shape) != tuple(current.shape):
            value = current.clone()
        else:
            previous = previous.to(device=current.device, dtype=current.dtype)
            value = float(mu) * previous + (1.0 - float(mu)) * current
        value = value.detach().clone()
        ema_store[int(client_id)] = value.cpu()
        updated.append(value)

    return torch.stack(updated, dim=0)


def uniformize_peer_routes(routes: torch.Tensor) -> torch.Tensor:
    """Keep each row's diagonal/self weight and make all peers uniform."""
    if routes.dim() != 3:
        raise ValueError("routes must have shape [B,M,M]")
    num_bands, num_clients, width = routes.shape
    if num_clients != width:
        raise ValueError("routes must be square in the last two dimensions")
    if num_clients <= 1:
        return routes.clone()

    diagonal = torch.diagonal(routes, dim1=1, dim2=2)
    output = torch.zeros_like(routes)
    off_value = (1.0 - diagonal) / float(num_clients - 1)
    output += off_value.unsqueeze(-1)
    identity = torch.eye(
        num_clients,
        dtype=torch.bool,
        device=routes.device,
    ).unsqueeze(0)
    output = torch.where(identity, diagonal.unsqueeze(-1), output)
    return output / (output.sum(dim=2, keepdim=True) + 1e-12)


def _peer_standardize(similarity: torch.Tensor) -> torch.Tensor:
    """Row-wise z-score using only j != i entries."""
    num_clients = similarity.size(0)
    if num_clients <= 1:
        return torch.zeros_like(similarity)

    eye = torch.eye(
        num_clients,
        dtype=torch.bool,
        device=similarity.device,
    )
    peer_mask = ~eye
    peer_count = float(num_clients - 1)

    peer_values = similarity.masked_fill(eye, 0.0)
    mean = peer_values.sum(dim=1, keepdim=True) / peer_count
    centered = (similarity - mean).masked_fill(eye, 0.0)
    variance = centered.square().sum(dim=1, keepdim=True) / peer_count
    std = torch.sqrt(variance + 1e-6)
    standardized = (similarity - mean) / std
    return standardized.masked_fill(~peer_mask, -1e9)


def _build_sparse_peer_mask(
    standardized_similarity: torch.Tensor,
    peer_k: int,
    mutual_topk: bool,
) -> torch.Tensor:
    num_clients = standardized_similarity.size(0)
    if num_clients <= 1:
        return torch.zeros_like(standardized_similarity, dtype=torch.bool)

    if peer_k <= 0:
        peer_k = int(math.ceil(math.sqrt(float(num_clients))))
    peer_k = max(1, min(int(peer_k), num_clients - 1))

    topk_index = torch.topk(
        standardized_similarity,
        k=peer_k,
        dim=1,
        largest=True,
        sorted=False,
    ).indices
    directed = torch.zeros_like(standardized_similarity, dtype=torch.bool)
    directed.scatter_(1, topk_index, True)

    eye = torch.eye(
        num_clients,
        dtype=torch.bool,
        device=standardized_similarity.device,
    )
    directed = directed & ~eye
    sparse = directed & directed.transpose(0, 1) if mutual_topk else directed

    # Mutual top-k can isolate a row. Fall back to its best external peer.
    row_has_peer = sparse.any(dim=1)
    if not bool(row_has_peer.all()):
        fallback = torch.argmax(standardized_similarity, dim=1)
        missing_rows = torch.nonzero(~row_has_peer, as_tuple=False).view(-1)
        sparse[missing_rows, fallback[missing_rows]] = True

    return sparse & ~eye


def _neighbor_stability(
    neighbor_mask: torch.Tensor,
    client_ids: Sequence[int],
    band_index: int,
    history: NeighborHistory,
) -> torch.Tensor:
    num_clients = neighbor_mask.size(0)
    stability = torch.ones(
        num_clients,
        dtype=torch.float32,
        device=neighbor_mask.device,
    )

    current_sets: Dict[int, Set[int]] = {}
    for row, client_id in enumerate(client_ids):
        current = {
            int(client_ids[col])
            for col in range(num_clients)
            if bool(neighbor_mask[row, col].item())
        }
        current_sets[int(client_id)] = current
        previous = history.get((int(band_index), int(client_id)))
        if previous is None:
            stability[row] = 1.0
        else:
            union = current | previous
            stability[row] = (
                1.0 if not union else float(len(current & previous)) / float(len(union))
            )

    for client_id, current in current_sets.items():
        history[(int(band_index), int(client_id))] = set(current)

    return stability


def _build_bscr_routing_coupled(
    ema_responses: torch.Tensor,
    band_masks: Sequence[torch.Tensor],
    client_ids: Sequence[int],
    neighbor_history: NeighborHistory,
    *,
    tau: float,
    peer_k: int,
    mutual_topk: bool,
    lambda_max: float,
    lambda_floor: float,
    stability_threshold: float,
    alpha_min: float,
    alpha_max: float,
    agreement_gate: bool,
    warmup_active: bool,
    agreement_mode: str = "legacy",
    agreement_margin: float = 0.0,
    agreement_temperature: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Construct band-wise sparse consensus-residual routes.

    The returned `routes` include a decoupled self-retention weight on the
    diagonal. `band_lambdas` are used by the existing BSR reconstruction as
    the interpolation strength around the global average response.
    """
    if ema_responses.dim() != 4:
        raise ValueError("ema_responses must have shape [M,G,I,O]")
    if tau <= 0.0:
        raise ValueError("bscr peer tau must be positive")
    if not 0.0 <= lambda_floor <= lambda_max <= 1.0:
        raise ValueError("require 0 <= lambda_floor <= lambda_max <= 1")
    if not 0.0 <= alpha_min <= alpha_max <= 1.0:
        raise ValueError("require 0 <= alpha_min <= alpha_max <= 1")
    if not 0.0 <= stability_threshold <= 1.0:
        raise ValueError("stability_threshold must be in [0,1]")

    resolved_agreement_mode = str(
        agreement_mode
    ).strip().lower()
    if resolved_agreement_mode == "legacy":
        resolved_agreement_mode = (
            "hard" if agreement_gate else "off"
        )
    if resolved_agreement_mode not in {
        "hard",
        "soft",
        "off",
    }:
        raise ValueError(
            "agreement_mode must be one of "
            "['legacy', 'hard', 'soft', 'off']"
        )
    if float(agreement_temperature) <= 0.0:
        raise ValueError(
            "agreement_temperature must be positive"
        )

    num_clients = ema_responses.size(0)
    num_bands = len(band_masks)
    if len(client_ids) != num_clients:
        raise ValueError("client_ids length must equal num_clients")

    if num_clients == 1:
        routes = torch.ones(
            num_bands,
            1,
            1,
            dtype=ema_responses.dtype,
            device=ema_responses.device,
        )
        zeros = torch.zeros(
            num_bands,
            1,
            dtype=ema_responses.dtype,
            device=ema_responses.device,
        )
        diagnostics = {
            "peer_routes": zeros.unsqueeze(-1),
            "neighbor_mask": torch.zeros_like(routes, dtype=torch.bool),
            "peer_entropy": zeros,
            "peer_confidence": zeros,
            "stability": torch.ones_like(zeros),
            "agreement": zeros,
            "raw_agreement": zeros,
            "agreement_gate": zeros,
            "self_retention": torch.ones_like(zeros),
            "effective_neighbors": torch.zeros_like(zeros),
            "peer_top1": zeros,
            "peer_top2": zeros,
            "peer_gap": zeros,
            "normalized_energy": torch.ones(1, num_bands, device=ema_responses.device),
            "direction_similarity": routes.clone(),
        }
        return routes, zeros, diagnostics

    band_vectors = [
        ema_responses[:, mask, :, :].reshape(num_clients, -1)
        for mask in band_masks
    ]
    raw_energy = torch.stack(
        [torch.norm(values, p=2, dim=1) for values in band_vectors],
        dim=1,
    )
    normalized_energy = raw_energy / (raw_energy.sum(dim=1, keepdim=True) + 1e-12)

    identity = torch.eye(
        num_clients,
        dtype=ema_responses.dtype,
        device=ema_responses.device,
    )

    full_routes = []
    band_lambdas = []
    peer_routes_all = []
    neighbor_masks_all = []
    peer_entropies = []
    peer_confidences = []
    stabilities = []
    agreements = []
    raw_agreements = []
    agreement_gates = []
    self_retentions = []
    effective_neighbors_all = []
    peer_top1_all = []
    peer_top2_all = []
    peer_gap_all = []
    direction_all = []

    for band_index, vectors in enumerate(band_vectors):
        normalized = F.normalize(vectors, p=2, dim=1, eps=1e-12)
        similarity = normalized @ normalized.transpose(0, 1)
        standardized = _peer_standardize(similarity)
        neighbor_mask = _build_sparse_peer_mask(
            standardized,
            peer_k=peer_k,
            mutual_topk=mutual_topk,
        )

        logits = standardized / float(tau)
        logits = logits.masked_fill(~neighbor_mask, -1e9)
        peer_routes = torch.softmax(logits, dim=1)
        peer_routes = peer_routes * neighbor_mask.to(peer_routes.dtype)
        peer_routes = peer_routes / (peer_routes.sum(dim=1, keepdim=True) + 1e-12)

        neighbor_count = neighbor_mask.sum(dim=1).to(peer_routes.dtype)
        peer_entropy = -(
            peer_routes * torch.log(peer_routes + 1e-12)
        ).sum(dim=1)
        max_entropy = torch.log(torch.clamp(neighbor_count, min=1.0))
        normalized_entropy = torch.where(
            neighbor_count > 1.0,
            peer_entropy / (max_entropy + 1e-12),
            torch.zeros_like(peer_entropy),
        )
        confidence = torch.clamp(1.0 - normalized_entropy, min=0.0, max=1.0)
        stability = _neighbor_stability(
            neighbor_mask,
            client_ids,
            band_index,
            neighbor_history,
        ).to(dtype=peer_routes.dtype)

        peer_mix = peer_routes @ vectors
        raw_agreement = F.cosine_similarity(
            vectors,
            peer_mix,
            dim=1,
            eps=1e-12,
        )

        # Keep the original non-negative agreement for self-retention.
        # Soft Agreement changes only lambda gating, preserving a
        # clean one-factor comparison with the hard and off variants.
        agreement = torch.clamp(
            raw_agreement,
            min=0.0,
            max=1.0,
        )

        if resolved_agreement_mode == "hard":
            agreement_gate_value = agreement
        elif resolved_agreement_mode == "soft":
            agreement_gate_value = torch.sigmoid(
                (
                    raw_agreement
                    - float(agreement_margin)
                )
                / float(agreement_temperature)
            )
        else:
            agreement_gate_value = torch.ones_like(
                agreement
            )

        self_retention = (
            float(alpha_min)
            + (float(alpha_max) - float(alpha_min))
            * (1.0 - agreement)
        )
        self_retention = torch.clamp(
            self_retention,
            min=float(alpha_min),
            max=float(alpha_max),
        )

        route = (
            self_retention.unsqueeze(1) * identity
            + (1.0 - self_retention).unsqueeze(1)
            * peer_routes
        )
        route = route / (
            route.sum(dim=1, keepdim=True) + 1e-12
        )

        route_lambda = (
            float(lambda_max)
            * confidence
            * stability
            * agreement_gate_value
        )

        if resolved_agreement_mode == "soft":
            eligible_agreement = (
                raw_agreement
                > float(agreement_margin)
            )
        else:
            # Preserve the old hard/off floor eligibility exactly.
            eligible_agreement = agreement > 0.0

        eligible = (
            (stability >= float(stability_threshold))
            & eligible_agreement
            & (confidence > 0.0)
        )
        route_lambda = torch.where(
            eligible,
            torch.maximum(
                route_lambda,
                torch.full_like(route_lambda, float(lambda_floor)),
            ),
            route_lambda,
        )
        route_lambda = torch.clamp(route_lambda, min=0.0, max=float(lambda_max))
        if warmup_active:
            route_lambda = torch.zeros_like(route_lambda)

        sorted_peer = torch.sort(peer_routes, dim=1, descending=True).values
        peer_top1 = sorted_peer[:, 0]
        peer_top2 = (
            sorted_peer[:, 1]
            if num_clients > 2
            else torch.zeros_like(peer_top1)
        )

        full_routes.append(route)
        band_lambdas.append(route_lambda)
        peer_routes_all.append(peer_routes)
        neighbor_masks_all.append(neighbor_mask)
        peer_entropies.append(peer_entropy)
        peer_confidences.append(confidence)
        stabilities.append(stability)
        agreements.append(agreement)
        raw_agreements.append(raw_agreement)
        agreement_gates.append(
            agreement_gate_value
        )
        self_retentions.append(self_retention)
        effective_neighbors_all.append(torch.exp(peer_entropy))
        peer_top1_all.append(peer_top1)
        peer_top2_all.append(peer_top2)
        peer_gap_all.append(peer_top1 - peer_top2)
        direction_all.append(similarity)

    diagnostics = {
        "peer_routes": torch.stack(peer_routes_all, dim=0),
        "neighbor_mask": torch.stack(neighbor_masks_all, dim=0),
        "peer_entropy": torch.stack(peer_entropies, dim=0),
        "peer_confidence": torch.stack(peer_confidences, dim=0),
        "stability": torch.stack(stabilities, dim=0),
        "agreement": torch.stack(agreements, dim=0),
        "raw_agreement": torch.stack(
            raw_agreements,
            dim=0,
        ),
        "agreement_gate": torch.stack(
            agreement_gates,
            dim=0,
        ),
        "self_retention": torch.stack(self_retentions, dim=0),
        "effective_neighbors": torch.stack(effective_neighbors_all, dim=0),
        "peer_top1": torch.stack(peer_top1_all, dim=0),
        "peer_top2": torch.stack(peer_top2_all, dim=0),
        "peer_gap": torch.stack(peer_gap_all, dim=0),
        "normalized_energy": normalized_energy,
        "direction_similarity": torch.stack(direction_all, dim=0),
    }
    return (
        torch.stack(full_routes, dim=0),
        torch.stack(band_lambdas, dim=0),
        diagnostics,
    )


def save_bscr_diagnostics(
    *,
    result_root: str,
    exp_name: str,
    round_id: int,
    client_ids: Sequence[int],
    diagnostics: Dict[str, torch.Tensor],
) -> None:
    """Save per-round BSCR diagnostics under the same env switch as BSR."""
    enabled = os.environ.get("BSR_SAVE_ROUTES", "0").strip().lower()
    if enabled not in {"1", "true", "yes", "on"}:
        return

    try:
        every = max(1, int(os.environ.get("BSR_SAVE_ROUTE_EVERY", "1")))
    except ValueError:
        every = 1

    selected_text = os.environ.get("BSR_SAVE_ROUTE_ROUNDS", "").strip()
    if selected_text:
        selected = {
            int(item)
            for item in selected_text.replace(",", " ").split()
            if item
        }
        if int(round_id) not in selected:
            return
    elif int(round_id) % every != 0:
        return

    destination_dir = Path(result_root) / str(exp_name) / "bscr_routes"
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / f"round_{int(round_id):04d}.npz"
    temporary = destination.with_suffix(".npz.tmp")

    payload = {
        "round": np.asarray(int(round_id), dtype=np.int64),
        "client_ids": np.asarray(list(client_ids), dtype=np.int64),
    }
    for name, value in diagnostics.items():
        if torch.is_tensor(value):
            payload[name] = value.detach().float().cpu().numpy()

    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    os.replace(temporary, destination)

def build_bscr_routing(
    *args,
    strength_mode: str = "coupled",
    peer_lambda_max: float = 0.25,
    peer_conf_threshold: float = 0.0,
    **kwargs,
):
    # Backward-compatible wrapper with optional self/peer decoupling.
    resolved_strength_mode = str(
        strength_mode
    ).strip().lower()
    if resolved_strength_mode not in {
        "coupled",
        "decoupled_peer",
    }:
        raise ValueError(
            "strength_mode must be one of "
            "['coupled', 'decoupled_peer']"
        )
    if float(peer_lambda_max) < 0.0:
        raise ValueError(
            "peer_lambda_max must be non-negative"
        )
    if not 0.0 <= float(peer_conf_threshold) <= 1.0:
        raise ValueError(
            "peer_conf_threshold must be in [0,1]"
        )

    routes, band_lambdas, diagnostics = (
        _build_bscr_routing_coupled(
            *args,
            **kwargs,
        )
    )
    diagnostics = dict(diagnostics)

    if "self_retention" not in diagnostics:
        raise KeyError(
            "BSCR diagnostics do not contain self_retention"
        )

    self_retention = diagnostics[
        "self_retention"
    ]
    lambda_self = (
        band_lambdas * self_retention
    )
    coupled_peer = (
        band_lambdas
        * (1.0 - self_retention)
    )

    diagnostics["lambda_self"] = lambda_self
    diagnostics["lambda_peer"] = coupled_peer
    diagnostics["band_lambdas"] = band_lambdas

    if resolved_strength_mode == "coupled":
        return routes, band_lambdas, diagnostics

    required = [
        "agreement",
        "peer_confidence",
        "stability",
    ]
    missing = [
        key
        for key in required
        if key not in diagnostics
    ]
    if missing:
        raise KeyError(
            "Missing BSCR diagnostics required for "
            f"decoupled_peer: {missing}"
        )

    agreement = diagnostics["agreement"]
    confidence = diagnostics["peer_confidence"]
    stability = diagnostics["stability"]

    # Reuse the original Hard-BSCR nonzero mask so the new peer
    # term cannot bypass stability, confidence, or agreement checks.
    eligible = band_lambdas > 0.0
    confidence_gate = (
        confidence >= float(peer_conf_threshold)
    )
    eligible = eligible & confidence_gate
    if bool(kwargs.get("warmup_active", False)):
        eligible = torch.zeros_like(
            eligible,
            dtype=torch.bool,
        )

    diagnostics["peer_conf_gate"] = (
        confidence_gate.to(
            dtype=confidence.dtype,
        )
    )

    lambda_peer = (
        float(peer_lambda_max)
        * confidence
        * stability
        * agreement
    )
    lambda_peer = torch.where(
        eligible,
        lambda_peer,
        torch.zeros_like(lambda_peer),
    )

    total_lambda = lambda_self + lambda_peer
    decoupled_retention = torch.where(
        total_lambda > 1e-12,
        lambda_self / (total_lambda + 1e-12),
        torch.ones_like(total_lambda),
    )
    decoupled_retention = torch.clamp(
        decoupled_retention,
        min=0.0,
        max=1.0,
    )

    peer_routes = diagnostics.get("peer_routes")
    if peer_routes is None:
        num_clients = routes.size(-1)
        identity = torch.eye(
            num_clients,
            device=routes.device,
            dtype=routes.dtype,
        ).unsqueeze(0).expand_as(routes)

        denominator = (
            1.0 - self_retention
        ).unsqueeze(-1)
        safe_denominator = torch.clamp(
            denominator,
            min=1e-12,
        )
        peer_routes = (
            routes
            - self_retention.unsqueeze(-1)
            * identity
        ) / safe_denominator
        peer_routes = torch.where(
            denominator > 1e-12,
            peer_routes,
            identity,
        )
        peer_routes = torch.clamp(
            peer_routes,
            min=0.0,
        )
        peer_routes = peer_routes / (
            peer_routes.sum(
                dim=-1,
                keepdim=True,
            )
            + 1e-12
        )
    else:
        num_clients = peer_routes.size(-1)
        identity = torch.eye(
            num_clients,
            device=peer_routes.device,
            dtype=peer_routes.dtype,
        ).unsqueeze(0).expand_as(peer_routes)

    decoupled_routes = (
        decoupled_retention.unsqueeze(-1)
        * identity
        + (
            1.0 - decoupled_retention
        ).unsqueeze(-1)
        * peer_routes
    )
    decoupled_routes = decoupled_routes / (
        decoupled_routes.sum(
            dim=-1,
            keepdim=True,
        )
        + 1e-12
    )

    diagnostics["lambda_self"] = lambda_self
    diagnostics["lambda_peer"] = lambda_peer
    diagnostics["band_lambdas"] = total_lambda
    diagnostics[
        "self_retention"
    ] = decoupled_retention

    return (
        decoupled_routes,
        total_lambda,
        diagnostics,
    )

