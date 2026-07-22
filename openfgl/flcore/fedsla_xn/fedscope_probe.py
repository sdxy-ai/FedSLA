from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from openfgl.flcore.fedsla_xn.model import (
    ChebyshevNodeBasis,
    CrossNetworkSpectralGNN,
)


def _normalize(values: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    values = values.clamp_min(0.0)
    total = values.sum()
    if float(total.detach().cpu()) <= eps:
        return torch.full_like(values, 1.0 / max(1, int(values.numel())))
    return values / total.clamp_min(eps)


def chebyshev_filter_coefficients(
    band_count: int,
    degree: int,
    quadrature_points: int = 2048,
) -> Tuple[np.ndarray, np.ndarray]:
    """Approximate a smooth partition of unity on lambda in [0, 2]."""
    if band_count < 3 or degree < 2:
        raise ValueError("band_count >= 3 and degree >= 2 are required")

    indices = np.arange(quadrature_points, dtype=np.float64) + 0.5
    angles = np.pi * indices / float(quadrature_points)
    x = np.cos(angles)
    eigenvalues = x + 1.0
    centers = np.linspace(0.0, 2.0, band_count, dtype=np.float64)
    sigma = max(float(centers[1] - centers[0]) * 0.70, 1e-3)

    windows = np.exp(
        -0.5 * ((eigenvalues[None, :] - centers[:, None]) / sigma) ** 2
    )
    windows /= np.maximum(windows.sum(axis=0, keepdims=True), 1e-12)

    coefficients = np.zeros((band_count, degree + 1), dtype=np.float64)
    for order in range(degree + 1):
        coefficients[:, order] = (
            2.0
            / float(quadrature_points)
            * (windows * np.cos(order * angles)[None, :]).sum(axis=1)
        )
    coefficients[:, 0] *= 0.5
    return coefficients, centers


def _chebyshev_basis(
    signal: torch.Tensor,
    edge_index: torch.Tensor,
    degree: int,
) -> List[torch.Tensor]:
    basis: List[torch.Tensor] = [signal]
    if degree == 0:
        return basis

    basis.append(ChebyshevNodeBasis.multiply(signal, edge_index))
    for _ in range(2, degree + 1):
        basis.append(
            2.0 * ChebyshevNodeBasis.multiply(basis[-1], edge_index)
            - basis[-2]
        )
    return basis


def filter_bank_energies(
    signal: torch.Tensor,
    edge_index: torch.Tensor,
    band_count: int,
    degree: int,
) -> torch.Tensor:
    coefficients, _ = chebyshev_filter_coefficients(band_count, degree)
    coefficients_t = torch.tensor(
        coefficients,
        device=signal.device,
        dtype=signal.dtype,
    )
    basis = _chebyshev_basis(signal, edge_index, degree)

    energies = []
    for band in range(band_count):
        filtered = torch.zeros_like(signal)
        for order, value in enumerate(basis):
            filtered = filtered + coefficients_t[band, order] * value
        energies.append(filtered.square().sum())
    return _normalize(torch.stack(energies))


def task_residual_spectrum(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    edge_index: torch.Tensor,
    band_count: int,
    degree: int,
) -> torch.Tensor:
    """Label-permutation invariant residual energy over spectral bands."""
    class_count = int(logits.size(1))
    resolved_mask = mask.to(device=logits.device, dtype=torch.bool)
    one_hot = F.one_hot(labels, num_classes=class_count).to(logits.dtype)
    residual = one_hot - torch.softmax(logits, dim=-1)
    residual = residual * resolved_mask.to(logits.dtype).unsqueeze(-1)

    # Avoid large classes dominating the Frobenius energy.
    counts = torch.bincount(
        labels[resolved_mask],
        minlength=class_count,
    ).to(device=logits.device, dtype=logits.dtype)
    residual = residual / counts.clamp_min(1.0).sqrt().unsqueeze(0)

    return filter_bank_energies(
        residual,
        edge_index,
        band_count,
        degree,
    )


def structural_spectrum(
    num_nodes: int,
    edge_index: torch.Tensor,
    band_count: int,
    degree: int,
    probe_count: int,
    seed: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    probes = torch.randint(
        0,
        2,
        (num_nodes, probe_count),
        generator=generator,
        device=device,
    ).to(dtype)
    probes = (2.0 * probes - 1.0) / math.sqrt(float(probe_count))
    return filter_bank_energies(
        probes,
        edge_index,
        band_count,
        degree,
    )


def response_evaluation_matrix(
    band_count: int,
    order_count: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    centers = torch.linspace(0.0, 2.0, band_count, device=device, dtype=dtype)
    scaled = centers - 1.0
    values = [torch.ones_like(scaled)]
    if order_count > 1:
        values.append(scaled)
    for _ in range(2, order_count):
        values.append(2.0 * scaled * values[-1] - values[-2])
    return torch.stack(values, dim=1), centers


def adapter_response_gradient(
    model: CrossNetworkSpectralGNN,
    data,
    calibration_mask: torch.Tensor,
    band_count: int,
) -> Tuple[torch.Tensor, float]:
    """Gradient of the zero-adapter response, projected to frequency bins."""
    previous_training = bool(model.training)
    adapter_snapshot = model.adapter_state()
    adapters = []
    for layer in model.shared_layers:
        adapter = layer.private_adapter
        if adapter is None or not hasattr(adapter, "matrix"):
            raise RuntimeError(
                "FedSCOPE qualification requires method=oracle with "
                "FullSignedSpectralAdapter"
            )
        adapters.append(adapter)

    try:
        with torch.no_grad():
            for adapter in adapters:
                adapter.matrix.zero_()

        model.set_train_scope("adapter")
        model.eval()
        model.zero_grad(set_to_none=True)
        _, logits = model(
            data,
            gamma=1.0,
            effective_rank=model.adapter_rank,
        )
        loss = F.cross_entropy(
            logits[calibration_mask],
            data.y[calibration_mask],
        )
        loss.backward()

        order_gradients = []
        for adapter in adapters:
            if adapter.matrix.grad is None:
                raise RuntimeError("Missing adapter gradient")
            order_gradients.append(adapter.matrix.grad.detach())
        order_gradient = torch.cat(order_gradients, dim=1)

        evaluation, _ = response_evaluation_matrix(
            band_count,
            model.order_count,
            order_gradient.device,
            order_gradient.dtype,
        )
        band_gradient = evaluation @ order_gradient
        return band_gradient.detach().cpu(), float(band_gradient.norm().cpu())
    finally:
        model.zero_grad(set_to_none=True)
        model.load_adapter_state(adapter_snapshot)
        model.set_train_scope("all")
        model.train(previous_training)


def collect_fedscope_probe(
    model: CrossNetworkSpectralGNN,
    data,
    calibration_mask: torch.Tensor,
    band_count: int,
    degree: int,
    structural_probe_count: int,
    structural_seed: int,
) -> Dict[str, object]:
    previous_training = bool(model.training)
    model.eval()
    with torch.no_grad():
        _, logits = model(data, gamma=0.0, effective_rank=0)
        task = task_residual_spectrum(
            logits,
            data.y,
            calibration_mask,
            data.edge_index,
            band_count,
            degree,
        )
        structure = structural_spectrum(
            int(data.num_nodes),
            data.edge_index,
            band_count,
            degree,
            structural_probe_count,
            structural_seed,
            data.x.dtype,
            data.x.device,
        )
    model.train(previous_training)

    gradient, gradient_norm = adapter_response_gradient(
        model,
        data,
        calibration_mask,
        band_count,
    )
    _, centers = response_evaluation_matrix(
        band_count,
        model.order_count,
        torch.device("cpu"),
        torch.float64,
    )

    task_np = task.detach().cpu().to(torch.float64).numpy()
    structure_np = structure.detach().cpu().to(torch.float64).numpy()
    centers_np = centers.numpy()
    return {
        "band_centers": centers_np.tolist(),
        "task_signature": task_np.tolist(),
        "structure_signature": structure_np.tolist(),
        "task_entropy": float(
            -np.sum(task_np * np.log(np.maximum(task_np, 1e-12)))
        ),
        "task_high_mass": float(task_np[len(task_np) // 2 :].sum()),
        "task_centroid": float(np.dot(task_np, centers_np)),
        "gradient_band_matrix": gradient.to(torch.float64).numpy().tolist(),
        "gradient_norm": float(gradient_norm),
    }
