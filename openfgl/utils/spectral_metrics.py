import torch
import math


def chebyshev_values(lambdas, K):
    """
    Compute Chebyshev polynomial values T_0..T_K at lambdas.
    lambdas should already be scaled into [-1, 1].
    Return shape: [B, K+1].
    """
    lambdas = torch.as_tensor(lambdas, dtype=torch.float32)
    values = [torch.ones_like(lambdas)]
    if K == 0:
        return torch.stack(values, dim=-1)
    values.append(lambdas)
    for _ in range(2, K + 1):
        values.append(2 * lambdas * values[-1] - values[-2])
    return torch.stack(values, dim=-1)


def cheb_response(theta, lambdas):
    """
    theta: [K+1, C] or [K+1]
    lambdas: [B], scaled into [-1, 1]
    return: [B, C] or [B]
    """
    theta = torch.as_tensor(theta, dtype=torch.float32)
    K = theta.shape[0] - 1
    T = chebyshev_values(lambdas, K)
    return T @ theta


def spectral_response_mismatch(theta_i, theta_g, mu, lambdas):
    """
    Compute sum_b mu[b] * ||h_i(lambda_b)-h_g(lambda_b)||^2.

    theta_i/theta_g: [K+1, C]
    mu: [B], frequency histogram, will be normalized.
    lambdas: [B], scaled frequency centers.
    """
    mu = torch.as_tensor(mu, dtype=torch.float32)
    mu = mu / mu.sum().clamp(min=1e-12)

    hi = cheb_response(theta_i, lambdas)
    hg = cheb_response(theta_g, lambdas)
    diff = (hi - hg).pow(2)

    if diff.dim() == 2:
        diff = diff.mean(dim=-1)

    return (mu * diff).sum().item()


def uniform_mu(num_bins):
    return torch.ones(num_bins, dtype=torch.float32) / float(num_bins)


def scaled_laplacian_bin_centers(num_bins):
    """
    Centers in [-1, 1] for scaled normalized Laplacian.
    """
    edges = torch.linspace(-1.0, 1.0, num_bins + 1)
    return 0.5 * (edges[:-1] + edges[1:])
