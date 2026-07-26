from __future__ import annotations

import math

import torch

from openfgl.flcore.hytg_sp_gin_ucr.ucr_utils import (
    bonferroni_one_sided_z,
    choose_candidate,
    paired_gain_statistics,
    variance_adaptive_update,
)


def main() -> None:
    z1 = bonferroni_one_sided_z(0.05, 1)
    z4 = bonferroni_one_sided_z(0.05, 4)
    assert z4 > z1 > 0.0

    base = torch.tensor([1.0, 1.2, 0.8, 1.1])
    better = torch.tensor([0.8, 1.0, 0.7, 0.9])
    stats = paired_gain_statistics(base, better, z_value=1.0)
    assert stats.n == 4
    assert stats.mean > 0.0
    assert stats.positive_rate == 1.0

    first = variance_adaptive_update(
        0.01,
        0.01,
        None,
        variance_floor=1e-8,
        process_noise=1e-7,
        enabled=True,
    )
    second = variance_adaptive_update(
        0.02,
        0.001,
        {
            "mean": first.posterior_mean,
            "variance": first.posterior_variance,
            "count": first.count,
        },
        variance_floor=1e-8,
        process_noise=1e-7,
        enabled=True,
    )
    assert 0.0 < second.current_weight < 1.0
    assert first.posterior_mean < second.posterior_mean < 0.021

    records = [
        {
            "gamma": 0.05,
            "n": 20,
            "mean_gain": 0.001,
            "lcb_gain": -0.0001,
            "posterior_mean_gain": 0.001,
            "base_macro_f1": 0.5,
            "candidate_macro_f1": 0.5,
        },
        {
            "gamma": 0.10,
            "n": 20,
            "mean_gain": 0.0008,
            "lcb_gain": 0.0002,
            "posterior_mean_gain": 0.0007,
            "base_macro_f1": 0.5,
            "candidate_macro_f1": 0.51,
        },
    ]
    naive = choose_candidate(
        records,
        rule="naive",
        gain_margin=0.0,
        f1_tolerance=1e-12,
        min_graphs=2,
    )
    safe = choose_candidate(
        records,
        rule="lcb",
        gain_margin=0.0,
        f1_tolerance=1e-12,
        min_graphs=2,
    )
    assert math.isclose(float(naive["gamma"]), 0.05)
    assert math.isclose(float(safe["gamma"]), 0.10)

    print("PASS: Bonferroni one-sided critical value")
    print("PASS: paired per-example NLL statistics")
    print("PASS: variance-adaptive temporal update")
    print("PASS: naive and safe candidate selection differ as expected")


if __name__ == "__main__":
    main()
