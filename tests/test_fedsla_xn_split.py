import torch

from openfgl.flcore.fedsla_xn.data import stratified_four_way_masks

labels = torch.tensor([0] * 20 + [1] * 20 + [2] * 20)
first = stratified_four_way_masks(
    labels,
    train_ratio=0.3,
    calibration_ratio=0.1,
    val_ratio=0.2,
    test_ratio=0.4,
    seed=7,
)
second = stratified_four_way_masks(
    labels,
    train_ratio=0.3,
    calibration_ratio=0.1,
    val_ratio=0.2,
    test_ratio=0.4,
    seed=7,
)
assert all(torch.equal(a, b) for a, b in zip(first, second))
coverage = first[0] | first[1] | first[2] | first[3]
assert bool(coverage.all())
for left in range(4):
    for right in range(left + 1, 4):
        assert not bool((first[left] & first[right]).any())
print("PASS: FedSLA-XN deterministic four-way split")
