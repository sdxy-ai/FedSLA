#!/usr/bin/env python3
import torch
from openfgl.flcore.fedssp_xn import FedSSPXNModel

left = FedSSPXNModel(
    input_dim=1433, hidden_dim=64, output_dim=7,
    num_layers=2, heads=4, dropout=0.5,
)
right = FedSSPXNModel(
    input_dim=3703, hidden_dim=64, output_dim=6,
    num_layers=2, heads=4, dropout=0.5,
)
state = left.shared_state()
right.load_shared_state(state)
assert set(state) == set(right.shared_state())
for name, value in state.items():
    assert torch.equal(value, right.shared_state()[name]), name
assert not any(name.startswith("private_") for name in state)
print("[FEDSSP-XN SHARED-STATE PASS]")
