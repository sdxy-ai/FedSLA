import torch
from torch_geometric.data import Data

from openfgl.flcore.fedsla_xn.model import CrossNetworkSpectralGNN


torch.manual_seed(0)
data = Data(
    x=torch.randn(8, 5),
    edge_index=torch.tensor(
        [
            [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 0],
            [1, 0, 2, 1, 3, 2, 4, 3, 5, 4, 6, 5, 7, 6, 0, 7],
        ],
        dtype=torch.long,
    ),
    y=torch.tensor([0, 1, 0, 1, 0, 1, 0, 1]),
)
model = CrossNetworkSpectralGNN(
    input_dim=5,
    hidden_dim=8,
    output_dim=2,
    num_layers=2,
    order_count=3,
    dropout=0.0,
    adapter_mode="lowrank",
    adapter_rank=2,
)
model.eval()
with torch.no_grad():
    _, base = model(data, gamma=0.0, effective_rank=0)
    _, zero_rank = model(data, gamma=1.0, effective_rank=0)
assert torch.equal(base, zero_rank)

shared = model.shared_state()
assert shared
assert all(name.startswith("shared_layers.") for name in shared)
assert all("private_adapter" not in name for name in shared)
assert model.effective_adapter_parameter_count(1) == 2 * (3 + 8)
print("PASS: FedSLA-XN model identity and scope")
