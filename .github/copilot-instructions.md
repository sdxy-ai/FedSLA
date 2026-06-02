# Copilot / AI agent instructions for OpenFGL

Short, actionable guidance to make an AI coding agent productive in this repository.

## Big picture
- Package root: `openfgl/` — single Python package providing datasets, tasks, models, FL algorithms, and utilities.
- Core flow: `openfgl/flcore/trainer.py` instantiates `openfgl.data.distributed_dataset_loader.FGLDataset` → builds `clients` via `openfgl.utils.basic_utils.load_client` and `server` via `load_server` → orchestrates rounds using an in-memory `message_pool` dict (no network).
- Data layout: source datasets under `dataset/global/` and processed per-simulation in `dataset/distrib/...` (processed client files are `data_0.pt`, `data_1.pt`, ...).

## Major components & where to look
- Algorithms: `openfgl/flcore/<algorithm>/` — each algorithm commonly provides `client.py`, `server.py`, optional `_utils.py` and config.
- Dataset pipeline: `openfgl/data/` — look at `distributed_dataset_loader.py`, `global_dataset_loader.py` and `simulation.py` for partitioning logic.
- Models: `openfgl/model/` contains GNN implementations (`gcn.py`, `gat.py`, `graphsage.py`, ...).
- Tasks: `openfgl/task/` (e.g. `node_cls`, `graph_cls`) present task wrappers used by clients/servers via `load_task`.
- Utilities: `openfgl/utils/basic_utils.py` contains critical registration helpers (`load_client`, `load_server`, `load_task`) and `seed_everything`.

## How to run / common developer flows
- Install for development: `pip install -e .` from repo root.
- Minimal run example (use README pattern):

```bash
python -c "from openfgl.config import args; args.root='your_data_root'; from openfgl.flcore.trainer import FGLTrainer; FGLTrainer(args).train()"
```

- To re-generate processed distributed datasets, instantiate `FGLDataset(args)` and run its `process()`; processed directory is computed by the `processed_dir` property (depends on `args.simulation_mode`, `args.dataset`, `args.num_clients`, etc.).

## Project-specific conventions (must-follow)
- Algorithm registration is manual: when adding `openfgl/flcore/<name>/`, add `<name>` to `supported_fl_algorithm` in `openfgl/config.py` and add the import/return branches in `openfgl/utils/basic_utils.py` for both `load_client` and `load_server` (follow existing mapping pattern).
- Configuration is centralized: mutate `openfgl.config.args` before creating `FGLTrainer`; components import that `args` object.
- Processed dataset path is deterministic: changing simulation-related args changes `processed_dir` — treat processed data as cache and re-run processing when args change.
- Client-server messaging is in-process: the `message_pool` dict passes info and coordination; code changes should respect this pattern when adding new communication fields.

## Integration points & dependencies
- Build/packaging: `pyproject.toml` uses `hatchling` but `pip install -e .` is adequate for development.
- ML deps: PyTorch, PyTorch Geometric and related libs; check `pyproject.toml` for details.

## Editing patterns & quick examples
- To add a new FL algorithm `myalgo`:
  - create `openfgl/flcore/myalgo/client.py` with a client class (follow `FedAvgClient` pattern).
  - create `openfgl/flcore/myalgo/server.py` with a server class.
  - add `myalgo` to `supported_fl_algorithm` in `openfgl/config.py`.
  - add import/return in `openfgl/utils/basic_utils.py` `load_client` / `load_server`.
- To add a new dataset loader: implement loader in `openfgl/data/global_dataset_loader.py` (or new helper) and add dataset name to supported lists in `openfgl/config.py`.

## Debug / tests tips
- Use CPU device fallback: `args.use_cuda=False` to simplify debugging; trainer selects device via `args.gpuid` and `args.use_cuda`.
- Reproducibility: call `openfgl.utils.basic_utils.seed_everything(seed)` early.
- Inspect processed data: check `dataset/distrib/<...>/data_*.pt` and `description.txt` (saved by `FGLDataset.save_dataset_description()`).

If anything in this doc is unclear or you want more detail in a specific area (e.g., adding CI steps, a canonical run script, or codegen helpers), tell me which section to expand.
