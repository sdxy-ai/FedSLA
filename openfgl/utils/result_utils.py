import csv
import json
import os
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import torch


def ensure_dir(path: str):
    """
    Create directory if not exists.
    """
    if path is None or path == "":
        return

    os.makedirs(path, exist_ok=True)


def _to_serializable_value(value: Any):
    """
    Convert common Python / numpy / torch values to CSV/JSON friendly values.
    """
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()

    if isinstance(value, np.ndarray):
        if value.size == 1:
            return value.item()
        return value.tolist()

    if isinstance(value, (np.float32, np.float64)):
        return float(value)

    if isinstance(value, (np.int32, np.int64)):
        return int(value)

    if value is None:
        return ""

    return value


def _normalize_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert row values to serializable values.
    """
    return {key: _to_serializable_value(value) for key, value in row.items()}


def _read_existing_csv(path: str) -> List[Dict[str, Any]]:
    """
    Read existing CSV rows.
    """
    if not os.path.exists(path):
        return []

    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def _union_fieldnames(rows: Iterable[Dict[str, Any]]) -> List[str]:
    """
    Build stable union of field names.
    """
    fieldnames: List[str] = []

    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    return fieldnames


def append_csv(path: str, row: Dict[str, Any]):
    """
    Append one row to CSV.

    If a new row introduces new columns, this function rewrites the file
    with the union of old and new columns.
    """
    ensure_dir(os.path.dirname(path))

    row = _normalize_row(row)

    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
        return

    existing_rows = _read_existing_csv(path)
    all_rows = existing_rows + [row]
    fieldnames = _union_fieldnames(all_rows)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for item in all_rows:
            writer.writerow(item)


def write_rows_csv(
    path: str,
    rows: List[Dict[str, Any]],
    append: bool = True,
):
    """
    Write multiple rows to CSV.

    Args:
        path: output CSV path.
        rows: list of dictionaries.
        append: whether to append to existing CSV.
    """
    if rows is None or len(rows) == 0:
        return

    ensure_dir(os.path.dirname(path))

    normalized_rows = [_normalize_row(row) for row in rows]

    if append and os.path.exists(path):
        existing_rows = _read_existing_csv(path)
        all_rows = existing_rows + normalized_rows
    else:
        all_rows = normalized_rows

    fieldnames = _union_fieldnames(all_rows)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in all_rows:
            writer.writerow(row)


def save_json(path: str, obj: Any, indent: int = 2):
    """
    Save object to JSON.
    """
    ensure_dir(os.path.dirname(path))

    def default(o):
        return _to_serializable_value(o)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False, default=default)


def load_json(path: str) -> Any:
    """
    Load JSON file.
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def state_dict_numel(state_dict: Any) -> int:
    """
    Count number of scalar parameters in a state_dict-like object.

    Supports:
    - dict[str, Tensor]
    - dict with nested tensors
    - list/tuple of tensors
    """
    if state_dict is None:
        return 0

    if isinstance(state_dict, torch.Tensor):
        return int(state_dict.numel())

    if isinstance(state_dict, dict):
        total = 0
        for value in state_dict.values():
            total += state_dict_numel(value)
        return int(total)

    if isinstance(state_dict, (list, tuple)):
        total = 0
        for value in state_dict:
            total += state_dict_numel(value)
        return int(total)

    return 0


def model_numel(model: torch.nn.Module, trainable_only: bool = False) -> int:
    """
    Count model parameters.
    """
    if model is None:
        return 0

    total = 0

    for param in model.parameters():
        if trainable_only and not param.requires_grad:
            continue
        total += param.numel()

    return int(total)


def model_adapter_numel(model):
    """
    Count lightweight personalized adapter/preference parameters.

    Supported models:
        1. FedSLA:
            parameters ending with .A or .B

        2. Spatial-LoRA:
            parameters ending with .A or .B

        3. FedSSP-PyG:
            model.adapter_num_parameters(), usually the preference vector

        4. Other compatible models:
            parameters named preference
    """
    if model is None:
        return 0

    # Preferred interface for custom models.
    if hasattr(model, "adapter_num_parameters"):
        try:
            value = model.adapter_num_parameters()

            if hasattr(value, "item"):
                value = value.item()

            return int(value)
        except Exception:
            pass

    total = 0

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # FedSLA / Spatial-LoRA low-rank adapters.
        if name.endswith(".A") or name.endswith(".B"):
            total += param.numel()

        # FedSSP-PyG preference vector.
        elif name == "preference" or name.endswith(".preference"):
            total += param.numel()

        # Optional compatibility for other adapter naming.
        elif "adapter" in name.lower() and param.requires_grad:
            total += param.numel()

    return int(total)


def model_global_numel(model: torch.nn.Module) -> int:
    """
    Count global/uploadable parameters when model has global_state_dict().
    Otherwise count all parameters except adapter parameters.
    """
    if model is None:
        return 0

    if hasattr(model, "global_state_dict") and callable(model.global_state_dict):
        return state_dict_numel(model.global_state_dict())

    total = 0

    for name, param in model.named_parameters():
        if name.endswith(".A") or name.endswith(".B") or name.endswith(".Delta"):
            continue
        total += param.numel()

    return int(total)


def summarize_numeric_rows(
    rows: List[Dict[str, Any]],
    keys: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Summarize numeric columns from rows.

    Returns mean/std/min/max for selected keys.
    """
    if rows is None or len(rows) == 0:
        return {}

    if keys is None:
        keys = []

        for row in rows:
            for key, value in row.items():
                try:
                    float(value)
                    if key not in keys:
                        keys.append(key)
                except Exception:
                    continue

    summary = {}

    for key in keys:
        values = []

        for row in rows:
            if key not in row:
                continue

            try:
                values.append(float(row[key]))
            except Exception:
                continue

        if len(values) == 0:
            continue

        arr = np.array(values, dtype=float)
        summary[f"{key}_mean"] = float(np.mean(arr))
        summary[f"{key}_std"] = float(np.std(arr))
        summary[f"{key}_min"] = float(np.min(arr))
        summary[f"{key}_max"] = float(np.max(arr))

    return summary