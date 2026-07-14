#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"{label}: expected exactly one match, found {count}. "
            "Inspect the local file before applying this patch."
        )
    return text.replace(old, new, 1)


def backup(path: Path) -> None:
    target = path.with_suffix(path.suffix + ".before_soft_agreement")
    if not target.exists():
        shutil.copy2(path, target)
        print(f"[BACKUP] {target}")


def patch_bscr_utils(text: str) -> str:
    if "agreement_mode: str =" not in text:
        text = replace_once(
            text,
            """    agreement_gate: bool,\n    warmup_active: bool,\n) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:\n""",
            """    agreement_gate: bool,\n    warmup_active: bool,\n    agreement_mode: str = \"legacy\",\n    agreement_margin: float = 0.0,\n    agreement_temperature: float = 0.25,\n) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:\n""",
            "build_bscr_routing signature",
        )

    if "resolved_agreement_mode =" not in text:
        text = replace_once(
            text,
            """    if not 0.0 <= stability_threshold <= 1.0:\n        raise ValueError(\"stability_threshold must be in [0,1]\")\n\n    num_clients = ema_responses.size(0)\n""",
            """    if not 0.0 <= stability_threshold <= 1.0:\n        raise ValueError(\"stability_threshold must be in [0,1]\")\n\n    resolved_agreement_mode = str(agreement_mode).strip().lower()\n    if resolved_agreement_mode == \"legacy\":\n        resolved_agreement_mode = (\n            \"hard\" if agreement_gate else \"off\"\n        )\n    if resolved_agreement_mode not in {\"hard\", \"soft\", \"off\"}:\n        raise ValueError(\n            \"agreement_mode must be one of \"\n            \"['legacy', 'hard', 'soft', 'off']\"\n        )\n    if float(agreement_temperature) <= 0.0:\n        raise ValueError(\n            \"agreement_temperature must be positive\"\n        )\n\n    num_clients = ema_responses.size(0)\n""",
            "agreement validation",
        )

    if '"raw_agreement": zeros' not in text:
        text = replace_once(
            text,
            """            \"agreement\": zeros,\n            \"self_retention\": torch.ones_like(zeros),\n""",
            """            \"agreement\": zeros,\n            \"raw_agreement\": zeros,\n            \"agreement_gate\": zeros,\n            \"self_retention\": torch.ones_like(zeros),\n""",
            "single-client diagnostics",
        )

    if "raw_agreements = []" not in text:
        text = replace_once(
            text,
            """    stabilities = []\n    agreements = []\n    self_retentions = []\n""",
            """    stabilities = []\n    agreements = []\n    raw_agreements = []\n    agreement_gates = []\n    self_retentions = []\n""",
            "diagnostic lists",
        )

    if "agreement_gate_value = torch.sigmoid" not in text:
        old = """        peer_mix = peer_routes @ vectors\n        agreement = F.cosine_similarity(vectors, peer_mix, dim=1, eps=1e-12)\n        agreement = torch.clamp(agreement, min=0.0, max=1.0)\n\n        self_retention = (\n            float(alpha_min)\n            + (float(alpha_max) - float(alpha_min)) * (1.0 - agreement)\n        )\n        self_retention = torch.clamp(\n            self_retention,\n            min=float(alpha_min),\n            max=float(alpha_max),\n        )\n\n        route = (\n            self_retention.unsqueeze(1) * identity\n            + (1.0 - self_retention).unsqueeze(1) * peer_routes\n        )\n        route = route / (route.sum(dim=1, keepdim=True) + 1e-12)\n\n        gate = agreement if agreement_gate else torch.ones_like(agreement)\n        route_lambda = float(lambda_max) * confidence * stability * gate\n        eligible = (\n            (stability >= float(stability_threshold))\n            & (agreement > 0.0)\n            & (confidence > 0.0)\n        )\n"""
        new = """        peer_mix = peer_routes @ vectors\n        raw_agreement = F.cosine_similarity(\n            vectors,\n            peer_mix,\n            dim=1,\n            eps=1e-12,\n        )\n\n        # Keep the original non-negative agreement for self-retention.\n        # The new soft mode changes only lambda gating, so this remains\n        # a clean one-factor experiment.\n        agreement = torch.clamp(\n            raw_agreement,\n            min=0.0,\n            max=1.0,\n        )\n\n        if resolved_agreement_mode == \"hard\":\n            agreement_gate_value = agreement\n        elif resolved_agreement_mode == \"soft\":\n            agreement_gate_value = torch.sigmoid(\n                (\n                    raw_agreement\n                    - float(agreement_margin)\n                )\n                / float(agreement_temperature)\n            )\n        else:\n            agreement_gate_value = torch.ones_like(agreement)\n\n        self_retention = (\n            float(alpha_min)\n            + (float(alpha_max) - float(alpha_min))\n            * (1.0 - agreement)\n        )\n        self_retention = torch.clamp(\n            self_retention,\n            min=float(alpha_min),\n            max=float(alpha_max),\n        )\n\n        route = (\n            self_retention.unsqueeze(1) * identity\n            + (1.0 - self_retention).unsqueeze(1) * peer_routes\n        )\n        route = route / (route.sum(dim=1, keepdim=True) + 1e-12)\n\n        route_lambda = (\n            float(lambda_max)\n            * confidence\n            * stability\n            * agreement_gate_value\n        )\n\n        if resolved_agreement_mode == \"soft\":\n            eligible_agreement = (\n                raw_agreement > float(agreement_margin)\n            )\n        else:\n            # Preserve old hard/off eligibility for reproducibility.\n            eligible_agreement = agreement > 0.0\n\n        eligible = (\n            (stability >= float(stability_threshold))\n            & eligible_agreement\n            & (confidence > 0.0)\n        )\n"""
        text = replace_once(text, old, new, "agreement computation")

    if "raw_agreements.append" not in text:
        text = replace_once(
            text,
            """        stabilities.append(stability)\n        agreements.append(agreement)\n        self_retentions.append(self_retention)\n""",
            """        stabilities.append(stability)\n        agreements.append(agreement)\n        raw_agreements.append(raw_agreement)\n        agreement_gates.append(agreement_gate_value)\n        self_retentions.append(self_retention)\n""",
            "diagnostic append",
        )

    if '"raw_agreement": torch.stack' not in text:
        text = replace_once(
            text,
            """        \"stability\": torch.stack(stabilities, dim=0),\n        \"agreement\": torch.stack(agreements, dim=0),\n        \"self_retention\": torch.stack(self_retentions, dim=0),\n""",
            """        \"stability\": torch.stack(stabilities, dim=0),\n        \"agreement\": torch.stack(agreements, dim=0),\n        \"raw_agreement\": torch.stack(raw_agreements, dim=0),\n        \"agreement_gate\": torch.stack(agreement_gates, dim=0),\n        \"self_retention\": torch.stack(self_retentions, dim=0),\n""",
            "diagnostics dictionary",
        )

    compile(text, "bscr_utils.py", "exec")
    return text


def patch_server(text: str) -> str:
    if "self.bscr_agreement_mode" not in text:
        text = replace_once(
            text,
            """        self.bscr_agreement_gate = bool(\n            getattr(args, \"bscr_agreement_gate\", True)\n        )\n        self.bscr_warmup_rounds = int(\n""",
            """        self.bscr_agreement_gate = bool(\n            getattr(args, \"bscr_agreement_gate\", True)\n        )\n        self.bscr_agreement_mode = str(\n            getattr(args, \"bscr_agreement_mode\", \"legacy\")\n        ).strip().lower()\n        self.bscr_agreement_margin = float(\n            getattr(args, \"bscr_agreement_margin\", 0.0)\n        )\n        self.bscr_agreement_temperature = float(\n            getattr(args, \"bscr_agreement_temperature\", 0.25)\n        )\n        self.bscr_warmup_rounds = int(\n""",
            "server agreement attributes",
        )

    if "Unsupported bscr_agreement_mode" not in text:
        text = replace_once(
            text,
            """        if self.bscr_warmup_rounds < 0:\n            raise ValueError(\"bscr_warmup_rounds must be >= 0\")\n        if self.bscr_classifier_route not in [\n""",
            """        if self.bscr_warmup_rounds < 0:\n            raise ValueError(\"bscr_warmup_rounds must be >= 0\")\n        if self.bscr_agreement_mode not in [\n            \"legacy\",\n            \"hard\",\n            \"soft\",\n            \"off\",\n        ]:\n            raise ValueError(\"Unsupported bscr_agreement_mode\")\n        if self.bscr_agreement_temperature <= 0.0:\n            raise ValueError(\n                \"bscr_agreement_temperature must be positive\"\n            )\n        if self.bscr_classifier_route not in [\n""",
            "server validation",
        )

    if "agreement_mode=(" not in text:
        text = replace_once(
            text,
            """                    agreement_gate=self.bscr_agreement_gate,\n                    warmup_active=warmup_active,\n                )\n""",
            """                    agreement_gate=self.bscr_agreement_gate,\n                    warmup_active=warmup_active,\n                    agreement_mode=(\n                        self.bscr_agreement_mode\n                    ),\n                    agreement_margin=(\n                        self.bscr_agreement_margin\n                    ),\n                    agreement_temperature=(\n                        self.bscr_agreement_temperature\n                    ),\n                )\n""",
            "server build_bscr_routing call",
        )

    if "bscr_agreement_gate_mean" not in text:
        text = replace_once(
            text,
            """                self.supa_summary[\"bscr_agreement_mean\"] = float(\n                    bscr_diagnostics[\"agreement\"].mean().item()\n                )\n""",
            """                self.supa_summary[\"bscr_agreement_mean\"] = float(\n                    bscr_diagnostics[\"agreement\"].mean().item()\n                )\n                self.supa_summary[\"bscr_raw_agreement_mean\"] = float(\n                    bscr_diagnostics[\"raw_agreement\"].mean().item()\n                )\n                self.supa_summary[\"bscr_agreement_gate_mean\"] = float(\n                    bscr_diagnostics[\"agreement_gate\"].mean().item()\n                )\n""",
            "server summary",
        )

    compile(text, "server.py", "exec")
    return text


def patch_run_exp(text: str) -> str:
    if "--bscr_agreement_mode" not in text:
        text = replace_once(
            text,
            """    parser.add_argument(\n        \"--bscr_agreement_gate\",\n        type=int,\n        default=1,\n    )\n    parser.add_argument(\n        \"--bscr_warmup_rounds\",\n""",
            """    parser.add_argument(\n        \"--bscr_agreement_gate\",\n        type=int,\n        default=1,\n        help=\"Legacy switch used only in legacy mode.\",\n    )\n    parser.add_argument(\n        \"--bscr_agreement_mode\",\n        type=str,\n        default=\"legacy\",\n        choices=[\"legacy\", \"hard\", \"soft\", \"off\"],\n    )\n    parser.add_argument(\n        \"--bscr_agreement_margin\",\n        type=float,\n        default=0.0,\n    )\n    parser.add_argument(\n        \"--bscr_agreement_temperature\",\n        type=float,\n        default=0.25,\n    )\n    parser.add_argument(\n        \"--bscr_warmup_rounds\",\n""",
            "run_exp parser",
        )

    if "args.bscr_agreement_mode" not in text:
        text = replace_once(
            text,
            """    args.bscr_agreement_gate = bool(\n        cli.bscr_agreement_gate\n    )\n    args.bscr_warmup_rounds = cli.bscr_warmup_rounds\n""",
            """    args.bscr_agreement_gate = bool(\n        cli.bscr_agreement_gate\n    )\n    args.bscr_agreement_mode = cli.bscr_agreement_mode\n    args.bscr_agreement_margin = cli.bscr_agreement_margin\n    args.bscr_agreement_temperature = (\n        cli.bscr_agreement_temperature\n    )\n    args.bscr_warmup_rounds = cli.bscr_warmup_rounds\n""",
            "run_exp mapping",
        )

    if '"bscr_agreement_mode":' not in text:
        text = replace_once(
            text,
            """        \"bscr_agreement_gate\": args.bscr_agreement_gate,\n        \"bscr_warmup_rounds\": args.bscr_warmup_rounds,\n""",
            """        \"bscr_agreement_gate\": args.bscr_agreement_gate,\n        \"bscr_agreement_mode\": args.bscr_agreement_mode,\n        \"bscr_agreement_margin\": args.bscr_agreement_margin,\n        \"bscr_agreement_temperature\": (\n            args.bscr_agreement_temperature\n        ),\n        \"bscr_warmup_rounds\": args.bscr_warmup_rounds,\n""",
            "run_exp config output",
        )

    compile(text, "run_exp.py", "exec")
    return text


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path("."))
    args = parser.parse_args()
    repo = args.repo.resolve()

    paths = {
        "bscr_utils": repo / "openfgl/flcore/fedsla/bscr_utils.py",
        "server": repo / "openfgl/flcore/fedsla/server.py",
        "run_exp": repo / "run_exp.py",
    }
    for path in paths.values():
        if not path.is_file():
            raise SystemExit(f"Missing required file: {path}")

    originals = {
        key: path.read_text(encoding="utf-8")
        for key, path in paths.items()
    }
    patched = {
        "bscr_utils": patch_bscr_utils(originals["bscr_utils"]),
        "server": patch_server(originals["server"]),
        "run_exp": patch_run_exp(originals["run_exp"]),
    }

    for path in paths.values():
        backup(path)
    for key, path in paths.items():
        path.write_text(patched[key], encoding="utf-8")
        print(f"[PATCHED] {path}")

    print("[OK] Soft Agreement patch applied and syntax-checked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())