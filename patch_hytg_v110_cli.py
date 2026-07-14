#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import shutil
import subprocess
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
    )
    args = parser.parse_args()
    repo = args.repo.resolve()

    run_exp = repo / "run_exp.py"
    runner = (
        repo
        / "scripts/run_fedsla_hytg_v1.sh"
    )

    if not run_exp.is_file():
        raise SystemExit(f"Missing file: {run_exp}")
    if not runner.is_file():
        raise SystemExit(f"Missing file: {runner}")

    run_source = run_exp.read_text(
        encoding="utf-8",
    )
    runner_source = runner.read_text(
        encoding="utf-8",
    )

    if (
        "--hytg_utility_loss_margin"
        not in run_source
    ):
        parser_anchor = (
            '    parser.add_argument(\n'
            '        "--hytg_utility_margin",\n'
            '        type=float,\n'
            '        default=0.0,\n'
            '    )\n'
        )
        parser_insert = (
            parser_anchor
            + '    parser.add_argument(\n'
            + '        "--hytg_utility_loss_margin",\n'
            + '        type=float,\n'
            + '        default=1e-4,\n'
            + '    )\n'
        )
        if parser_anchor not in run_source:
            raise RuntimeError(
                "Cannot find utility margin parser block"
            )
        run_source = run_source.replace(
            parser_anchor,
            parser_insert,
            1,
        )

        mapping_anchor = (
            '    args.hytg_utility_margin = (\n'
            '        cli.hytg_utility_margin\n'
            '    )\n'
        )
        mapping_insert = (
            mapping_anchor
            + '    args.hytg_utility_loss_margin = (\n'
            + '        cli.hytg_utility_loss_margin\n'
            + '    )\n'
        )
        if mapping_anchor not in run_source:
            raise RuntimeError(
                "Cannot find utility margin mapping"
            )
        run_source = run_source.replace(
            mapping_anchor,
            mapping_insert,
            1,
        )

        fields_anchor = (
            '        "hytg_utility_margin": (\n'
            '            args.hytg_utility_margin\n'
            '        ),\n'
        )
        fields_insert = (
            fields_anchor
            + '        "hytg_utility_loss_margin": (\n'
            + '            args.hytg_utility_loss_margin\n'
            + '        ),\n'
        )
        if fields_anchor not in run_source:
            raise RuntimeError(
                "Cannot find utility margin fields entry"
            )
        run_source = run_source.replace(
            fields_anchor,
            fields_insert,
            1,
        )

    if (
        "HYTG_UTILITY_LOSS_MARGIN="
        not in runner_source
    ):
        env_anchor = (
            'HYTG_UTILITY_MARGIN='
            '"${HYTG_UTILITY_MARGIN:-0.0}"\n'
        )
        env_insert = (
            env_anchor
            + 'HYTG_UTILITY_LOSS_MARGIN='
            + '"${HYTG_UTILITY_LOSS_MARGIN:-0.0001}"\n'
        )
        if env_anchor not in runner_source:
            raise RuntimeError(
                "Cannot find HYTG_UTILITY_MARGIN"
            )
        runner_source = runner_source.replace(
            env_anchor,
            env_insert,
            1,
        )

    if (
        "--hytg_utility_loss_margin"
        not in runner_source
    ):
        cli_anchor = (
            '    --hytg_utility_margin '
            '"${HYTG_UTILITY_MARGIN}" \\\n'
        )
        cli_insert = (
            cli_anchor
            + '    --hytg_utility_loss_margin '
            + '"${HYTG_UTILITY_LOSS_MARGIN}" \\\n'
        )
        if cli_anchor not in runner_source:
            raise RuntimeError(
                "Cannot find utility margin CLI line"
            )
        runner_source = runner_source.replace(
            cli_anchor,
            cli_insert,
            1,
        )

    ast.parse(run_source)

    backup_run = run_exp.with_name(
        run_exp.name + ".before_hytg_v110"
    )
    backup_runner = runner.with_name(
        runner.name + ".before_hytg_v110"
    )

    if not backup_run.exists():
        shutil.copy2(
            run_exp,
            backup_run,
        )
        print(f"[BACKUP] {backup_run}")

    if not backup_runner.exists():
        shutil.copy2(
            runner,
            backup_runner,
        )
        print(f"[BACKUP] {backup_runner}")

    run_exp.write_text(
        run_source,
        encoding="utf-8",
    )
    runner.write_text(
        runner_source,
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            "bash",
            "-n",
            str(runner),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            result.stderr
        )

    print(
        "[OK] HyTG v1.10 loss-margin "
        "CLI installed."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())