"""Command-line entry point for experiment sweeps and checkpoint refusal."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from saealib.checkpoint import _checkpoint_unsupported
from saealib.exceptions import ConfigurationError, ValidationError
from saealib.experiment._config import ExperimentConfig
from saealib.experiment._progress import RichProgress, TqdmProgress
from saealib.experiment._runner import ExperimentRunner


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI.

    Returns 0 for success, 2 for configuration errors, and 1 for trial errors.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "resume":
        print(
            f"configuration error: {_checkpoint_unsupported('saealib resume')}",
            file=sys.stderr,
        )
        return 2
    try:
        config = ExperimentConfig.from_yaml(args.config)
        if args.workers is not None:
            config = replace(config, n_workers=args.workers)
    except (
        ValidationError,
        OSError,
        ValueError,
        TypeError,
    ) as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    try:
        ExperimentRunner(config, _progress(args.progress), args.overwrite).run()
        return 0
    except (ConfigurationError, ValidationError) as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"trial execution failed: {exc}", file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="saealib")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--workers", type=int)
    run.add_argument("--progress", choices=("silent", "tqdm", "rich"), default="silent")
    run.add_argument("--overwrite", action="store_true")
    resume = commands.add_parser("resume")
    resume.add_argument("--run", type=Path, required=True)
    return parser


def _progress(name: str):
    if name == "tqdm":
        return TqdmProgress()
    if name == "rich":
        return RichProgress()
    return None


if __name__ == "__main__":
    raise SystemExit(main())
