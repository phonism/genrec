"""Unified CLI entrypoint for GenRec.

Examples:
    genrec list
    genrec list --task generative
    genrec train sasrec --split beauty --dry-run
    genrec train onerec --config config/onerec/amazon/sft.gin --split beauty --gin "train_sft.epochs=1"
    genrec check
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import subprocess
import sys
from typing import List, Optional, Sequence

from genrec.core.model import TaskType, get_model_spec, list_models
from genrec.core.tokenizer import list_tokenizers


def _cmd_list(args: argparse.Namespace) -> int:
    task = TaskType(args.task) if args.task else None
    specs = list_models(task=task)
    print(f"{'MODEL':<18} {'TASK':<12} {'DEFAULT CONFIG':<44} DESCRIPTION")
    print("-" * 110)
    for spec in specs:
        print(f"{spec.name:<18} {spec.task.value:<12} {spec.default_config:<44} {spec.description}")
    if task is None or task == TaskType.TOKENIZER:
        print(f"\nRegistered ItemTokenizers: {', '.join(list_tokenizers())}")
    return 0


def build_train_command(
    model_name: str,
    config_path: Optional[str] = None,
    split: Optional[str] = None,
    gin_overrides: Sequence[str] = (),
    python_bin: Optional[str] = None,
) -> List[str]:
    """Construct the canonical command list to launch a registered model trainer."""
    spec = get_model_spec(model_name)
    cfg = config_path or spec.default_config
    cmd = [python_bin or sys.executable, "-m", spec.trainer_module, cfg]
    if split:
        cmd.extend(["--split", split])
    for binding in gin_overrides:
        cmd.extend(["--gin", binding])
    return cmd


def _cmd_train(args: argparse.Namespace) -> int:
    cmd = build_train_command(
        model_name=args.model,
        config_path=args.config,
        split=args.split,
        gin_overrides=args.gin,
    )
    if args.dry_run:
        print(" ".join(shlex.quote(part) for part in cmd))
        return 0
    return subprocess.call(cmd)


def _cmd_check(args: argparse.Namespace) -> int:
    repo_root = Path(args.root).resolve()
    check_script = repo_root / "scripts" / "check_benchmarks.py"
    if not check_script.exists():
        print(f"check_benchmarks.py not found under {repo_root}", file=sys.stderr)
        return 1
    cmd = [sys.executable, str(check_script)]
    return subprocess.call(cmd, cwd=str(repo_root))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="genrec",
        description="GenRec: Unified CLI for generative, sequential, and CTR recommendation.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List registered models and tokenizers.")
    p_list.add_argument(
        "--task",
        choices=[t.value for t in TaskType],
        default=None,
        help="Filter models by task family.",
    )
    p_list.set_defaults(func=_cmd_list)

    p_train = sub.add_parser("train", help="Launch a registered model trainer.")
    p_train.add_argument("model", help="Registered model name (see `genrec list`).")
    p_train.add_argument("--config", default=None, help="Override default .gin config path.")
    p_train.add_argument("--split", default=None, help="Dataset split (replaces {split}).")
    p_train.add_argument("--gin", action="append", default=[], help="Extra Gin override(s).")
    p_train.add_argument("--dry-run", action="store_true", help="Print command without executing.")
    p_train.set_defaults(func=_cmd_train)

    p_check = sub.add_parser("check", help="Verify published benchmark tables against CSVs.")
    p_check.add_argument("--root", default=".", help="Repository root path.")
    p_check.set_defaults(func=_cmd_check)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
