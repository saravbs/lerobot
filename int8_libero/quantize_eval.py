"""Quantize selected SmolVLA modules, then immediately run LeRobot evaluation."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from .quantize import PART_CLI_CHOICES, quantize_checkpoint


DEFAULT_SOURCE = "outputs/train/200k-test/smolvla_200k_lr64/checkpoints/last/pretrained_model"
EVAL_DEFAULTS = (
    ("--env.type", "libero"),
    ("--env.task", "libero_spatial"),
    ("--eval.batch_size", "2"),
    ("--eval.n_episodes", "50"),
    ("--policy.n_action_steps", "10"),
    (
        "--rename_map",
        '{"observation.images.image": "observation.images.camera1", '
        '"observation.images.image2": "observation.images.camera2"}',
    ),
    ("--policy.empty_cameras", "1"),
    ("--seed", "1000"),
    ("--env.init_states", "true"),
)


def _option_present(argv: list[str], option: str) -> bool:
    return any(item == option or item.startswith(option + "=") for item in argv)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="LIBERO evaluation defaults are applied when omitted; explicit arguments override them.",
    )
    parser.add_argument("--source", default=DEFAULT_SOURCE, help=f"Fine-tuned checkpoint (default: {DEFAULT_SOURCE})")
    parser.add_argument("--output", required=True, help="Output directory for the quantized checkpoint")
    parser.add_argument("--precision", choices=("int8",), default="int8")
    parser.add_argument("--target", choices=("weights",), default="weights")
    parser.add_argument(
        "--part", action="append", choices=PART_CLI_CHOICES, required=True,
        help="Part to quantize; repeat for multiple parts, or use 'all'.",
    )
    parser.add_argument(
        "--monitor-gpu", choices=("true", "false"), default="false",
        help="Write per-task GPU memory/time reports (default: false).",
    )
    args, eval_args = parser.parse_known_args()
    if eval_args and eval_args[0] == "--":
        eval_args = eval_args[1:]

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    os.environ["INT8_LIBERO_MONITOR_GPU"] = args.monitor_gpu
    output = quantize_checkpoint(
        args.source,
        args.output,
        precision=args.precision,
        target=args.target,
        parts=args.part,
    )

    # The quantized output must be the evaluated policy. Remove any policy.path
    # forwarded after `--` so it cannot accidentally select the source model.
    filtered_eval_args: list[str] = []
    skip_next = False
    for item in eval_args:
        if skip_next:
            skip_next = False
            continue
        if item == "--policy.path":
            skip_next = True
            continue
        if item.startswith("--policy.path="):
            continue
        filtered_eval_args.append(item)

    for option, default in EVAL_DEFAULTS:
        if not _option_present(filtered_eval_args, option):
            filtered_eval_args.append(f"{option}={default}")

    sys.argv = [
        sys.argv[0],
        *filtered_eval_args,
        f"--policy.path={Path(output)}",
    ]
    from .evaluate import main as evaluate_main

    evaluate_main()


if __name__ == "__main__":
    main()
