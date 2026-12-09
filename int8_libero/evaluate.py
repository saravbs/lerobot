"""Run LeRobot evaluation with a saved Brevitas INT8 weight-only policy."""

from __future__ import annotations

import json
import logging
import os
import inspect
import re
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .weight_only import WeightOnlyInt8Linear

logger = logging.getLogger("vit_int8_libero")


def load_quantized_policy(checkpoint_dir: str | Path, device: str | torch.device) -> nn.Module:
    """Rebuild SmolVLA with the serialized INT8 linears before loading weights."""
    from safetensors.torch import load_file
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    root = Path(checkpoint_dir).expanduser().resolve()
    metadata_path = root / "quantization.json"
    if not metadata_path.is_file():
        # Backward compatibility with the original ViT-only checkpoint format.
        metadata_path = root / "vit_int8.json"
    weights_path = root / "model.safetensors"
    if not metadata_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(
            f"{root} is not an INT8 checkpoint (expected quantization.json and model.safetensors)."
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("quantizer") != "Brevitas" or metadata.get("weight_bits") != 8:
        raise RuntimeError("Checkpoint quantization metadata is not Brevitas INT8.")
    if metadata.get("precision", "int8") != "int8" or metadata.get("target", "weights") != "weights":
        raise RuntimeError("This runner supports INT8 weight quantization only.")
    if metadata.get("activation_quantization") is not False:
        raise RuntimeError("This runner only supports weight-only quantization.")

    config = SmolVLAConfig.from_pretrained(str(root))
    # All non-quantized tensors are included in the saved safetensors file.
    # Avoid loading another pretrained VLM copy while creating the structure.
    config.load_vlm_weights = False
    config.device = str(device)
    policy = SmolVLAPolicy(config)

    for spec in metadata["layers"]:
        name = spec["name"]
        original = policy.get_submodule(name)
        if not isinstance(original, nn.Linear):
            raise TypeError(f"Expected nn.Linear at saved target {name}, got {type(original).__name__}")
        dummy_qweight = torch.zeros(
            (spec["out_features"], spec["in_features"]), dtype=torch.int8
        )
        dummy_scales = torch.ones(spec["out_features"], dtype=torch.float32)
        dummy_bias = (
            torch.zeros(spec["out_features"], dtype=original.weight.dtype)
            if spec["has_bias"]
            else None
        )
        dtype_name = spec.get("compute_dtype", str(original.weight.dtype)).removeprefix("torch.")
        compute_dtype = getattr(torch, dtype_name, None)
        if compute_dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise TypeError(f"Unsupported saved compute dtype {dtype_name!r} for layer {name}")
        replacement = WeightOnlyInt8Linear(
            spec["in_features"],
            spec["out_features"],
            qweight=dummy_qweight,
            scales=dummy_scales,
            bias=dummy_bias,
            compute_dtype=compute_dtype,
        )
        parent_name, _, child_name = name.rpartition(".")
        parent = policy.get_submodule(parent_name) if parent_name else policy
        setattr(parent, child_name, replacement)

    state = load_file(str(weights_path), device="cpu")
    incompatible = policy.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Checkpoint state mismatch: {incompatible}")

    policy.to(device)
    policy.eval()
    actual = [
        name for name, module in policy.named_modules() if isinstance(module, WeightOnlyInt8Linear)
    ]
    expected = [spec["name"] for spec in metadata["layers"]]
    if actual != expected:
        raise RuntimeError("Loaded INT8 layer set differs from checkpoint metadata.")
    logger.info(
        "Loaded %d Brevitas INT8 weight-only layers for %s on %s",
        len(actual),
        metadata.get("parts", ["vit"]),
        device,
    )
    return policy


def _checkpoint_path(policy_config: Any) -> Path:
    for attr in ("pretrained_path", "path"):
        value = getattr(policy_config, attr, None)
        if value:
            candidate = Path(value).expanduser()
            if (candidate / "quantization.json").is_file() or (candidate / "vit_int8.json").is_file():
                return candidate
    raise ValueError(
        "Pass the quantized model directory with --policy.path=<quantized-directory>."
    )


def _consume_monitor_flag() -> bool:
    """Read our monitoring option before LeRobot parses its own CLI arguments."""
    enabled = os.environ.get("INT8_LIBERO_MONITOR_GPU", "false").lower()
    cleaned = [sys.argv[0]]
    args = sys.argv[1:]
    index = 0
    while index < len(args):
        item = args[index]
        if item.startswith("--monitor-gpu="):
            enabled = item.split("=", 1)[1].lower()
        elif item == "--monitor-gpu":
            index += 1
            if index >= len(args):
                raise ValueError("--monitor-gpu requires true or false")
            enabled = args[index].lower()
        else:
            cleaned.append(item)
        index += 1
    if enabled not in {"true", "false"}:
        raise ValueError("--monitor-gpu must be true or false")
    sys.argv = cleaned
    return enabled == "true"


def main() -> None:
    """Load the quantized policy and optionally monitor each LIBERO task."""
    monitor_enabled = _consume_monitor_flag()
    from lerobot.scripts import lerobot_eval

    original_make_policy = lerobot_eval.make_policy
    original_eval_policy = lerobot_eval.eval_policy
    original_run_one = getattr(lerobot_eval, "run_one", None)
    original_eval_one = getattr(lerobot_eval, "eval_one", None)
    original_eval_policy_all = getattr(lerobot_eval, "eval_policy_all", None)

    def cli_value(option: str, default: str) -> str:
        for index, item in enumerate(sys.argv[1:]):
            if item.startswith(option + "="):
                return item.split("=", 1)[1]
            if item == option and index + 2 <= len(sys.argv[1:]):
                return sys.argv[index + 2]
        return default

    suite_name = cli_value("--env.task", "unknown_suite")
    checkpoint_value = cli_value("--policy.path", "")
    if not checkpoint_value:
        raise ValueError("Pass the evaluated quantized checkpoint with --policy.path=<checkpoint-directory>.")
    monitor = None
    monitored_attribute = None
    if monitor_enabled:
        from .monitoring import NvmlTaskMonitor

        interval_s = float(os.environ.get("INT8_LIBERO_MONITOR_INTERVAL_S", "1.0"))
        gpu_index = int(os.environ.get("INT8_LIBERO_GPU_INDEX", "0"))
        monitor = NvmlTaskMonitor(
            device_index=gpu_index,
            interval_s=interval_s,
            output_dir=Path(checkpoint_value).expanduser() / "gpu_metrics",
        )
        monitor.start()

        def run_with_task_monitor(original: Any, *args: Any, **kwargs: Any) -> Any:
            suite_label = None
            task_label = None
            try:
                bound = inspect.signature(original).bind_partial(*args, **kwargs)
                for name, value in bound.arguments.items():
                    if name.lower() in {"suite", "suite_name", "task_group"}:
                        if isinstance(value, str):
                            suite_label = value
                        else:
                            for attr in ("name", "suite", "task_group"):
                                candidate = getattr(value, attr, None)
                                if candidate is not None:
                                    suite_label = str(candidate)
                                    break
                    if name.lower() == "task_id":
                        if isinstance(value, (str, int)):
                            task_label = f"task_{value}"
                        else:
                            for attr in ("task_id", "id", "name"):
                                candidate = getattr(value, attr, None)
                                if candidate is not None:
                                    task_label = f"task_{candidate}"
                                    break
                    elif name.lower() in {"task", "task_name"} and task_label is None:
                        if isinstance(value, str):
                            task_label = value
                        else:
                            for attr in ("task_name", "name", "id"):
                                candidate = getattr(value, attr, None)
                                if candidate is not None:
                                    task_label = str(candidate)
                                    break
            except (TypeError, ValueError):
                pass
            suite_label = suite_label or suite_name
            task_label = task_label or "task_unknown"
            suite_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", suite_label)
            task_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", task_label)
            return monitor.run_task(suite_label, task_label, original, *args, **kwargs)

        def monitored_run_one(*args: Any, **kwargs: Any) -> Any:
            return run_with_task_monitor(original_run_one, *args, **kwargs)

        def monitored_eval_one(*args: Any, **kwargs: Any) -> Any:
            return run_with_task_monitor(original_eval_one, *args, **kwargs)

        def monitored_eval_policy(*args: Any, **kwargs: Any) -> Any:
            return run_with_task_monitor(original_eval_policy, *args, **kwargs)

        if callable(original_run_one):
            lerobot_eval.run_one = monitored_run_one
            monitored_attribute = "run_one"
        elif callable(original_eval_one):
            lerobot_eval.eval_one = monitored_eval_one
            monitored_attribute = "eval_one"
        else:
            lerobot_eval.eval_policy = monitored_eval_policy
            monitored_attribute = "eval_policy"

        if callable(original_eval_policy_all):
            def monitored_eval_policy_all(*args: Any, **kwargs: Any) -> Any:
                try:
                    bound = inspect.signature(original_eval_policy_all).bind_partial(*args, **kwargs)
                    parallel_tasks = bound.arguments.get("max_parallel_tasks", 1)
                except (TypeError, ValueError):
                    parallel_tasks = kwargs.get("max_parallel_tasks", 1)
                monitor.set_task_allocator_tracking(int(parallel_tasks) <= 1)
                return original_eval_policy_all(*args, **kwargs)

            lerobot_eval.eval_policy_all = monitored_eval_policy_all

    def make_quantized_policy(
        cfg: Any,
        ds_meta: Any = None,
        env_cfg: Any = None,
        rename_map: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> nn.Module:
        root = _checkpoint_path(cfg)
        device = getattr(cfg, "device", None) or "cuda"
        policy = load_quantized_policy(root, device)
        logger.info("LIBERO actions will use the saved INT8 weight-only backend.")
        return policy

    lerobot_eval.make_policy = make_quantized_policy
    try:
        # Keep LeRobot's environment construction, processors, episode loop,
        # success accounting, and output handling intact.
        lerobot_eval.eval_main()
    finally:
        lerobot_eval.make_policy = original_make_policy
        if monitored_attribute == "run_one":
            lerobot_eval.run_one = original_run_one
        elif monitored_attribute == "eval_one":
            lerobot_eval.eval_one = original_eval_one
        else:
            lerobot_eval.eval_policy = original_eval_policy
        if monitor is not None:
            monitor.close()
        if monitor_enabled and callable(original_eval_policy_all):
            lerobot_eval.eval_policy_all = original_eval_policy_all


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
