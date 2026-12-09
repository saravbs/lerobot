"""Quantize selected SmolVLA Linear weights to INT8 using Brevitas."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .weight_only import WeightOnlyInt8Linear

logger = logging.getLogger("vit_int8_libero")
PART_CHOICES = ("vit", "projector", "llm", "action")
PART_CLI_CHOICES = (*PART_CHOICES, "all")


def _normalize_parts(parts: list[str]) -> list[str]:
    normalized = list(dict.fromkeys(part.lower() for part in parts))
    unknown = sorted(set(normalized) - set(PART_CLI_CHOICES))
    if unknown:
        raise ValueError(f"Unsupported parts {unknown}; choose from {PART_CLI_CHOICES}.")
    return list(PART_CHOICES) if "all" in normalized else normalized


def _module_matches_part(name: str, part: str) -> bool:
    """Match a Linear module to one explicit SmolVLA subsystem."""
    segments = name.lower().split(".")
    joined = ".".join(segments)
    if part == "vit":
        return ".vision_model.encoder.layers." in f".{joined}."
    if part == "projector":
        # Limit this selector to the visual/VLM branch, avoiding state/action
        # projections elsewhere in SmolVLA.
        in_vlm = "vlm_with_expert.vlm." in joined
        projector_segments = {
            "connector",
            "projector",
            "multi_modal_projector",
            "multimodal_projector",
            "vision_projection",
            "visual_projection",
        }
        return in_vlm and any(segment in projector_segments for segment in segments)
    if part == "llm":
        return any(
            marker in joined
            for marker in (
                ".vlm_with_expert.vlm.model.text_model.",
                ".vlm_with_expert.vlm.model.language_model.",
            )
        )
    if part == "action":
        action_segments = {
            "lm_expert",
            "state_proj",
            "action_in_proj",
            "action_out_proj",
            "action_time_mlp_in",
            "action_time_mlp_out",
            "action_encoder",
            "action_decoder",
            "action_head",
        }
        return any(segment in action_segments for segment in segments)
    raise ValueError(f"Unsupported part {part!r}; choose from {PART_CHOICES}.")


def select_linear_layers(policy: nn.Module, parts: list[str]) -> list[tuple[str, nn.Linear, str]]:
    """Return selected modules with the part responsible for each selection."""
    parts = _normalize_parts(parts)
    selected: list[tuple[str, nn.Linear, str]] = []
    counts = {part: 0 for part in parts}
    for name, module in policy.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        matches = [part for part in parts if _module_matches_part(name, part)]
        if len(matches) > 1:
            raise RuntimeError(f"Linear layer {name!r} matched multiple parts: {matches}")
        if matches:
            selected.append((name, module, matches[0]))
            counts[matches[0]] += 1
    missing = [part for part, count in counts.items() if count == 0]
    if missing:
        raise RuntimeError(
            f"No Linear layers matched requested part(s) {missing}. "
            "Check the SmolVLA module names for this LeRobot version."
        )
    return selected


def _brevitas_weight_quantization(
    source: nn.Linear,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Use Brevitas to derive signed INT8 per-output-channel weights and scales."""
    try:
        import brevitas.nn as qnn
        from brevitas.quant import Int8WeightPerChannelFloat
    except ImportError as exc:
        raise RuntimeError("Install Brevitas 0.13.4 in the LeRobot environment.") from exc

    quant_linear = qnn.QuantLinear(
        source.in_features,
        source.out_features,
        bias=source.bias is not None,
        weight_quant=Int8WeightPerChannelFloat,
        input_quant=None,
        output_quant=None,
        bias_quant=None,
        weight_bit_width=8,
        return_quant_tensor=True,
        device=source.weight.device,
        dtype=source.weight.dtype,
    )
    with torch.no_grad():
        quant_linear.weight.copy_(source.weight)
        if source.bias is not None:
            quant_linear.bias.copy_(source.bias)
        qt = quant_linear.quant_weight()

    value = qt.value.detach().float()
    scale = qt.scale.detach().float()
    zero_point = qt.zero_point
    if zero_point is None:
        zero = torch.zeros_like(scale)
    else:
        zero = zero_point.detach().float()
    if torch.count_nonzero(zero).item() != 0:
        raise RuntimeError("This backend requires symmetric Brevitas INT8 weight quantization.")

    if scale.numel() == 1:
        scale = scale.expand(source.out_features, 1)
    else:
        scale = scale.reshape(source.out_features, -1)
        if scale.shape[1] != 1:
            raise RuntimeError(f"Expected per-output-channel scales, got {tuple(scale.shape)}")
    scales = scale[:, 0].contiguous()
    qweight = torch.round(value / scale).clamp(-128, 127).to(torch.int8).contiguous()
    reconstructed = qweight.float() * scales[:, None]
    original = source.weight.detach().float()
    delta = reconstructed - original
    report = {
        "weight_bit_width": 8,
        "source_dtype": str(source.weight.dtype),
        "stored_dtype": "torch.int8",
        "quantized_min": int(qweight.min().item()),
        "quantized_max": int(qweight.max().item()),
        "scale_min": float(scales.min().item()),
        "scale_max": float(scales.max().item()),
        "mae": float(delta.abs().mean().item()),
        "mse": float(delta.square().mean().item()),
        "max_abs_error": float(delta.abs().max().item()),
        "relative_l2_error": float(
            (torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(original).clamp_min(1e-12)).item()
        ),
        "relative_rmse": float(
            (delta.square().mean().sqrt() / original.square().mean().sqrt().clamp_min(1e-12)).item()
        ),
    }
    return qweight, scales, report


def _set_submodule(root: nn.Module, name: str, replacement: nn.Module) -> None:
    parent_name, _, child_name = name.rpartition(".")
    parent = root.get_submodule(parent_name) if parent_name else root
    setattr(parent, child_name, replacement)


def quantize_checkpoint(
    source_path: str,
    output_path: str,
    *,
    precision: str = "int8",
    target: str = "weights",
    parts: list[str] | None = None,
) -> Path:
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from safetensors.torch import save_file

    parts = parts or ["vit"]
    if precision.lower() != "int8":
        raise ValueError("Only --precision int8 is currently supported.")
    if target.lower() != "weights":
        raise ValueError("Only --target weights is currently supported.")
    parts = _normalize_parts(parts)

    source = Path(source_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"Source checkpoint not found: {source}")
    output.mkdir(parents=True, exist_ok=True)

    policy = SmolVLAPolicy.from_pretrained(str(source)).eval()
    selected = select_linear_layers(policy, parts)
    if not selected:
        raise RuntimeError(f"No Linear layers matched parts {parts}; refusing to save.")
    logger.info("Selected %d Linear layers for parts %s", len(selected), ", ".join(parts))
    for name, _, part in selected:
        logger.info("  [%s] %s", part, name)

    layer_specs: list[dict[str, Any]] = []
    report_rows: list[dict[str, Any]] = []
    replacements: dict[str, WeightOnlyInt8Linear] = {}
    for name, module, part in selected:
        qweight, scales, errors = _brevitas_weight_quantization(module)
        replacements[name] = WeightOnlyInt8Linear(
            module.in_features,
            module.out_features,
            qweight=qweight,
            scales=scales,
            bias=module.bias,
            compute_dtype=module.weight.dtype,
        )
        layer_specs.append(
            {
                "name": name,
                "part": part,
                "in_features": module.in_features,
                "out_features": module.out_features,
                "has_bias": module.bias is not None,
                "compute_dtype": str(module.weight.dtype),
            }
        )
        report_rows.append({"part": part, "layer": name, **errors})

    for name, replacement in replacements.items():
        _set_submodule(policy, name, replacement)

    # Fail closed if the replacement set escaped the requested subsystem(s).
    saved_layers = [
        name
        for name, module in policy.named_modules()
        if isinstance(module, WeightOnlyInt8Linear)
    ]
    if set(saved_layers) != {spec["name"] for spec in layer_specs}:
        raise RuntimeError("Quantized layer set changed unexpectedly; refusing to save.")

    policy.config.save_pretrained(str(output))
    metadata = {
        "format_version": 2,
        "quantizer": "Brevitas",
        "precision": precision.lower(),
        "target": target.lower(),
        "parts": parts,
        "weight_bits": 8,
        "weight_granularity": "symmetric per-output-channel",
        "activation_quantization": False,
        "activation_dtype_policy": "preserve input dtype",
        "kernel": "Triton INT8 weight-only; tilewise conversion to activation dtype",
        "source_checkpoint": str(source),
        "layer_count": len(layer_specs),
        "layers": layer_specs,
    }
    (output / "quantization.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with (output / "layer_error_report.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report_rows[0]))
        writer.writeheader()
        writer.writerows(report_rows)
    (output / "layer_error_report.json").write_text(
        json.dumps(report_rows, indent=2), encoding="utf-8"
    )

    state = {
        key: tensor.detach().cpu().contiguous().clone()
        for key, tensor in policy.state_dict().items()
    }
    save_file(state, str(output / "model.safetensors"))

    # Preserve processor artifacts recursively. In particular, processor
    # pipelines can reference tokenizer files in a subdirectory; copying only
    # top-level files leaves a checkpoint that loads the model but fails when
    # LeRobot resolves artifacts such as ``tokenizer`` during evaluation.
    excluded_suffixes = (".bin", ".pt", ".pth")
    for item in source.rglob("*"):
        relative = item.relative_to(source)
        # Processor pipeline state is commonly stored as safetensors too
        # (for example, policy_preprocessor_step_*_normalizer_processor.safetensors).
        # Keep those artifacts; exclude only actual model weight files.
        model_weight_file = item.name in {
            "model.safetensors",
            "adapter_model.safetensors",
            "pytorch_model.safetensors",
        } or (
            item.name.startswith("model-") and item.suffix.lower() == ".safetensors"
        ) or (
            item.name.startswith("pytorch_model-") and item.suffix.lower() == ".safetensors"
        )
        if (
            relative.as_posix() == "config.json"
            or item.suffix.lower() in excluded_suffixes
            or model_weight_file
        ):
            continue
        destination = output / relative
        if item.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
        elif item.is_file():
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                shutil.copy2(item, destination)

    logger.info("Saved %d INT8 weight-only layers to %s", len(layer_specs), output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Fine-tuned SmolVLA checkpoint directory")
    parser.add_argument("--output", required=True, help="Output directory for standalone quantized model")
    parser.add_argument("--precision", choices=("int8",), default="int8")
    parser.add_argument("--target", choices=("weights",), default="weights")
    parser.add_argument(
        "--part", action="append", choices=PART_CLI_CHOICES, required=True,
        help="SmolVLA module group to quantize; use 'all' for all supported groups.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    quantize_checkpoint(args.source, args.output, precision=args.precision, target=args.target, parts=args.part)


if __name__ == "__main__":
    main()
