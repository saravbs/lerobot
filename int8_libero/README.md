# Standalone SmolVLA INT8 weight-only quantization and LIBERO evaluation

This package is independent of `lerobot_edge/`. It uses Brevitas to quantize
selected SmolVLA `nn.Linear` weights to signed INT8 with symmetric
per-output-channel scales. Activations retain their incoming dtype. The
original fine-tuned checkpoint is read but not modified.

## Supported options

The first version intentionally supports only:

- `--precision int8`
- `--target weights`
- `--part vit`, `projector`, `llm`, `action`, or `all`

Repeat `--part` to select multiple groups in one pass. Each matched layer and
its part are printed and written to `quantization.json`; ambiguous matches or
empty selections stop before saving. `--part all` expands to all four supported
groups.

The selectors are scoped to SmolVLA module names:

- `vit`: vision encoder transformer layers.
- `projector`: visual connector/projector layers under the VLM branch.
- `llm`: language-model transformer linears (`text_model` or `language_model`).
- `action`: action expert and named state/action projection/head linears.

Layer names vary by LeRobot/Transformers model version. Always review the
printed selection and `quantization.json` before evaluation. The selector
fails closed for a requested part with no matching linear layers.
The selectors follow the standard SmolVLA layout, but they have not been run
against your server checkpoint; confirm the printed module list for each
requested part before relying on its results.

## Runtime and hardware behavior

The custom Triton layer stores each selected weight as INT8 plus scales. It
loads INT8 tiles, applies scales within the kernel, and performs the dot
product in the incoming activation dtype. It does not create a full-size
dequantized weight matrix or model, and it does not restore selected weights
to their source precision. This is weight-only execution, not pure integer
INT8-by-INT8 GEMM; activations are deliberately not quantized. Brevitas
provides quantization and Triton provides the inference kernel. TorchAO is not
used.

For compatibility with SmolVLA attention code that inspects
`q_proj.weight.dtype`, the INT8 module exposes a metadata-only `weight` view on
PyTorch's `meta` device. It contains no values and is not part of the state
dict; the real stored weights remain the INT8 `qweight` buffers.

The runtime requires CUDA and Triton and has no full-precision fallback for
selected layers.

## Install

Use the same Python environment as LeRobot and LIBERO:

```bash
python -m pip install -r int8_libero/requirements.txt
```

## Quantize only

```bash
PYTHONPATH=. python -m int8_libero.quantize \
  --source outputs/train/smolvla_libero_200k/checkpoints/last/pretrained_model \
  --output outputs/quantized/smolvla_libero_200k_int8 \
  --precision int8 \
  --target weights \
  --part vit
```

Choose a different part with `--part projector`, `--part llm`, or
`--part action`, or use `--part all`. To quantize multiple parts, repeat the
flag, for example `--part vit --part projector`.

## Quantize and then evaluate

The combined runner uses the defaults below when the matching options are
omitted. `--source` defaults to
`outputs/train/200k-test/smolvla_200k_lr64/checkpoints/last/pretrained_model`, and the
evaluation defaults are LIBERO spatial, batch size 2, 50 episodes, 10 action
steps, the camera rename map, one empty camera, seed 1000, and initial states
enabled. Any evaluation option you provide overrides its default. `--output`
and `--part` are still required; precision and target default to INT8 weights.

```bash
PYTHONPATH=. python -m int8_libero.quantize_eval \
  --output outputs/quantized/smolvla_libero_200k_vit_int8 \
  --part vit \
  --monitor-gpu true
```

Set `--monitor-gpu false` to disable monitoring (the default). You may still
pass `--source` and any evaluation options to override their defaults. Use
`--part all` to quantize all supported ViT, projector, LLM, and action linear
layers.

LeRobot retains its normal environment setup, processor pipeline, rollout,
episode accounting, and success reporting. Policy construction rebuilds each
selected INT8 module before strict state loading. The runner does not convert
selected model weights to their original precision.

## GPU monitoring during evaluation

Monitoring is disabled by default. Enable it with `--monitor-gpu true`; it
samples NVIDIA telemetry through NVML every 1.0 second by default and measures
task elapsed time without changing model or quantization computations. NVML
process memory is process-wide and device memory is whole-GPU memory, so these
columns can repeat for every task and should not be interpreted as task-only
memory. For sequential task evaluation, each task also records PyTorch
allocator memory before the task and its peak allocated/reserved memory during
the task. Peak increase above task-start allocation gives task-specific
allocator usage. PyTorch peak counters are process-global, so this exact
per-task allocator measurement is marked unavailable when tasks run in
parallel. Sampling is read-only and makes no GPU workload or clock/power-setting
changes.

Reports are written inside the evaluated checkpoint at
`<policy.path>/gpu_metrics/run_<timestamp>/`:

- `gpu_metrics.csv`: one row per suite/task ID, with duration, process/device
  memory context, and PyTorch allocated/reserved start, peak, and peak increase
  when sequential allocator tracking is available.
- `gpu_metrics.json`: per-task rows plus per-suite and overall summaries and
  measurement-scope metadata.
- `gpu_samples.csv`: timestamped raw samples for each task.

Set `INT8_LIBERO_GPU_INDEX` to the NVML GPU index (default `0`) or
`INT8_LIBERO_MONITOR_INTERVAL_S` to change the sampling interval. Suite and task
labels come from LeRobot's per-task runner. NVML polling runs in a background
thread; task boundaries do not trigger synchronous NVML reads.

To evaluate an already quantized checkpoint without quantizing again:

```bash
PYTHONPATH=. python -m int8_libero.evaluate \
  --policy.path=outputs/quantized/smolvla_libero_200k_vit_int8 \
  --env.type=libero \
  --env.task=libero_spatial \
  --eval.batch_size=2 \
  --eval.n_episodes=50 \
  --policy.n_action_steps=10 \
  --monitor-gpu true
```

## Output files

- `model.safetensors`: non-selected model state plus selected INT8 `qweight`,
  per-output-channel scales, and original biases.
- `quantization.json`: quantizer, precision, target, selected parts, layer
  names/shapes, activation policy, and backend metadata.
- `layer_error_report.csv` and `.json`: per-layer source dtype, stored dtype,
  quantized range, and MAE, MSE, maximum absolute error, relative L2 error,
  and relative RMSE against the source weight values.
- `config.json` and the source checkpoint's processor, tokenizer, and normalizer
  artifacts, copied recursively. Model weight files are excluded from this
  artifact copy.

The error report measures weight reconstruction error. LIBERO success rate
measures task-level behavior; both are needed to assess the quantization
effect.
