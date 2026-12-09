# Change log

- 2026-11-12 12:27:19 +03:30 — feat: Add evaluation defaults, monitoring toggle, per-task allocator peaks, and `--part all`.
  - Before: The combined command required repeatedly supplying the source checkpoint and common LIBERO options; monitoring always started; task memory rows reported NVML process/device totals that commonly looked identical for every task; quantization accepted only named groups.
  - Changed to: Default the source to the supplied 200k checkpoint and evaluation to LIBERO spatial, batch size 2, 50 episodes, 10 action steps, the supplied camera rename map, one empty camera, seed 1000, and initial states enabled. Add `--monitor-gpu true|false` (default false), compute PyTorch allocated/reserved peaks around each sequential task, and allow `--part all` to cover ViT, projector, LLM, and action selectors.
  - How: Inject only omitted evaluation defaults so explicit CLI values win; strip the monitoring flag before LeRobot parses its arguments; reset/read PyTorch CUDA allocator peak counters at task boundaries only when task execution is sequential and use PyTorch's active CUDA ordinal to tolerate `CUDA_VISIBLE_DEVICES` remapping; keep NVML process/device values labeled as process/device scope; expand `all` into the four supported part selectors. Update README usage and metric semantics. Source review was performed; Python is not installed in this workspace, so CLI/syntax execution and GPU evaluation could not be run.

- 2026-11-09 13:11:39 +03:30 — docs: Reorder changelog newest-first.
  - Before: New changes appeared after older entries.
  - Changed to: The latest change now appears at the top.
  - How: Reordered entries by timestamp, descending.

- 2026-11-09 13:09:55 +03:30 — docs: Expand changelog entries with before/after behavior and fix implementation details.
  - Before: Entries named changes but did not consistently explain the problem, resulting behavior, or fix mechanism.
  - Changed to: Add `Before`, `Changed to`, and `How` descriptions to each historical entry.

- 2026-11-09, time not recorded — change: Remove GPU power metrics.
  - Before: Reports included whole-device power, which could not be attributed to this process on a shared GPU.
  - Changed to: Keep only memory and elapsed-time metrics.
  - How: Remove NVML power queries and power fields from raw samples, per-task rows, aggregate summaries, and metadata.

- 2026-11-09, time not recorded — feat: Report per-task process-memory deltas.
  - Before: Process memory included model allocations that remain resident across tasks, so per-task totals were often identical.
  - Changed to: Add peak and average process-memory change relative to a pre-task sample, while retaining full process-memory totals.
  - How: Capture the latest process-memory reading as each task's baseline and compute deltas for samples during that task.

- 2026-11-09, time not recorded — perf: Reduce monitoring overhead at task boundaries.
  - Before: A synchronous NVML sample ran at the end of every task, and background sampling defaulted to every 0.2 seconds.
  - Changed to: Remove synchronous boundary samples and set the default background sampling interval to 1 second.
  - How: Keep task-start/end bookkeeping local and collect NVML readings only on the sampler thread.

- 2026-11-09, time not recorded — fix: Attribute metrics to the correct LIBERO suite and task.
  - Before: Multi-suite output used the entire comma-separated suite list as one suite label and named tasks only by global order.
  - Changed to: Label each row with its actual suite and task ID.
  - How: Wrap LeRobot's per-task runner, which receives `task_group` and `task_id`, with compatibility fallback to older per-task entry points.

- 2026-11-09, time not recorded — fix: Handle pynvml builds without `NVML_VALUE_NOT_AVAILABLE`.
  - Before: Process-memory sampling crashed the monitoring thread when that constant was absent from the installed pynvml module.
  - Changed to: Skip unavailable or invalid memory values without relying on the constant.
  - How: Look up the constant optionally, reject `None`, negative, or nonnumeric readings, and log telemetry exceptions so they do not stop evaluation.

- 2026-11-09, time not recorded — feat: Add per-task NVML memory and time monitoring.
  - Before: Evaluation had no per-task GPU memory and elapsed-time reports.
  - Changed to: Save process memory, whole-device memory, task-relative process-memory change, and task duration under `<policy.path>/gpu_metrics/`.
  - How: Sample NVML memory in a background thread and wrap LeRobot's per-task evaluation entry point; use PyTorch allocated memory if NVML process accounting is unavailable.

- 2026-11-09, time not recorded — fix: Support SmolVLA attention's linear-weight dtype inspection.
  - Before: Attention code accessing `q_proj.weight.dtype` raised `AttributeError` because the custom INT8 layer stores `qweight` instead of a normal floating-point `weight` parameter.
  - Changed to: Expose a metadata-only `weight` view for dtype inspection while keeping actual weights stored as INT8.
  - How: Provide the compatibility view without adding full-precision weight values to the state dict or inference path.

- 2026-11-09, time not recorded — fix: Copy processor and tokenizer artifacts with quantized checkpoints.
  - Before: Evaluation failed when tokenizer files or normalizer state files were missing beside the processor configuration.
  - Changed to: Preserve the tokenizer folder and processor state artifacts in the quantized output directory.
  - How: Copy checkpoint artifacts recursively while excluding original model weight files.

- 2026-11-09, time not recorded — feat: Add quantized inference and LIBERO evaluation.
  - Before: Evaluation expected ordinary linear layers and could not load the saved INT8 weights directly.
  - Changed to: Rebuild selected linears as the custom INT8 weight-only layer and evaluate that saved quantized checkpoint through LeRobot.
  - How: The Triton kernel reads INT8 weight tiles, applies scales in the kernel, and performs the dot product using the activation dtype; it does not restore selected weights to source precision.

- 2026-11-09, time not recorded — feat: Add standalone Brevitas INT8 quantization.
  - Before: No independent utility existed here for quantizing selected SmolVLA components.
  - Changed to: Support INT8 weight-only quantization for `vit`, `projector`, `llm`, and `action` linear layers.
  - How: Use Brevitas symmetric per-output-channel quantization, retain activation dtype, save quantized weights/scales and layer error reports, and leave the source checkpoint unchanged.
