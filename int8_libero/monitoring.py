"""Read-only NVIDIA GPU telemetry collected during individual LIBERO tasks."""

from __future__ import annotations

import csv
import json
import logging
import os
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pynvml

logger = logging.getLogger(__name__)


class NvmlTaskMonitor:
    """Sample process/device GPU memory and elapsed time for each LIBERO task."""

    def __init__(self, device_index: int = 0, interval_s: float = 1.0, output_dir: str | Path | None = None):
        if interval_s <= 0:
            raise ValueError("Monitoring interval must be positive")
        pynvml.nvmlInit()
        self.device_index = device_index
        self.interval_s = interval_s
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        self.pid = os.getpid()
        root = Path(output_dir or "outputs/gpu_monitoring")
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = root / f"run_{run_id}"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._active: dict[int, dict[str, Any]] = {}
        self._samples: list[dict[str, Any]] = []
        self._closed = False
        self._task_allocator_tracking = True
        self._gpu_name = pynvml.nvmlDeviceGetName(self.handle)
        if isinstance(self._gpu_name, bytes):
            self._gpu_name = self._gpu_name.decode(errors="replace")
        logger.info(
            "GPU memory monitoring enabled: GPU %d (%s), NVML read-only sampling every %.3fs",
            device_index,
            self._gpu_name,
            interval_s,
        )

    @staticmethod
    def _running_processes(query: Any) -> list[Any]:
        try:
            return query()
        except (pynvml.NVMLError, AttributeError):
            return []

    def _process_memory_mib(self) -> float | None:
        entries = self._running_processes(lambda: pynvml.nvmlDeviceGetComputeRunningProcesses(self.handle))
        unavailable = getattr(pynvml, "NVML_VALUE_NOT_AVAILABLE", object())
        values = []
        for process in entries:
            if process.pid != self.pid:
                continue
            value = getattr(process, "usedGpuMemory", None)
            # Some pynvml builds omit NVML_VALUE_NOT_AVAILABLE; unavailable
            # readings can also appear as None or a negative sentinel.
            if value is None or value == unavailable:
                continue
            try:
                value = int(value)
            except (TypeError, ValueError, OverflowError):
                continue
            if value >= 0:
                values.append(value)
        if values:
            return max(values) / (1024 * 1024)
        # NVML process accounting can be unavailable on some driver configurations.
        try:
            import torch

            if torch.cuda.is_available():
                # NVML indices are physical-device IDs; PyTorch ordinals can be
                # remapped by CUDA_VISIBLE_DEVICES. Use the active PyTorch device.
                return torch.cuda.memory_allocated(torch.cuda.current_device()) / (1024 * 1024)
        except (ImportError, RuntimeError):
            pass
        return None

    def _sample(self) -> dict[str, Any]:
        memory = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "process_memory_mib": self._process_memory_mib(),
            "device_memory_used_mib": memory.used / (1024 * 1024),
        }

    def _sampling_loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                sample = self._sample()
                with self._lock:
                    # Multiple task workers may be active when LeRobot is configured
                    # with max_parallel_tasks > 1. The readings are process/device
                    # totals and are therefore shared across all simultaneously
                    # active task rows.
                    for context in self._active.values():
                        sample_for_task = dict(sample)
                        sample_for_task.update(context)
                        self._samples.append(sample_for_task)
            except Exception as exc:  # telemetry must not terminate the evaluation thread
                logger.warning("NVML sampling failed; continuing evaluation: %s", exc)

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._sampling_loop, name="libero-nvml-monitor", daemon=True)
            self._thread.start()

    def set_task_allocator_tracking(self, enabled: bool) -> None:
        """Enable exact task peaks only when evaluation does not run tasks concurrently."""
        self._task_allocator_tracking = enabled

    def _cuda_allocator_snapshot(self, *, reset_peak: bool) -> dict[str, float] | None:
        try:
            import torch

            if not torch.cuda.is_available():
                return None
            # CUDA_VISIBLE_DEVICES can remap the physical NVML index to a
            # different PyTorch ordinal, commonly cuda:0 on a shared server.
            device = torch.cuda.current_device()
            allocated_start = torch.cuda.memory_allocated(device) / (1024 * 1024)
            reserved_start = torch.cuda.memory_reserved(device) / (1024 * 1024)
            if reset_peak:
                # PyTorch's peak counters are process-global. We only reset them
                # around a task when LeRobot is configured for sequential tasks.
                torch.cuda.reset_peak_memory_stats(device)
            return {
                "torch_allocated_start_mib": allocated_start,
                "torch_reserved_start_mib": reserved_start,
            }
        except Exception as exc:
            logger.warning("Could not read PyTorch CUDA allocator stats: %s", exc)
            return None

    def _cuda_allocator_peaks(self) -> dict[str, float] | None:
        try:
            import torch

            if not torch.cuda.is_available():
                return None
            device = torch.cuda.current_device()
            return {
                "torch_allocated_peak_mib": torch.cuda.max_memory_allocated(device) / (1024 * 1024),
                "torch_reserved_peak_mib": torch.cuda.max_memory_reserved(device) / (1024 * 1024),
            }
        except Exception as exc:
            logger.warning("Could not read PyTorch CUDA peak stats: %s", exc)
            return None

    def run_task(self, suite: str, task: str, function: Any, *args: Any, **kwargs: Any) -> Any:
        key = f"{suite}/{task}"
        thread_id = threading.get_ident()
        track_allocator = self._task_allocator_tracking
        allocator_start = self._cuda_allocator_snapshot(reset_peak=True) if track_allocator else None
        with self._lock:
            self._active[thread_id] = {
                "suite": suite,
                "task": task,
                "task_key": key,
            }
        started = time.monotonic()
        try:
            return function(*args, **kwargs)
        finally:
            elapsed = time.monotonic() - started
            allocator_peaks = self._cuda_allocator_peaks() if track_allocator else None
            task_memory = {**(allocator_start or {}), **(allocator_peaks or {})}
            if allocator_start and allocator_peaks:
                task_memory["torch_allocated_peak_increase_mib"] = max(
                    0.0,
                    allocator_peaks["torch_allocated_peak_mib"] - allocator_start["torch_allocated_start_mib"],
                )
                task_memory["torch_reserved_peak_increase_mib"] = max(
                    0.0,
                    allocator_peaks["torch_reserved_peak_mib"] - allocator_start["torch_reserved_start_mib"],
                )
            with self._lock:
                self._active.pop(thread_id, None)
                self._samples.append({
                    "suite": suite,
                    "task": task,
                    "task_key": key,
                    "duration_s": elapsed,
                    "task_memory_method": "pytorch_allocator_peak" if track_allocator else "unavailable_parallel_tasks",
                    **task_memory,
                    "marker": "task_end",
                })

    def _summarize(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        endings: dict[str, dict[str, Any]] = {}
        for sample in self._samples:
            if sample.get("marker") == "task_end":
                endings[sample["task_key"]] = sample
            else:
                grouped[sample["task_key"]].append(sample)
        tasks: list[dict[str, Any]] = []
        for key in dict.fromkeys([*grouped, *endings]):
            samples = grouped.get(key, [])
            end = endings.get(key, {})
            mem = [s["process_memory_mib"] for s in samples if s.get("process_memory_mib") is not None]
            device_mem = [s["device_memory_used_mib"] for s in samples if s.get("device_memory_used_mib") is not None]
            task_memory_method = end.get("task_memory_method", "unavailable")
            start_fields = (
                "torch_allocated_start_mib",
                "torch_reserved_start_mib",
            )
            peak_fields = (
                "torch_allocated_peak_mib",
                "torch_reserved_peak_mib",
                "torch_allocated_peak_increase_mib",
                "torch_reserved_peak_increase_mib",
            )
            tasks.append({
                "suite": end.get("suite", samples[0]["suite"] if samples else "unknown"),
                "task": end.get("task", samples[0]["task"] if samples else "unknown"),
                "task_key": key,
                "duration_s": end.get("duration_s"),
                "sample_count": len(samples),
                "task_memory_method": task_memory_method,
                "process_memory_peak_mib": max(mem) if mem else None,
                "process_memory_average_mib": sum(mem) / len(mem) if mem else None,
                "device_memory_peak_mib": max(device_mem) if device_mem else None,
                "device_memory_average_mib": sum(device_mem) / len(device_mem) if device_mem else None,
                **{field: end.get(field) for field in (*start_fields, *peak_fields)},
            })
        by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in tasks:
            by_suite[row["suite"]].append(row)

        def aggregate(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
            def mean(field: str) -> float | None:
                values = [r[field] for r in rows if r.get(field) is not None]
                return sum(values) / len(values) if values else None

            return {
                "suite": label, "task_count": len(rows),
                "duration_total_s": sum(r["duration_s"] for r in rows if r.get("duration_s") is not None),
                "duration_average_s": mean("duration_s"),
                "process_memory_peak_mib": max((r["process_memory_peak_mib"] for r in rows if r.get("process_memory_peak_mib") is not None), default=None),
                "process_memory_average_mib": mean("process_memory_average_mib"),
                "device_memory_peak_mib": max((r["device_memory_peak_mib"] for r in rows if r.get("device_memory_peak_mib") is not None), default=None),
                "device_memory_average_mib": mean("device_memory_average_mib"),
                "torch_allocated_peak_mib": max((r["torch_allocated_peak_mib"] for r in rows if r.get("torch_allocated_peak_mib") is not None), default=None),
                "torch_allocated_peak_increase_mib": max((r["torch_allocated_peak_increase_mib"] for r in rows if r.get("torch_allocated_peak_increase_mib") is not None), default=None),
                "torch_reserved_peak_mib": max((r["torch_reserved_peak_mib"] for r in rows if r.get("torch_reserved_peak_mib") is not None), default=None),
                "torch_reserved_peak_increase_mib": max((r["torch_reserved_peak_increase_mib"] for r in rows if r.get("torch_reserved_peak_increase_mib") is not None), default=None),
            }

        summaries = [aggregate(rows, suite) for suite, rows in sorted(by_suite.items())]
        overall = aggregate(tasks, "overall")
        return tasks, {"suites": summaries, "overall": overall}

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval_s * 3))
        tasks, summary = self._summarize()
        metadata = {
            "tool": "NVIDIA Management Library (NVML)",
            "device_index": self.device_index,
            "device_name": self._gpu_name,
            "sampling_interval_s": self.interval_s,
            "memory_scope": "NVML process/device samples plus PyTorch per-task peak allocated/reserved memory; allocator peak isolation requires sequential task evaluation",
            "tasks": tasks,
            **summary,
        }
        (self.output_dir / "gpu_metrics.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        columns = [
            "suite", "task", "task_key", "duration_s", "sample_count", "task_memory_method",
            "process_memory_peak_mib", "process_memory_average_mib",
            "device_memory_peak_mib", "device_memory_average_mib",
            "torch_allocated_start_mib", "torch_allocated_peak_mib", "torch_allocated_peak_increase_mib",
            "torch_reserved_start_mib", "torch_reserved_peak_mib", "torch_reserved_peak_increase_mib",
        ]
        with (self.output_dir / "gpu_metrics.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(tasks)
        with (self.output_dir / "gpu_samples.csv").open("w", newline="", encoding="utf-8") as file:
            columns = ["timestamp_utc", "suite", "task", "task_key", "process_memory_mib", "device_memory_used_mib", "duration_s", "marker"]
            writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self._samples)
        pynvml.nvmlShutdown()
        logger.info("GPU monitoring reports saved to %s", self.output_dir)
