"""Parallel bridge throughput and lightweight host utilization measurement."""

from __future__ import annotations

import json
import statistics
import subprocess
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from .protocol import ACTION_NVECS, action_label
from .tasks import BENCHMARK_TASK, Task
from .vec import make_vec_env


class SystemSampler:
    def __init__(self, pid_file: Path | None = None) -> None:
        self.pid_file = pid_file
        self.samples: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._processes: dict[int, psutil.Process] = {}

    def __enter__(self) -> SystemSampler:
        self._thread = threading.Thread(target=self._run, daemon=True, name="celesteRL utilization sampler")
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)

    def _cluster_processes(self) -> list[psutil.Process]:
        if self.pid_file is None or not self.pid_file.exists():
            return []
        live_pids: set[int] = set()
        for raw in self.pid_file.read_text(encoding="utf-8").splitlines():
            try:
                root = psutil.Process(int(raw))
                live_pids.add(root.pid)
                for child in root.children(recursive=True):
                    live_pids.add(child.pid)
            except (ValueError, psutil.Error):
                continue
        for pid in live_pids:
            if pid not in self._processes:
                try:
                    process = psutil.Process(pid)
                    process.cpu_percent(None)  # prime the per-process delta counter
                    self._processes[pid] = process
                except psutil.Error:
                    pass
        self._processes = {
            pid: process for pid, process in self._processes.items()
            if pid in live_pids and process.is_running()
        }
        return list(self._processes.values())

    @staticmethod
    def _gpu_sample() -> tuple[float, float]:
        try:
            result = subprocess.run(
                ["rocm-smi", "--showuse", "--showpower", "--json"],
                check=True,
                capture_output=True,
                text=True,
                timeout=2,
            )
            card = next(iter(json.loads(result.stdout).values()))
            use = float(card.get("GPU use (%)", 0))
            power_value = next((value for key, value in card.items() if "Power" in key), "0")
            power = float(str(power_value).split()[0])
            return use, power
        except (OSError, subprocess.SubprocessError, ValueError, json.JSONDecodeError, StopIteration):
            return 0.0, 0.0

    def _run(self) -> None:
        # psutil CPU percentages are deltas and their baseline is thread-local.
        psutil.cpu_percent(None)
        self._cluster_processes()
        while not self._stop.wait(1.0):
            processes = self._cluster_processes()
            cluster_cpu = cluster_rss = 0.0
            for process in processes:
                try:
                    cluster_cpu += process.cpu_percent(None)
                    cluster_rss += process.memory_info().rss
                except psutil.Error:
                    pass
            gpu_use, gpu_power = self._gpu_sample()
            self.samples.append({
                "system_cpu_percent": psutil.cpu_percent(None),
                "cluster_cpu_percent": cluster_cpu,
                "cluster_rss_bytes": cluster_rss,
                "gpu_use_percent": gpu_use,
                "gpu_power_watts": gpu_power,
            })

    def summary(self) -> dict[str, float]:
        if not self.samples:
            return {}
        result: dict[str, float] = {}
        for key in self.samples[0]:
            values = [sample[key] for sample in self.samples]
            result[f"{key}_mean"] = float(statistics.fmean(values))
            result[f"{key}_max"] = float(max(values))
        result["samples"] = len(self.samples)
        return result


def collection_benchmark(
    endpoints: list[str],
    warmup_decisions: int = 512,
    measured_decisions: int = 4_096,
    seed: int = 0,
    pid_file: Path | None = None,
    tasks: tuple[Task, ...] = (BENCHMARK_TASK,),
) -> dict[str, Any]:
    instances = len(endpoints)
    if warmup_decisions % instances or measured_decisions % instances:
        raise ValueError("collection decision counts must be divisible by the instance count")
    env = make_vec_env(endpoints, tasks=tasks)
    rng = np.random.default_rng(seed)
    actions: Counter[str] = Counter()
    successes = deaths = game_frames = 0
    latencies: list[float] = []
    try:
        env.reset()
        for _ in range(warmup_decisions // instances):
            env.step(np.column_stack([rng.integers(n, size=instances) for n in ACTION_NVECS]))
        with SystemSampler(pid_file) as sampler:
            started = time.monotonic()
            for _ in range(measured_decisions // instances):
                action_batch = np.column_stack([rng.integers(n, size=instances) for n in ACTION_NVECS])
                step_started = time.monotonic()
                _, _, _, infos = env.step(action_batch)
                latencies.append(time.monotonic() - step_started)
                for action, info in zip(action_batch, infos, strict=True):
                    actions[action_label(action)] += 1
                    game_frames += int(info.get("action_repeat", 0)) + int(info.get("settle_frames", 0))
                    successes += int(info.get("event") == "success")
                    deaths += int(info.get("event") == "death")
            elapsed = time.monotonic() - started
        ordered = np.asarray(latencies)
        return {
            "instances": instances,
            "warmup_decisions": warmup_decisions,
            "measured_decisions": measured_decisions,
            "seconds": elapsed,
            "decisions_per_second": measured_decisions / elapsed,
            "per_instance_decisions_per_second": measured_decisions / elapsed / instances,
            "vector_step_latency_ms_p50": float(np.percentile(ordered, 50) * 1_000),
            "vector_step_latency_ms_p95": float(np.percentile(ordered, 95) * 1_000),
            "game_frames": game_frames,
            "successes": successes,
            "deaths": deaths,
            "action_counts": dict(actions),
            "utilization": sampler.summary(),
        }
    finally:
        env.close()
