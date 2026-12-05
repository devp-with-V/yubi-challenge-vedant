"""Small inference benchmark without external profilers."""

import time
import tracemalloc

import numpy as np


def benchmark(predict, frame, repeats: int = 50) -> dict[str, float]:
    """Measure single-row and batch latency, throughput, and Python peak memory."""
    single: list[float] = []
    tracemalloc.start()
    for _ in range(repeats):
        start = time.perf_counter_ns()
        predict(frame.iloc[:1])
        single.append((time.perf_counter_ns() - start) / 1e6)
    start = time.perf_counter_ns()
    predict(frame)
    batch_seconds = (time.perf_counter_ns() - start) / 1e9
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "p50_ms": float(np.percentile(single, 50)),
        "p95_ms": float(np.percentile(single, 95)),
        "p99_ms": float(np.percentile(single, 99)),
        "single_throughput_per_s": float(repeats / (sum(single) / 1e3)),
        "batch_throughput_per_s": float(len(frame) / batch_seconds),
        "peak_memory_mb": peak / 1024**2,
    }
