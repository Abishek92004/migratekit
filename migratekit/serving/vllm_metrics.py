"""Reads a vLLM server's Prometheus /metrics: KV-cache usage, prefix-cache hits, queue.

KV usage is ShadowCompact's memory-pressure signal. Metric names changed across
vLLM versions, so several spellings are accepted; check them on the first GPU run
(curl <server>/metrics | grep -E "cache|requests").
"""
from __future__ import annotations

import json
import re
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

KV_USAGE = ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc")
PREFIX_QUERIES = ("vllm:prefix_cache_queries_total", "vllm:prefix_cache_queries")
PREFIX_HITS = ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits")
RUNNING = ("vllm:num_requests_running",)
WAITING = ("vllm:num_requests_waiting",)
PREEMPTIONS = ("vllm:num_preemptions_total", "vllm:num_preemptions")

_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+(\S+)")


def parse_prometheus(text: str) -> dict[str, float]:
    """Metric name -> value, summed over label sets (one series per model/engine)."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if not m:
            continue
        try:
            value = float(m.group(3))
        except ValueError:
            continue
        out[m.group(1)] = out.get(m.group(1), 0.0) + value
    return out


def _pick(metrics: dict[str, float], names: tuple[str, ...]) -> float | None:
    for n in names:
        if n in metrics:
            return metrics[n]
    return None


@dataclass
class ServerSample:
    ts: float
    kv_usage: float | None          # 0..1 fraction of KV blocks in use
    running: float | None
    waiting: float | None
    prefix_queries: float | None    # counters: tokens queried / hit since start
    prefix_hits: float | None
    preemptions: float | None


def sample_from_metrics(metrics: dict[str, float], ts: float | None = None) -> ServerSample:
    return ServerSample(
        ts=time.time() if ts is None else ts,
        kv_usage=_pick(metrics, KV_USAGE),
        running=_pick(metrics, RUNNING),
        waiting=_pick(metrics, WAITING),
        prefix_queries=_pick(metrics, PREFIX_QUERIES),
        prefix_hits=_pick(metrics, PREFIX_HITS),
        preemptions=_pick(metrics, PREEMPTIONS),
    )


def metrics_url(base_url: str) -> str:
    """http://host:8000/v1 -> http://host:8000/metrics"""
    root = base_url.rstrip("/")
    root = root[:-3] if root.endswith("/v1") else root
    return root + "/metrics"


def read_sample(base_url: str, timeout_s: float = 5.0) -> ServerSample:
    with urllib.request.urlopen(metrics_url(base_url), timeout=timeout_s) as r:
        return sample_from_metrics(parse_prometheus(r.read().decode("utf-8", "replace")))


class MetricsPoller:
    """Samples /metrics in a background thread; keeps the latest value and,
    optionally, writes every sample to a JSONL file."""

    def __init__(self, base_url: str, interval_s: float = 0.5, out_path: str | Path | None = None):
        self.base_url = base_url
        self.interval_s = interval_s
        self.out_path = Path(out_path) if out_path else None
        self.latest: ServerSample | None = None
        self.errors = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def kv_pressure(self) -> float | None:
        """For AgentLoop(pressure_fn=...): the latest KV usage, or None if unknown."""
        return self.latest.kv_usage if self.latest else None

    def _run(self) -> None:
        f = self.out_path.open("a", encoding="utf-8") if self.out_path else None
        try:
            while not self._stop.is_set():
                try:
                    self.latest = read_sample(self.base_url)
                    if f:
                        f.write(json.dumps(asdict(self.latest)) + "\n")
                        f.flush()
                except Exception:  # noqa: BLE001 - a missed sample is not fatal
                    self.errors += 1
                self._stop.wait(self.interval_s)
        finally:
            if f:
                f.close()

    def start(self) -> "MetricsPoller":
        if self.out_path:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._run, daemon=True, name="vllm-metrics")
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def __enter__(self) -> "MetricsPoller":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
