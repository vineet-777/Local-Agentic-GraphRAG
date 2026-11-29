"""System hardware, Windows WDDM GPU counter, and storage profiler."""

from __future__ import annotations

import csv
import io
import json
import os
import platform
import subprocess
import threading
import time
from pathlib import Path

import psutil


def _run_powershell_json(command: str, timeout: int = 8):
    """Best-effort PowerShell CIM query returning parsed JSON or None."""
    if os.name != "nt":
        return None
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", command],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout)
    except Exception:
        return None
    return None


def sample_windows_gpu_counters(include_utilization: bool = True, timeout: int = 8) -> dict | None:
    """
    Sample Windows WDDM GPU Adapter Memory and optional GPU Engine utilization via typeperf.
    Returns None gracefully if unavailable or non-Windows.
    """
    if os.name != "nt":
        return None

    counters = [
        r"\GPU Adapter Memory(*)\Dedicated Usage",
        r"\GPU Adapter Memory(*)\Shared Usage",
    ]
    if include_utilization:
        counters.append(r"\GPU Engine(*)\Utilization Percentage")

    try:
        proc = subprocess.run(
            ["typeperf", *counters, "-sc", "1"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except Exception:
        return None

    if proc.returncode != 0 or not proc.stdout:
        return None

    csv_lines = [
        line for line in proc.stdout.splitlines() if line.strip().startswith('"')
    ]
    if len(csv_lines) < 2:
        return None

    try:
        reader = csv.reader(io.StringIO("\n".join(csv_lines[:2])))
        headers = next(reader)
        values = next(reader)
    except Exception:
        return None

    dedicated_by_luid: dict[str, float] = {}
    shared_by_luid: dict[str, float] = {}
    util_by_luid_eng: dict[tuple[str, str], float] = {}

    for col, raw_val in zip(headers[1:], values[1:], strict=False):
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            continue

        lower_col = col.lower()
        luid_key = "default"
        if "luid_" in lower_col:
            start = lower_col.index("luid_")
            end = lower_col.find("_eng_", start)
            if end == -1:
                end = lower_col.find(")", start)
            luid_key = lower_col[start:end] if end != -1 else lower_col[start:]

        if r"\dedicated usage" in lower_col:
            dedicated_by_luid[luid_key] = val / (1024.0 * 1024.0)
        elif r"\shared usage" in lower_col:
            shared_by_luid[luid_key] = val / (1024.0 * 1024.0)
        elif r"\utilization percentage" in lower_col:
            eng_type = "other"
            if "engtype_" in lower_col:
                et_start = lower_col.index("engtype_")
                et_end = lower_col.find(")", et_start)
                eng_type = lower_col[et_start:et_end] if et_end != -1 else lower_col[et_start:]
            key = (luid_key, eng_type)
            util_by_luid_eng[key] = util_by_luid_eng.get(key, 0.0) + val

    dedicated_peak_mb = max(dedicated_by_luid.values(), default=0.0)
    shared_peak_mb = max(shared_by_luid.values(), default=0.0)
    util_pct = min(100.0, max(util_by_luid_eng.values(), default=0.0)) if include_utilization else None

    all_luids = set(dedicated_by_luid) | set(shared_by_luid) | {k[0] for k in util_by_luid_eng}
    by_luid: dict[str, dict[str, float | None]] = {}
    for luid in all_luids:
        luid_utils = [val for (lk, _), val in util_by_luid_eng.items() if lk == luid]
        by_luid[luid] = {
            "dedicated_mb": round(dedicated_by_luid.get(luid, 0.0), 2),
            "shared_mb": round(shared_by_luid.get(luid, 0.0), 2),
            "util_pct": round(min(100.0, max(luid_utils, default=0.0)), 2) if include_utilization else None,
        }

    return {
        "gpu_vram_dedicated_mb": round(dedicated_peak_mb, 2),
        "gpu_vram_shared_mb": round(shared_peak_mb, 2),
        "gpu_util_pct": round(util_pct, 2) if util_pct is not None else None,
        "by_luid": by_luid,
    }


def _find_process_rss_mb() -> tuple[float, float]:
    """Return (api_rss_mb, lm_studio_rss_mb) summed over matching processes."""
    api_rss = 0.0
    lm_rss = 0.0
    for proc in psutil.process_iter(["name", "cmdline", "memory_info"]):
        try:
            name = (proc.info.get("name") or "").lower()
            cmdline = " ".join(proc.info.get("cmdline") or []).lower()
            mem = proc.info.get("memory_info")
            if mem is None:
                continue
            rss_mb = mem.rss / (1024.0 * 1024.0)
            if "uvicorn" in cmdline or "api.server" in cmdline:
                api_rss += rss_mb
            if "lm studio" in name or "lmstudio" in name or "llama" in name or name.removesuffix(".exe") == "lms":
                lm_rss += rss_mb
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return round(api_rss, 2), round(lm_rss, 2)


class SystemProfiler:
    """Daemon-thread system resource & WDDM GPU telemetry sampler."""

    def __init__(self, interval_sec: float = 1.5, enable_gpu_counters: bool = True):
        self.interval_sec = max(0.2, float(interval_sec))
        self.enable_gpu_counters = enable_gpu_counters
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[dict] = []
        self._started_at: float | None = None
        self._stopped_at: float | None = None
        self._baseline_gpu_mb: float | None = None
        self._baseline_by_luid: dict[str, float] = {}

    def __enter__(self) -> SystemProfiler:
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()

    def _take_sample(self) -> dict:
        vm = psutil.virtual_memory()
        cpu_pct = psutil.cpu_percent(interval=None)
        api_rss_mb, lm_rss_mb = _find_process_rss_mb()
        gpu = (
            sample_windows_gpu_counters(include_utilization=True)
            if self.enable_gpu_counters
            else None
        )
        sample = {
            "ts": round(time.time(), 3),
            "cpu_pct": round(float(cpu_pct), 2),
            "ram_used_mb": round(vm.used / (1024.0 * 1024.0), 2),
            "ram_pct": round(float(vm.percent), 2),
            "api_rss_mb": api_rss_mb,
            "lm_studio_rss_mb": lm_rss_mb,
            "gpu_vram_dedicated_mb": gpu["gpu_vram_dedicated_mb"] if gpu else None,
            "gpu_vram_shared_mb": gpu["gpu_vram_shared_mb"] if gpu else None,
            "gpu_util_pct": gpu["gpu_util_pct"] if gpu else None,
            "gpu_by_luid": gpu.get("by_luid") if gpu else None,
        }
        return sample

    def _run_loop(self) -> None:
        psutil.cpu_percent(interval=None)
        while not self._stop_event.is_set():
            self._samples.append(self._take_sample())
            self._stop_event.wait(self.interval_sec)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._samples = []
        self._stop_event.clear()
        self._started_at = time.time()
        self._stopped_at = None
        self._baseline_gpu_mb = None
        self._baseline_by_luid = {}
        # Prime cpu_percent and capture initial sample (used for baseline GPU VRAM too)
        psutil.cpu_percent(interval=None)
        first_sample = self._take_sample()
        self._samples.append(first_sample)
        self._baseline_gpu_mb = first_sample.get("gpu_vram_dedicated_mb")
        if isinstance(first_sample.get("gpu_by_luid"), dict):
            self._baseline_by_luid = {
                luid: float(info["dedicated_mb"])
                for luid, info in first_sample["gpu_by_luid"].items()
                if info.get("dedicated_mb") is not None
            }
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self._stopped_at = time.time()
        duration = (self._stopped_at - self._started_at) if self._started_at else 0.0
        return self.summarize(duration_sec=duration)

    def summarize(self, duration_sec: float | None = None) -> dict:
        if duration_sec is None:
            if self._started_at is not None:
                end_ts = self._stopped_at if self._stopped_at is not None else time.time()
                duration_sec = max(0.0, end_ts - self._started_at)
            else:
                duration_sec = 0.0
        vm = psutil.virtual_memory()
        ram_total_mb = round(vm.total / (1024.0 * 1024.0), 2)
        if not self._samples:
            return {
                "sample_count": 0,
                "duration_sec": round(duration_sec, 2),
                "cpu_pct_mean": 0.0,
                "cpu_pct_peak": 0.0,
                "ram_used_mb_mean": 0.0,
                "ram_used_mb_peak": 0.0,
                "ram_total_mb": ram_total_mb,
                "api_rss_mb_peak": 0.0,
                "lm_studio_rss_mb_peak": 0.0,
                "gpu_vram_dedicated_mb_baseline": self._baseline_gpu_mb,
                "gpu_vram_dedicated_mb_peak": None,
                "gpu_vram_dedicated_mb_delta": None,
                "gpu_vram_shared_mb_peak": None,
                "gpu_util_pct_mean": None,
                "gpu_util_pct_peak": None,
            }

        cpus = [s["cpu_pct"] for s in self._samples]
        rams = [s["ram_used_mb"] for s in self._samples]
        api_rss = [s["api_rss_mb"] for s in self._samples]
        lm_rss = [s["lm_studio_rss_mb"] for s in self._samples]

        # When per-LUID counters are present, anchor metrics on the adapter with highest peak dedicated VRAM
        luid_peaks: dict[str, float] = {}
        for s in self._samples:
            by_luid = s.get("gpu_by_luid")
            if isinstance(by_luid, dict):
                for luid, info in by_luid.items():
                    ded = info.get("dedicated_mb")
                    if ded is not None:
                        luid_peaks[luid] = max(luid_peaks.get(luid, 0.0), float(ded))

        if luid_peaks:
            primary_luid = max(luid_peaks, key=lambda k: luid_peaks[k])
            gpu_ded = [
                float(s["gpu_by_luid"][primary_luid]["dedicated_mb"])
                for s in self._samples
                if isinstance(s.get("gpu_by_luid"), dict)
                and primary_luid in s["gpu_by_luid"]
                and s["gpu_by_luid"][primary_luid].get("dedicated_mb") is not None
            ]
            gpu_shr = [
                float(s["gpu_by_luid"][primary_luid]["shared_mb"])
                for s in self._samples
                if isinstance(s.get("gpu_by_luid"), dict)
                and primary_luid in s["gpu_by_luid"]
                and s["gpu_by_luid"][primary_luid].get("shared_mb") is not None
            ]
            gpu_util = [
                float(s["gpu_by_luid"][primary_luid]["util_pct"])
                for s in self._samples
                if isinstance(s.get("gpu_by_luid"), dict)
                and primary_luid in s["gpu_by_luid"]
                and s["gpu_by_luid"][primary_luid].get("util_pct") is not None
            ]
            baseline_mb = self._baseline_by_luid.get(primary_luid, gpu_ded[0] if gpu_ded else None)
        else:
            gpu_ded = [s["gpu_vram_dedicated_mb"] for s in self._samples if s.get("gpu_vram_dedicated_mb") is not None]
            gpu_shr = [s["gpu_vram_shared_mb"] for s in self._samples if s.get("gpu_vram_shared_mb") is not None]
            gpu_util = [s["gpu_util_pct"] for s in self._samples if s.get("gpu_util_pct") is not None]
            baseline_mb = self._baseline_gpu_mb

        gpu_peak = max(gpu_ded) if gpu_ded else None
        gpu_delta = (
            round(max(0.0, gpu_peak - baseline_mb), 2)
            if gpu_peak is not None and baseline_mb is not None
            else None
        )

        return {
            "sample_count": len(self._samples),
            "duration_sec": round(duration_sec, 2),
            "cpu_pct_mean": round(sum(cpus) / len(cpus), 2),
            "cpu_pct_peak": round(max(cpus), 2),
            "ram_used_mb_mean": round(sum(rams) / len(rams), 2),
            "ram_used_mb_peak": round(max(rams), 2),
            "ram_total_mb": ram_total_mb,
            "api_rss_mb_peak": round(max(api_rss), 2),
            "lm_studio_rss_mb_peak": round(max(lm_rss), 2),
            "gpu_vram_dedicated_mb_baseline": round(baseline_mb, 2) if baseline_mb is not None else None,
            "gpu_vram_dedicated_mb_peak": round(gpu_peak, 2) if gpu_peak is not None else None,
            "gpu_vram_dedicated_mb_delta": gpu_delta,
            "gpu_vram_shared_mb_peak": round(max(gpu_shr), 2) if gpu_shr else None,
            "gpu_util_pct_mean": round(sum(gpu_util) / len(gpu_util), 2) if gpu_util else None,
            "gpu_util_pct_peak": round(max(gpu_util), 2) if gpu_util else None,
        }


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def measure_storage(db_dir: Path) -> dict:
    """Measure disk footprint of ChromaDB, graph.json, and auth.sqlite3 inside db_dir."""
    db_dir = Path(db_dir)
    chroma_dir = db_dir / "chromadb"
    graph_path = db_dir / "graph.json"
    auth_path = db_dir / "auth.sqlite3"

    chroma_bytes = _dir_size_bytes(chroma_dir)
    graph_bytes = _dir_size_bytes(graph_path)
    auth_bytes = _dir_size_bytes(auth_path)
    total_bytes = chroma_bytes + graph_bytes + auth_bytes

    graph_nodes = 0
    graph_edges = 0
    if graph_path.exists() and graph_path.stat().st_size > 0:
        try:
            g = json.loads(graph_path.read_text(encoding="utf-8"))
            graph_nodes = len(g.get("nodes", []))
            graph_edges = len(g.get("edges", []))
        except Exception:
            pass

    mb = 1024.0 * 1024.0
    return {
        "db_dir": str(db_dir),
        "chromadb_bytes": chroma_bytes,
        "chromadb_mb": round(chroma_bytes / mb, 4),
        "graph_bytes": graph_bytes,
        "graph_mb": round(graph_bytes / mb, 4),
        "graph_nodes": graph_nodes,
        "graph_edges": graph_edges,
        "auth_sqlite_bytes": auth_bytes,
        "auth_sqlite_mb": round(auth_bytes / mb, 4),
        "total_db_bytes": total_bytes,
        "total_db_mb": round(total_bytes / mb, 4),
    }


def collect_hardware_manifest() -> dict:
    """Collect hardware, OS, Python, and Local GraphRAG config manifest for Table 7.3(a)."""
    vm = psutil.virtual_memory()
    cpu_name = platform.processor() or "Unknown CPU"
    gpus: list[dict] = []

    if os.name == "nt":
        cpu_info = _run_powershell_json(
            "Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors | ConvertTo-Json"
        )
        if isinstance(cpu_info, list) and cpu_info:
            cpu_info = cpu_info[0]
        if isinstance(cpu_info, dict) and cpu_info.get("Name"):
            cpu_name = str(cpu_info["Name"]).strip()

        gpu_info = _run_powershell_json(
            "Get-CimInstance Win32_VideoController | Select-Object Name, AdapterRAM, DriverVersion | ConvertTo-Json"
        )
        if isinstance(gpu_info, dict):
            gpu_info = [gpu_info]
        if isinstance(gpu_info, list):
            for g in gpu_info:
                if not isinstance(g, dict):
                    continue
                ram_bytes = g.get("AdapterRAM") or 0
                gpus.append(
                    {
                        "name": str(g.get("Name", "Unknown GPU")).strip(),
                        "vram_mb": round(float(ram_bytes) / (1024.0 * 1024.0), 1) if ram_bytes else None,
                        "driver_version": str(g.get("DriverVersion", "")).strip(),
                    }
                )

    from core.config import (
        CHUNK_OVERLAP,
        CHUNK_SIZE,
        CONTEXT_LENGTH,
        EMBEDDING_MODEL,
        EXTRACTION_MAX_TOKENS,
        ROUTER_MAX_TOKENS,
        ROUTER_MODEL,
        SYNTHESIS_MAX_TOKENS,
        SYNTHESISER_MODEL,
        TEMPERATURE,
        TOP_K,
    )

    return {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_model": cpu_name,
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / (1024.0 ** 3), 2),
        "gpus": gpus,
        "config": {
            "router_model": ROUTER_MODEL,
            "synthesiser_model": SYNTHESISER_MODEL,
            "embedding_model": EMBEDDING_MODEL,
            "context_length": CONTEXT_LENGTH,
            "temperature": TEMPERATURE,
            "top_k": TOP_K,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "router_max_tokens": ROUTER_MAX_TOKENS,
            "synthesis_max_tokens": SYNTHESIS_MAX_TOKENS,
            "extraction_max_tokens": EXTRACTION_MAX_TOKENS,
        },
    }
