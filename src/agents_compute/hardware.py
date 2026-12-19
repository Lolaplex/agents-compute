"""Hardware probing — CPU, RAM, GPU, and pack recommendations.

Every real-hardware touchpoint is injectable (``nvidia_smi_fn``,
``ram_bytes_fn``) so tests stay deterministic and CI never needs a GPU.
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass, field


@dataclass
class HardwareProfile:
    cpu_cores: int
    ram_gb: float
    gpu_name: str
    vram_gb: float
    unified_memory: bool
    os_name: str
    recommended_tier: str
    recommended_packs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "cpu_cores": self.cpu_cores,
            "ram_gb": round(self.ram_gb, 2),
            "gpu_name": self.gpu_name,
            "vram_gb": round(self.vram_gb, 2),
            "unified_memory": self.unified_memory,
            "os_name": self.os_name,
            "recommended_tier": self.recommended_tier,
            "recommended_packs": list(self.recommended_packs),
        }


def _ram_bytes_windows() -> int | None:
    """Probe total physical memory via kernel32 GlobalMemoryStatusEx."""

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    try:
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
            return int(stat.ullTotalPhys)
    except Exception:  # noqa: BLE001 - probe is best-effort
        pass
    return None


def _ram_bytes_sysconf() -> int | None:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return int(pages) * int(page_size)
    except (ValueError, OSError, AttributeError):
        return None


def default_ram_bytes() -> int | None:
    if os.name == "nt":
        return _ram_bytes_windows()
    return _ram_bytes_sysconf()


def _default_nvidia_smi() -> dict | None:
    """Probe NVIDIA GPUs via nvidia-smi. Returns None when absent."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        )
    except Exception:  # noqa: BLE001 - probe is best-effort
        return None
    for line in out.stdout.strip().splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            try:
                return {"name": parts[0], "vram_mb": float(parts[1])}
            except ValueError:
                continue
    return None


def _is_apple_silicon(os_name: str) -> bool:
    return os_name == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}


def recommend(ram_gb: float, vram_gb: float, unified_memory: bool, os_name: str) -> tuple[str, list[str]]:
    """Recommend a tier label and exact-fit model packs for the host."""
    effective = vram_gb
    if unified_memory and _is_apple_silicon(os_name):
        effective = max(vram_gb, ram_gb * 0.75)  # unified pool shared with the OS
    if effective >= 24:
        return "pro", ["pro-32b"]
    if effective >= 8 or (unified_memory and ram_gb >= 16):
        return "mid", ["mid-8b", "starter-600m"]
    if ram_gb >= 8:
        return "starter", ["starter-600m"]
    return "tiny", ["starter-600m"]


def probe_hardware(*, nvidia_smi_fn=None, ram_bytes_fn=None) -> HardwareProfile:
    """Probe real RAM and optional GPU VRAM, then recommend fit packs."""
    ram_bytes_fn = ram_bytes_fn or default_ram_bytes
    nvidia_smi_fn = nvidia_smi_fn if nvidia_smi_fn is not None else _default_nvidia_smi

    cpu_cores = os.cpu_count() or 1
    ram_bytes = ram_bytes_fn() or 0
    ram_gb = ram_bytes / (1024 ** 3)

    system = platform.system().lower()
    os_name = system if system in {"windows", "darwin", "linux"} else system or os.name

    gpu_name = ""
    vram_gb = 0.0
    unified = _is_apple_silicon(os_name)
    if unified:
        gpu_name = "Apple Silicon (unified memory)"
    else:
        gpu = nvidia_smi_fn()
        if gpu:
            gpu_name = gpu.get("name", "")
            vram_gb = float(gpu.get("vram_mb", 0)) / 1024.0

    tier, packs = recommend(ram_gb, vram_gb, unified, os_name)
    return HardwareProfile(
        cpu_cores=cpu_cores,
        ram_gb=ram_gb,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        unified_memory=unified,
        os_name=os_name,
        recommended_tier=tier,
        recommended_packs=packs,
    )


def hardware_json(profile: HardwareProfile) -> str:
    return json.dumps(profile.to_dict(), indent=2, sort_keys=True)
