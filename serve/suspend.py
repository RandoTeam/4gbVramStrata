"""GPU process checkpointing and memory ownership for the server's sleep and wake checks."""
from __future__ import annotations

import ctypes
import os
import sys
import threading

from serve.telemetry import _Nvml

_lock = threading.Lock()
_cu = None
_tried = False


def _driver():
    """The initialized CUDA driver checkpoint entry points, or None when they are unavailable."""
    global _cu, _tried
    with _lock:
        if _tried:
            return _cu
        _tried = True
        if not sys.platform.startswith("linux"):
            return None
        try:
            cu = ctypes.CDLL("libcuda.so.1")
            for name in ("cuCheckpointProcessLock", "cuCheckpointProcessCheckpoint", "cuCheckpointProcessRestore",
                         "cuCheckpointProcessUnlock"):
                fn = getattr(cu, name)
                fn.argtypes = [ctypes.c_int, ctypes.c_void_p]
                fn.restype = ctypes.c_int
            cu.cuInit.argtypes = [ctypes.c_uint]
            cu.cuInit.restype = ctypes.c_int
            if cu.cuInit(0) != 0:
                return None
        except (OSError, AttributeError):
            return None
        _cu = cu
        return _cu


def available() -> bool:
    """Whether this platform's CUDA driver can checkpoint GPU processes."""
    return _driver() is not None


def suspend(pid: int) -> str | None:
    """Save `pid`'s GPU state to host memory; None on success, otherwise a reason it could not."""
    cu = _driver()
    if cu is None:
        return "the driver cannot suspend a process here"
    rc = cu.cuCheckpointProcessLock(int(pid), None)
    if rc != 0:
        return f"the driver could not lock the engine (CUresult {rc})"
    rc = cu.cuCheckpointProcessCheckpoint(int(pid), None)
    if rc != 0:
        cu.cuCheckpointProcessUnlock(int(pid), None)
        return f"the driver could not save the engine's GPU state (CUresult {rc})"
    return None


def resume(pid: int) -> str | None:
    """Restore `pid`'s GPU state and unlock it; None on success, otherwise a reason it could not."""
    cu = _driver()
    if cu is None:
        return "the driver cannot resume a process here"
    rc = cu.cuCheckpointProcessRestore(int(pid), None)
    if rc != 0:
        return f"the driver could not restore the engine's GPU state (CUresult {rc})"
    rc = cu.cuCheckpointProcessUnlock(int(pid), None)
    if rc != 0:
        return f"the driver could not unlock the engine (CUresult {rc})"
    return None


class _ProcInfo(ctypes.Structure):
    _fields_ = [("pid", ctypes.c_uint), ("used", ctypes.c_ulonglong), ("gpu_instance", ctypes.c_uint),
                ("compute_instance", ctypes.c_uint)]


def _command(pid: int) -> str:
    """The first words of a process command line, or its pid when unavailable."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            words = f.read().decode("utf-8", "replace").split("\0")
        return " ".join(w for w in words[:3] if w)[:80] or f"pid {pid}"
    except OSError:
        return f"pid {pid}"


_NOT_AVAILABLE = 2**64 - 1


def processes(index: int) -> list[tuple[int, int | None]]:
    """Compute processes on GPU `index` as (pid, memory bytes); unknown memory is None."""
    nv = _Nvml(index)
    if not nv.ok():
        return []
    for fn in ("nvmlDeviceGetComputeRunningProcesses_v3", "nvmlDeviceGetComputeRunningProcesses_v2"):
        try:
            call = getattr(nv.lib, fn)
        except AttributeError:
            continue
        n = ctypes.c_uint(64)
        arr = (_ProcInfo * 64)()
        if call(nv.dev, ctypes.byref(n), arr) == 0:
            return [(int(arr[i].pid), None if arr[i].used == _NOT_AVAILABLE else int(arr[i].used))
                    for i in range(min(n.value, 64))]
    return []


def gpu_count() -> int:
    """Count NVML-visible GPUs, probing their indices."""
    n = 0
    while n < 16 and _Nvml(n).ok():
        n += 1
    return n


def process_by_gpu(pid: int, gpus: list[int] | None = None) -> dict[int, int] | None:
    """Return a process's memory in MiB by GPU, or None if absent or unreadable."""
    gpus = list(range(gpu_count())) if gpus is None else gpus
    out: dict[int, int] = {}
    for g in gpus:
        mine = [used for process, used in processes(g) if process == pid]
        if not mine:
            continue
        if any(used is None for used in mine):
            return None
        out[g] = sum(mine) >> 20
    return out or None


def process_mib(pid: int, gpus: list[int] | None = None) -> int | None:
    """Return a process's total GPU memory in MiB, or None if unreadable."""
    by_gpu = process_by_gpu(pid, gpus)
    return None if by_gpu is None else sum(by_gpu.values())


def free_mib(index: int) -> int | None:
    """Return free memory on GPU `index` in MiB, or None when unreadable."""
    try:
        nv = _Nvml(index)
        if not nv.ok():
            return None
        m = nv.Mem()
        if nv.lib.nvmlDeviceGetMemoryInfo(nv.dev, ctypes.byref(m)) != 0:
            return None
        return int(m.free >> 20)
    except Exception:
        return None


def holders(gpus: list[int] | None = None, ignore: int | None = None) -> str:
    """List processes holding GPU memory, excluding this process and optional `ignore` pid."""
    gpus = list(range(gpu_count())) if gpus is None else gpus
    rows = []
    for g in gpus:
        for pid, used in processes(g):
            if pid != ignore and pid != os.getpid():
                size = "an unreadable amount" if used is None else f"{used / 2**30:.1f} GiB"
                rows.append(f"pid {pid} ({_command(pid)}) {size} on GPU {g}")
    return "; ".join(rows)


def meminfo_mib(field: str) -> int | None:
    """Read a kB-valued `/proc/meminfo` field in MiB; None when unavailable."""
    wanted = field.rstrip(":")
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                name, sep, value = line.partition(":")
                if sep and name == wanted:
                    amount = value.strip().split()[0]
                    return int(amount) >> 10
    except (OSError, IndexError, ValueError):
        pass
    return None


def available_ram_mib() -> int | None:
    """Return available system RAM in MiB, preferring Linux MemAvailable and then psutil."""
    available = meminfo_mib("MemAvailable")
    if available is not None:
        return available
    try:
        import psutil
        return int(psutil.virtual_memory().available) >> 20
    except (ImportError, OSError, AttributeError, RuntimeError):
        return None
