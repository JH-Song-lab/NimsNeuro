"""This computer's memory and what this app uses (psutil when installed, else the Windows API; None when unknown)."""
from __future__ import annotations

import ctypes
import os


def total_ram() -> int | None:
    """Physical memory in bytes."""
    try:
        import psutil
        return int(psutil.virtual_memory().total)
    except Exception:
        pass
    try:
        st = _status()
        if st is not None:
            return int(st.ullTotalPhys)
    except Exception:
        pass
    return None


def available_ram() -> int | None:
    """Memory that can be taken now without pushing other programs out (psutil's "available")."""
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        pass
    try:
        st = _status()
        if st is not None:
            return int(st.ullAvailPhys)
    except Exception:
        pass
    return None


def _status():
    class _Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    st = _Status()
    st.dwLength = ctypes.sizeof(_Status)
    return st if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)) else None


def app_ram() -> int | None:
    """Memory this app's process uses now (resident set / working set), worker processes not included."""
    try:
        import psutil
        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        pass
    try:
        class _Counters(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        c = _Counters()
        c.cb = ctypes.sizeof(_Counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(c), c.cb):
            return int(c.WorkingSetSize)
    except Exception:
        pass
    return None
