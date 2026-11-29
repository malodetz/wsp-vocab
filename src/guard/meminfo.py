"""Memory facts and watchdog thresholds: the single source of truth for src/guard/kernel.py and runs/jobwrap.sh.

v2 P0 port of the v1 guardrails (P17/P20/P22) from macOS to Linux. v1 hardcoded them for a 48 GB Mac (warn 28 GB,
refuse 34 GB, abort 38 GB, system-free floor 6 GB). v2 derives the defaults from MemTotal:

    warn   = 0.70 x MemTotal   (kernel: wsp_python answers carry a memory_warning above this RSS)
    refuse = 0.80 x MemTotal   (kernel: new wsp_python calls refused above this RSS; checks/submit keep working)
    abort  = 0.90 x MemTotal   (jobwrap watchdog: SIGTERM to the job's process group)
    floor  = 0.10 x MemTotal   (jobwrap watchdog: system free memory below this -> abort)

Environment overrides (GB): WSP_MEM_WARN_GB, WSP_MEM_REFUSE_GB, WSP_WATCHDOG_ABORT_GB, WSP_MEM_FREE_FLOOR_GB.

    python3 -m src.guard.meminfo          # JSON facts + thresholds
    python3 -m src.guard.meminfo --sh     # shell assignments (consumed by runs/jobwrap.sh)

Stdlib only: jobwrap.sh runs it with the system python3 before any venv exists.
"""
from __future__ import annotations

import json
import os
import sys

FRAC_WARN, FRAC_REFUSE, FRAC_ABORT, FRAC_FLOOR = 0.70, 0.80, 0.90, 0.10
ENV = {"warn_gb": "WSP_MEM_WARN_GB", "refuse_gb": "WSP_MEM_REFUSE_GB", "abort_gb": "WSP_WATCHDOG_ABORT_GB", "floor_gb": "WSP_MEM_FREE_FLOOR_GB"}
GB = 2**30


def _proc_meminfo(field: str) -> float | None:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1]) * 1024 / GB
    except OSError:
        pass
    return None


def mem_total_gb() -> float:
    """Total memory visible to this OS instance (GB). Linux: /proc/meminfo; Darwin: hw.memsize; fallback: sysconf."""
    v = _proc_meminfo("MemTotal")
    if v is not None:
        return v
    if sys.platform == "darwin":
        import subprocess

        try:
            return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) / GB
        except Exception:  # noqa: BLE001
            pass
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / GB


def mem_available_gb() -> float:
    """Memory available for new allocations without swapping (GB). Linux: MemAvailable (what the v2 watchdog uses);
    Darwin: vm_stat free + inactive + speculative pages x hw.pagesize (the v1 rule); fallback: MemFree."""
    v = _proc_meminfo("MemAvailable")
    if v is not None:
        return v
    if sys.platform == "darwin":
        import re
        import subprocess

        try:
            page = int(subprocess.check_output(["sysctl", "-n", "hw.pagesize"], text=True).strip())
            out = subprocess.check_output(["vm_stat"], text=True)
            pages = 0
            for name in ("Pages free", "Pages inactive", "Pages speculative"):
                m = re.search(re.escape(name) + r"\.?\s*:?\s*([\d,]+)\.", out)
                if m:
                    pages += int(m.group(1).replace(",", ""))
            return pages * page / GB
        except Exception:  # noqa: BLE001
            pass
    v = _proc_meminfo("MemFree")
    if v is not None:
        return v
    raise RuntimeError("cannot determine available memory on this platform")


def rss_gb(pid: int | None = None) -> float:
    """Current resident set size of `pid` (default: this process) in GB.
    Linux: /proc/<pid>/statm resident pages x page size (current, not peak).
    Darwin: v1 path kept verbatim (mach_task_basic_info via ctypes; falls back to ru_maxrss, which is the PEAK on
    macOS and is reported in bytes)."""
    if pid is None:
        pid = os.getpid()
    try:
        with open(f"/proc/{pid}/statm") as f:
            resident_pages = int(f.read().split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE") / GB
    except OSError:
        pass
    if sys.platform == "darwin":
        import ctypes
        import ctypes.util

        try:
            libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)

            class Info(ctypes.Structure):
                _fields_ = [("virtual_size", ctypes.c_uint64), ("resident_size", ctypes.c_uint64), ("user_time", ctypes.c_int64), ("system_time", ctypes.c_int64), ("policy", ctypes.c_int)]

            info = Info()
            count = ctypes.c_uint32(len(Info._fields_) // 2)
            if libc.mach_task_self_ and libc.task_info(libc.mach_task_self_.contents, 20, ctypes.byref(info), ctypes.byref(count)) == 0:
                return info.resident_size / GB
        except Exception:  # noqa: BLE001
            pass
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / GB  # macOS: bytes (peak)
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / GB  # other Unix: KiB (peak)


def _env_float(environ: dict, key: str) -> float | None:
    raw = environ.get(ENV[key])
    if raw is None or raw == "":
        return None
    try:
        v = float(raw)
    except ValueError as e:
        raise ValueError(f"{ENV[key]}={raw!r} is not a number (GB)") from e
    if not (v > 0) or v == float("inf"):
        raise ValueError(f"{ENV[key]}={raw!r} must be a positive finite number of GB")
    return v


def thresholds(mem_total: float | None = None, environ: dict | None = None) -> dict:
    """{mem_total_gb, warn_gb, refuse_gb, abort_gb, floor_gb, source}: defaults 0.70/0.80/0.90/0.10 x MemTotal, each
    overridable through its environment variable (values in GB). `mem_total` (GB) overrides the measured MemTotal."""
    env = os.environ if environ is None else environ
    total = mem_total_gb() if mem_total is None else mem_total
    out = {"mem_total_gb": total, "warn_gb": FRAC_WARN * total, "refuse_gb": FRAC_REFUSE * total, "abort_gb": FRAC_ABORT * total, "floor_gb": FRAC_FLOOR * total, "source": {}}
    for key, var in ENV.items():
        v = _env_float(env, key)
        if v is not None:
            out[key] = v
            out["source"][key] = var
    if not (out["floor_gb"] < out["warn_gb"] < out["refuse_gb"] < out["abort_gb"]):
        raise ValueError(f"inconsistent thresholds (need floor < warn < refuse < abort): {out}")
    return out


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    t = thresholds()
    if "--sh" in argv:
        print(f"WSP_MEM_TOTAL_GB={t['mem_total_gb']:.2f}")
        for key in ("warn_gb", "refuse_gb", "abort_gb", "floor_gb"):
            print(f"{ENV[key]}={t[key]:.2f}")
        return 0
    print(json.dumps({**t, "mem_available_gb": mem_available_gb(), "rss_gb": rss_gb(), "platform": sys.platform}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
