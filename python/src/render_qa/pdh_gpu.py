"""Per-process GPU memory and engine utilization via Windows PDH (all adapters: discrete and integrated).

nvidia-smi does not report per-process memory under WDDM, and does not see Chrome/ANGLE at all when it runs on
an integrated GPU. `\\GPU Process Memory(pid_*_luid_*)\\Dedicated Usage|Shared Usage` and
`\\GPU Engine(pid_*)\\Utilization Percentage` wildcard counters are re-expanded on every collection, so newly
started processes are seen too.
"""
from __future__ import annotations

import ctypes
import re
from ctypes import wintypes

PDH_FMT_DOUBLE = 0x00000200
PDH_FMT_NOCAP100 = 0x00008000
PDH_MORE_DATA = 0x800007D2
PDH_NO_DATA = 0x800007D5


class PdhError(OSError):
    """A PDH read failed. Callers must treat this as 'not observed', never as an empty or 0% reading."""
_pdh = ctypes.WinDLL("pdh.dll") if hasattr(ctypes, "WinDLL") else None
if _pdh is not None:
    for _f in ("PdhOpenQueryW", "PdhAddEnglishCounterW", "PdhCollectQueryData", "PdhGetFormattedCounterArrayW",
               "PdhCloseQuery"):
        getattr(_pdh, _f).restype = wintypes.DWORD  # PDH status codes are unsigned (0x800007D2 = MORE_DATA)


class _FMT(ctypes.Structure):
    _fields_ = [("CStatus", wintypes.DWORD), ("doubleValue", ctypes.c_double)]


class _ITEM(ctypes.Structure):
    _fields_ = [("szName", wintypes.LPWSTR), ("FmtValue", _FMT)]


_RX = re.compile(r"pid_(\d+)_luid_(0x[0-9A-Fa-f]+_0x[0-9A-Fa-f]+)")
_ET = re.compile(r"engtype_(\w+)")


class PdhGpu:
    def __init__(self):
        if _pdh is None:
            raise OSError("PDH not available")
        self.q = wintypes.HANDLE()
        if _pdh.PdhOpenQueryW(None, None, ctypes.byref(self.q)) != 0:
            raise OSError("PdhOpenQuery")
        self.counters = {}
        for name, path in (("dedicated", r"\GPU Process Memory(*)\Dedicated Usage"),
                           ("shared", r"\GPU Process Memory(*)\Shared Usage"),
                           ("engine", r"\GPU Engine(*)\Utilization Percentage")):
            h = wintypes.HANDLE()
            if _pdh.PdhAddEnglishCounterW(self.q, path, None, ctypes.byref(h)) != 0:
                raise OSError(f"PdhAddEnglishCounter {path}")
            self.counters[name] = h
        _pdh.PdhCollectQueryData(self.q)

    def _array(self, h) -> list[tuple[str, float]]:
        size = wintypes.DWORD(0)
        count = wintypes.DWORD(0)
        r = _pdh.PdhGetFormattedCounterArrayW(h, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, ctypes.byref(size),
                                              ctypes.byref(count), None)
        if r == PDH_NO_DATA:
            return []                       # the counter has no instances right now: a real "nothing"
        if r != PDH_MORE_DATA or size.value == 0:
            raise PdhError(f"PdhGetFormattedCounterArray size query failed: 0x{r:08X}")
        buf = (ctypes.c_byte * size.value)()
        r = _pdh.PdhGetFormattedCounterArrayW(h, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, ctypes.byref(size),
                                              ctypes.byref(count), buf)
        if r != 0:
            raise PdhError(f"PdhGetFormattedCounterArray failed: 0x{r:08X}")
        arr = ctypes.cast(buf, ctypes.POINTER(_ITEM))
        return [(arr[i].szName, arr[i].FmtValue.doubleValue) for i in range(count.value)
                if arr[i].FmtValue.CStatus in (0, 1)]

    def collect(self) -> dict:
        """{'memory': {(pid, luid): (dedicated_bytes, shared_bytes)}, 'engine': {(pid, luid): pct_sum},
        'engine_by_type': {(pid, luid, engine_type): pct_sum}}.
        Raises PdhError when the counters cannot be read (never an empty dict standing in for 0%)."""
        r = _pdh.PdhCollectQueryData(self.q)
        if r != 0:
            raise PdhError(f"PdhCollectQueryData failed: 0x{r:08X}")
        memory: dict = {}
        for name in ("dedicated", "shared"):
            for inst, value in self._array(self.counters[name]):
                m = _RX.search(inst)
                if not m:
                    continue
                k = (int(m.group(1)), m.group(2).lower())
                d, s = memory.get(k, (0.0, 0.0))
                memory[k] = (d + value, s) if name == "dedicated" else (d, s + value)
        engine: dict = {}
        by_type: dict = {}
        for inst, value in self._array(self.counters["engine"]):
            m = _RX.search(inst)
            if m:
                k = (int(m.group(1)), m.group(2).lower())
                engine[k] = engine.get(k, 0.0) + value
                t = _ET.search(inst)
                kt = k + ((t.group(1) if t else "?"),)
                by_type[kt] = by_type.get(kt, 0.0) + value
        return {"memory": memory, "engine": engine, "engine_by_type": by_type}

    def close(self):
        try:
            _pdh.PdhCloseQuery(self.q)
        except Exception:
            pass


def adapter_names() -> dict[str, str]:
    """luid -> adapter description (DXGI). Empty on failure."""
    return adapter_names_checked() or {}


DXGI_ERROR_NOT_FOUND = 0x887A0002


def dxgi_enum_step(hr: int) -> bool:
    """Result of one IDXGIFactory1::EnumAdapters1 call: True = got an adapter, False = the list ended
    (DXGI_ERROR_NOT_FOUND). Any other error means the list cannot be trusted: raise, so the caller reports
    'unreadable' instead of 'no adapter'."""
    hr &= 0xFFFFFFFF
    if hr == 0:
        return True
    if hr == DXGI_ERROR_NOT_FOUND:
        return False
    raise OSError(f"EnumAdapters1 failed: 0x{hr:08X}")


def adapter_names_checked() -> dict[str, str] | None:
    """luid -> adapter description (DXGI); None when the adapter list could not be read (an empty dict is a
    real answer: no adapters)."""
    try:
        import ctypes as C
        import uuid

        class LUID(C.Structure):
            _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

        class DESC(C.Structure):
            _fields_ = [("Description", C.c_wchar * 128), ("VendorId", C.c_uint), ("DeviceId", C.c_uint),
                        ("SubSysId", C.c_uint), ("Revision", C.c_uint), ("DedicatedVideoMemory", C.c_size_t),
                        ("DedicatedSystemMemory", C.c_size_t), ("SharedSystemMemory", C.c_size_t),
                        ("AdapterLuid", LUID), ("Flags", C.c_uint)]
        dxgi = C.WinDLL("dxgi.dll")
        # IDXGIFactory1 = 770aae78-f26f-4dba-a829-253c83d1b387
        iid = uuid.UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le
        IID = (C.c_byte * 16).from_buffer_copy(iid)
        factory = C.c_void_p()
        if dxgi.CreateDXGIFactory1(C.byref(IID), C.byref(factory)) != 0:
            return None
        vt = C.cast(C.cast(factory, C.POINTER(C.c_void_p))[0], C.POINTER(C.c_void_p))
        EnumAdapters1 = C.WINFUNCTYPE(C.c_long, C.c_void_p, C.c_uint, C.POINTER(C.c_void_p))(vt[12])
        out = {}
        i = 0
        while True:
            adapter = C.c_void_p()
            if not dxgi_enum_step(EnumAdapters1(factory, i, C.byref(adapter))):
                break
            avt = C.cast(C.cast(adapter, C.POINTER(C.c_void_p))[0], C.POINTER(C.c_void_p))
            GetDesc1 = C.WINFUNCTYPE(C.c_long, C.c_void_p, C.POINTER(DESC))(avt[10])
            d = DESC()
            if GetDesc1(adapter, C.byref(d)) == 0:
                luid = f"0x{d.AdapterLuid.HighPart & 0xffffffff:08X}_0x{d.AdapterLuid.LowPart:08X}"
                out[luid.lower()] = d.Description
            C.WINFUNCTYPE(C.c_ulong, C.c_void_p)(avt[2])(adapter)
            i += 1
        C.WINFUNCTYPE(C.c_ulong, C.c_void_p)(vt[2])(factory)
        return out
    except Exception:
        return None
