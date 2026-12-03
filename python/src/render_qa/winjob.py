"""Windows job object for a measured command: the whole process tree is terminated by the kernel as soon as
the job handle closes, i.e. when resource-sampler exits or is killed (even with TerminateProcess). Without it,
killing the sampler on Windows leaves the render (Chrome, Blender, ffmpeg children) running.

The child is started suspended, assigned to the job, then resumed, so no grandchild can escape the job.
"""
from __future__ import annotations

import ctypes
import subprocess
import sys
from ctypes import wintypes

CREATE_SUSPENDED = 0x00000004
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JobObjectExtendedLimitInformation = 9


class _BASIC(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD)]


class _IO(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint64) for n in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                                               "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class _EXTENDED(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", _BASIC), ("IoInfo", _IO), ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


class _ACCOUNTING(ctypes.Structure):
    _fields_ = [("TotalUserTime", ctypes.c_int64), ("TotalKernelTime", ctypes.c_int64),
                ("ThisPeriodTotalUserTime", ctypes.c_int64), ("ThisPeriodTotalKernelTime", ctypes.c_int64),
                ("TotalPageFaultCount", wintypes.DWORD), ("TotalProcesses", wintypes.DWORD),
                ("ActiveProcesses", wintypes.DWORD), ("TotalTerminatedProcesses", wintypes.DWORD)]


class KillOnCloseJob:
    def __init__(self):
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        self._k32 = k32
        self.handle = k32.CreateJobObjectW(None, None)
        if not self.handle:
            raise OSError(ctypes.get_last_error(), "CreateJobObject failed")
        info = _EXTENDED()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(self.handle, JobObjectExtendedLimitInformation,
                                           ctypes.byref(info), ctypes.sizeof(info)):
            err = ctypes.get_last_error()
            self.close()
            raise OSError(err, "SetInformationJobObject failed")

    def cpu_seconds(self) -> float | None:
        """CPU time (user + kernel) of every process the job ever held, including the ones that already ended;
        None when it cannot be read. This is what makes the tree's CPU measurable for the last interval."""
        if not self.handle:
            return None
        info = _ACCOUNTING()
        self._k32.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                                        wintypes.DWORD, ctypes.c_void_p]
        if not self._k32.QueryInformationJobObject(self.handle, 1, ctypes.byref(info), ctypes.sizeof(info), None):
            return None
        return (info.TotalUserTime + info.TotalKernelTime) / 1e7

    def assign(self, process_handle: int) -> None:
        if not self._k32.AssignProcessToJobObject(self.handle, wintypes.HANDLE(int(process_handle))):
            raise OSError(ctypes.get_last_error(), "AssignProcessToJobObject failed")

    def close(self) -> None:
        """Closing the last handle terminates every process still in the job."""
        if self.handle:
            self._k32.CloseHandle(self.handle)
            self.handle = None


def _resume(process_handle: int) -> None:
    ntdll = ctypes.WinDLL("ntdll")
    ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
    status = ntdll.NtResumeProcess(wintypes.HANDLE(int(process_handle)))
    if status != 0:
        raise OSError(status, "NtResumeProcess failed")


def popen_in_job(cmd, use_job: bool = True, **kwargs) -> tuple[subprocess.Popen, KillOnCloseJob | None, str]:
    """Popen that puts the child (and everything it starts) into a kill-on-close job on Windows.
    Returns (process, job or None, mode description)."""
    if sys.platform != "win32" or not use_job:
        return subprocess.Popen(cmd, **kwargs), None, "none"
    try:
        job = KillOnCloseJob()
    except OSError as e:
        return subprocess.Popen(cmd, **kwargs), None, f"unavailable ({e})"
    flags = kwargs.pop("creationflags", 0) | CREATE_SUSPENDED
    try:
        p = subprocess.Popen(cmd, creationflags=flags, **kwargs)
    except OSError:
        job.close()                       # e.g. the program does not exist
        raise
    try:
        job.assign(p._handle)
        mode = "kill-on-close job"
    except OSError as e:
        job.close()
        job, mode = None, f"unavailable ({e})"
    try:
        _resume(p._handle)
    except OSError:
        # never leave a suspended child behind: end it (and the job) before reporting the error
        try:
            p.kill()
            p.wait(10)
        except (OSError, subprocess.TimeoutExpired):
            pass
        if job is not None:
            job.close()
        raise
    return p, job, mode
