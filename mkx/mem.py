"""Read-only access to the running Mortal Kombat X process.

Nothing here writes to the game or injects code: it opens the process with
PROCESS_VM_READ | PROCESS_QUERY_INFORMATION and calls ReadProcessMemory.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import struct
import sys

IMAGE_BASE = 0x140000000  # preferred base of MK10.exe; MKXHook addresses use it
EXE_NAME = "MK10.exe"

PROCESS_VM_READ = 0x0010
PROCESS_QUERY_INFORMATION = 0x0400
TH32CS_SNAPPROCESS = 0x00000002
TH32CS_SNAPMODULE = 0x00000008
TH32CS_SNAPMODULE32 = 0x00000010

if sys.platform == "win32":
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
else:
    # the learner imports this module on Linux (Hamilton) through state.py;
    # nothing that reads the game is used there
    class _NoKernel32:
        def __getattr__(self, name):
            stub = _NoKernel32()
            object.__setattr__(self, name, stub)
            return stub

        def __call__(self, *a, **k):
            raise OSError("reading the game needs Windows")

    k32 = _NoKernel32()


class PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wt.DWORD),
        ("cntUsage", wt.DWORD),
        ("th32ProcessID", wt.DWORD),
        ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)),
        ("th32ModuleID", wt.DWORD),
        ("cntThreads", wt.DWORD),
        ("th32ParentProcessID", wt.DWORD),
        ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", wt.DWORD),
        ("szExeFile", ctypes.c_wchar * 260),
    ]


class MODULEENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wt.DWORD),
        ("th32ModuleID", wt.DWORD),
        ("th32ProcessID", wt.DWORD),
        ("GlblcntUsage", wt.DWORD),
        ("ProccntUsage", wt.DWORD),
        ("modBaseAddr", ctypes.c_void_p),
        ("modBaseSize", wt.DWORD),
        ("hModule", wt.HMODULE),
        ("szModule", ctypes.c_wchar * 256),
        ("szExePath", ctypes.c_wchar * 260),
    ]


k32.CreateToolhelp32Snapshot.restype = wt.HANDLE
k32.CreateToolhelp32Snapshot.argtypes = [wt.DWORD, wt.DWORD]
k32.Process32FirstW.argtypes = [wt.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
k32.Process32NextW.argtypes = [wt.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
k32.Module32FirstW.argtypes = [wt.HANDLE, ctypes.POINTER(MODULEENTRY32W)]
k32.Module32NextW.argtypes = [wt.HANDLE, ctypes.POINTER(MODULEENTRY32W)]
k32.OpenProcess.restype = wt.HANDLE
k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
k32.ReadProcessMemory.argtypes = [
    wt.HANDLE, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_size_t),
]
k32.CloseHandle.argtypes = [wt.HANDLE]

INVALID_HANDLE = wt.HANDLE(-1).value


class GameNotRunning(RuntimeError):
    pass


class ReadError(RuntimeError):
    pass


def find_pid(exe: str = EXE_NAME) -> int | None:
    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if snap == INVALID_HANDLE:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        pe = PROCESSENTRY32W()
        pe.dwSize = ctypes.sizeof(pe)
        ok = k32.Process32FirstW(snap, ctypes.byref(pe))
        while ok:
            if pe.szExeFile.lower() == exe.lower():
                return pe.th32ProcessID
            ok = k32.Process32NextW(snap, ctypes.byref(pe))
    finally:
        k32.CloseHandle(snap)
    return None


def module_base(pid: int, exe: str = EXE_NAME) -> tuple[int, int]:
    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, pid)
    if snap == INVALID_HANDLE:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        me = MODULEENTRY32W()
        me.dwSize = ctypes.sizeof(me)
        ok = k32.Module32FirstW(snap, ctypes.byref(me))
        while ok:
            if me.szModule.lower() == exe.lower():
                return me.modBaseAddr, me.modBaseSize
            ok = k32.Module32NextW(snap, ctypes.byref(me))
    finally:
        k32.CloseHandle(snap)
    raise GameNotRunning(f"{exe} module not found in pid {pid}")


class Process:
    """A read-only handle on the game."""

    def __init__(self, pid: int, handle: int, base: int, size: int):
        self.pid = pid
        self.handle = handle
        self.base = base
        self.size = size
        self._n = ctypes.c_size_t()

    @classmethod
    def attach(cls, exe: str = EXE_NAME, pid: int | None = None) -> "Process":
        """The game process (the first MK10.exe found, or a given pid when
        several copies run - tools/launch_copy.py)."""
        pid = pid or find_pid(exe)
        if pid is None:
            raise GameNotRunning(f"{exe} is not running")
        h = k32.OpenProcess(PROCESS_VM_READ | PROCESS_QUERY_INFORMATION, False, pid)
        if not h:
            raise ctypes.WinError(ctypes.get_last_error())
        base, size = module_base(pid, exe)
        return cls(pid, h, base, size)

    def close(self) -> None:
        if self.handle:
            k32.CloseHandle(self.handle)
            self.handle = 0

    def alive(self) -> bool:
        code = wt.DWORD()
        k32.GetExitCodeProcess(self.handle, ctypes.byref(code))
        return code.value == 259  # STILL_ACTIVE

    # -- addresses ---------------------------------------------------------
    def rebase(self, va: int) -> int:
        """MKXHook-style address (base 0x140000000) -> live address."""
        return va - IMAGE_BASE + self.base

    def in_image(self, addr: int) -> bool:
        return self.base <= addr < self.base + self.size

    # -- reads -------------------------------------------------------------
    def read(self, addr: int, n: int) -> bytes:
        buf = ctypes.create_string_buffer(n)
        if not k32.ReadProcessMemory(self.handle, ctypes.c_void_p(addr), buf, n,
                                     ctypes.byref(self._n)):
            raise ReadError(f"read {n} bytes at {addr:#x} failed "
                            f"(err {ctypes.get_last_error()})")
        return buf.raw

    def try_read(self, addr: int, n: int) -> bytes | None:
        try:
            return self.read(addr, n)
        except ReadError:
            return None

    def u8(self, a: int) -> int:
        return self.read(a, 1)[0]

    def i32(self, a: int) -> int:
        return struct.unpack("<i", self.read(a, 4))[0]

    def u32(self, a: int) -> int:
        return struct.unpack("<I", self.read(a, 4))[0]

    def u64(self, a: int) -> int:
        return struct.unpack("<Q", self.read(a, 8))[0]

    ptr = u64

    def f32(self, a: int) -> float:
        return struct.unpack("<f", self.read(a, 4))[0]

    def vec3(self, a: int) -> tuple[float, float, float]:
        return struct.unpack("<3f", self.read(a, 12))

    def cstr(self, a: int, maxlen: int = 64) -> str:
        raw = self.try_read(a, maxlen)
        if raw is None:
            return ""
        return raw.split(b"\0", 1)[0].decode("ascii", "replace")

    def wstr(self, a: int, maxchars: int = 64) -> str:
        raw = self.try_read(a, maxchars * 2)
        if raw is None:
            return ""
        s = raw.decode("utf-16-le", "replace")
        return s.split("\0", 1)[0]
