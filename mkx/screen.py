"""Find the game window, bring it to the front, and take pictures of it.

Pictures are for people (and for me while steering menus); the bot itself
plays from memory, not pixels.
"""
from __future__ import annotations

import ctypes
import time
from pathlib import Path

import mss
import mss.tools
import psutil
import win32con
import win32gui
import win32process

EXE_NAME = "mk10.exe"
user32 = ctypes.windll.user32


def find_window() -> int | None:
    found: list[int] = []

    def cb(h, _):
        if not win32gui.IsWindowVisible(h):
            return
        _, pid = win32process.GetWindowThreadProcessId(h)
        try:
            name = psutil.Process(pid).name().lower()
        except psutil.Error:
            return
        if name == EXE_NAME and win32gui.GetClassName(h).startswith("LaunchUnreal"):
            found.append(h)

    win32gui.EnumWindows(cb, None)
    return found[0] if found else None


def is_focused(hwnd: int | None = None) -> bool:
    hwnd = hwnd or find_window()
    return hwnd is not None and win32gui.GetForegroundWindow() == hwnd


def focus(hwnd: int | None = None, wait: float = 1.0) -> bool:
    """Restore and foreground the game window. True if it ended up in front."""
    hwnd = hwnd or find_window()
    if hwnd is None:
        return False
    if win32gui.IsIconic(hwnd):
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
        time.sleep(0.3)
    if win32gui.GetForegroundWindow() != hwnd:
        # Windows only lets a process take the foreground right after input,
        # so tap Alt (harmless) before asking.
        user32.keybd_event(win32con.VK_MENU, 0, 0, 0)
        user32.keybd_event(win32con.VK_MENU, 0, win32con.KEYEVENTF_KEYUP, 0)
        try:
            win32gui.SetForegroundWindow(hwnd)
        except Exception:
            pass
    t_end = time.time() + wait
    while time.time() < t_end:
        if win32gui.GetForegroundWindow() == hwnd:
            return True
        time.sleep(0.05)
    return win32gui.GetForegroundWindow() == hwnd


def client_rect(hwnd: int | None = None) -> tuple[int, int, int, int]:
    """Client area in screen coordinates: left, top, width, height."""
    hwnd = hwnd or find_window()
    left, top = win32gui.ClientToScreen(hwnd, (0, 0))
    _, _, w, h = win32gui.GetClientRect(hwnd)
    return left, top, w, h


def grab(path: str | Path, hwnd: int | None = None, scale: float = 1.0) -> Path:
    """Save a PNG of the game's client area."""
    left, top, w, h = client_rect(hwnd)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with mss.mss() as sct:
        img = sct.grab({"left": left, "top": top, "width": w, "height": h})
        if scale != 1.0:
            from PIL import Image
            im = Image.frombytes("RGB", img.size, img.bgra, "raw", "BGRX")
            im = im.resize((int(w * scale), int(h * scale)), Image.BILINEAR)
            im.save(path)
        else:
            mss.tools.to_png(img.rgb, img.size, output=str(path))
    return path
