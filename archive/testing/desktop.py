"""Windows client-area capture and a global F5 hotkey for the desktop app."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import queue
import threading

from PIL import ImageGrab

_USER = ctypes.WinDLL("user32", use_last_error=True) if os.name == "nt" else None

def user_api():
    user = _USER
    for name in ("IsWindowVisible", "IsIconic"):
        getattr(user, name).argtypes = [wintypes.HWND]
    user.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
    user.GetForegroundWindow.restype = wintypes.HWND
    user.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
    user.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
    user.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
    return user


def dpi_aware():
    if os.name == "nt":
        try:
            ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        except (AttributeError, OSError):
            ctypes.windll.user32.SetProcessDPIAware()


def mtga_windows(title_hint: str = "MTGA") -> list[tuple[int, str]]:
    if os.name != "nt":
        raise RuntimeError("Live capture and the global F5 hotkey require Windows")
    user = user_api()
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(handle, _):
        if not user.IsWindowVisible(handle):
            return True
        title = ctypes.create_unicode_buffer(1024)
        user.GetWindowTextW(handle, title, len(title))
        pid = wintypes.DWORD()
        user.GetWindowThreadProcessId(handle, ctypes.byref(pid))
        process = kernel.OpenProcess(0x1000, False, pid.value)
        executable = ""
        if process:
            try:
                name, length = ctypes.create_unicode_buffer(32768), wintypes.DWORD(32768)
                if kernel.QueryFullProcessImageNameW(process, 0, name, ctypes.byref(length)):
                    executable = Path(name.value).name.casefold()
            finally:
                kernel.CloseHandle(process)
        if executable == "mtga.exe" or (title_hint and title_hint.casefold() in title.value.casefold()):
            rect = wintypes.RECT()
            user.GetClientRect(handle, ctypes.byref(rect))
            if rect.right > 100 and rect.bottom > 100:
                found.append((int(handle), title.value))
        return True

    user.EnumWindows(visit, 0)
    return found


def capture_mtga(title_hint: str = "MTGA"):
    windows = mtga_windows(title_hint)
    if len(windows) != 1:
        raise RuntimeError(f"Found {len(windows)} matching MTGA windows. Open MTGA or set a more specific window-title hint in Settings.")
    handle, title = windows[0]
    user = user_api()
    if user.IsIconic(handle):
        raise RuntimeError("MTGA is minimized. Restore it before pressing F5.")
    if user.GetForegroundWindow() != handle:
        raise RuntimeError("Focus MTGA, then press F5. Screen capture needs the game visible in the foreground.")
    rect, origin = wintypes.RECT(), wintypes.POINT(0, 0)
    user.GetClientRect(handle, ctypes.byref(rect))
    user.ClientToScreen(handle, ctypes.byref(origin))
    return ImageGrab.grab(bbox=(origin.x, origin.y, origin.x + rect.right, origin.y + rect.bottom), all_screens=True), title


class F5Hotkey:
    def __init__(self, messages: queue.Queue):
        self.messages = messages
        self.thread_id = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def _run(self):
        if os.name != "nt":
            self.messages.put(("hotkey", "Global F5 is available on Windows only"))
            return
        user = user_api()
        self.thread_id = ctypes.windll.kernel32.GetCurrentThreadId()
        hotkey_id = 0x4D54
        if not user.RegisterHotKey(None, hotkey_id, 0x4000, 0x74):
            error = ctypes.get_last_error()
            detail = "F5 is already registered by another app" if error == 1409 else f"Global F5 unavailable in this environment (Windows error {error})"
            self.messages.put(("hotkey", detail + ". The Scan button still works."))
            return
        self.messages.put(("hotkey", "Global F5 ready"))
        message = wintypes.MSG()
        try:
            while user.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
                if message.message == 0x0312 and message.wParam == hotkey_id:
                    self.messages.put(("scan", None))
        finally:
            user.UnregisterHotKey(None, hotkey_id)

    def stop(self):
        if self.thread_id and os.name == "nt":
            ctypes.windll.user32.PostThreadMessageW(self.thread_id, 0x0012, 0, 0)
