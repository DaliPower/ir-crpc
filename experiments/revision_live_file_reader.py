"""Read append-only or immutable files with cooperative Windows sharing modes.

This module is an observer utility, outside the frozen training dependency scope.
It requests read access only; sharing write/delete does not grant those rights to
this handle. IMPORTANT: Windows MoveFileExW replacement can still reject an open
destination even with FILE_SHARE_DELETE. Never use this to observe a live
replacement target such as progress.json; observe append-only logs instead.
"""
import os
from pathlib import Path

if os.name == 'nt':
    import ctypes
    from ctypes import wintypes
    import msvcrt

    _kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    _create_file = _kernel32.CreateFileW
    _create_file.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                            wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    _create_file.restype = wintypes.HANDLE
    _close_handle = _kernel32.CloseHandle
    _close_handle.argtypes = (wintypes.HANDLE,)
    _close_handle.restype = wintypes.BOOL


def open_shared_read(path):
    """Return a non-inheritable binary reader sharing read/write/delete access."""
    if os.name != 'nt':
        return Path(path).open('rb')
    name = os.path.abspath(os.fspath(path))
    if not name.startswith('\\\\?\\'):
        name = ('\\\\?\\UNC\\' + name[2:]) if name.startswith('\\\\') else ('\\\\?\\' + name)
    # GENERIC_READ; FILE_SHARE_READ | WRITE | DELETE; OPEN_EXISTING; NORMAL.
    handle = _create_file(name, 0x80000000, 0x1 | 0x2 | 0x4, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        error = ctypes.WinError(ctypes.get_last_error())
        error.filename = os.fspath(path)
        raise error
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY | os.O_NOINHERIT)
    except BaseException:
        _close_handle(handle)
        raise
    # open_osfhandle transfers ownership to the CRT descriptor. fdopen then
    # transfers it to the Python stream; never CloseHandle after that transfer.
    try:
        return os.fdopen(fd, 'rb')
    except BaseException:
        os.close(fd)
        raise


def read_shared_bytes(path):
    with open_shared_read(path) as handle:
        return handle.read()


def read_shared_text(path, *, encoding='utf-8'):
    return read_shared_bytes(path).decode(encoding)
