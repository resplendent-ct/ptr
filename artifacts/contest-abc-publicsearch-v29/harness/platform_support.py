"""OS-specific locks and process lifecycle for trusted fixed workers."""
from contextlib import contextmanager
import os
import signal
import subprocess


@contextmanager
def exclusive_lock(path):
    if os.name != "nt":
        import fcntl
        with open(path, "a+", encoding="utf-8") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("run is busy: a controller or worker holds the lock") from exc
            yield stream.fileno()
        return
    import ctypes
    from ctypes import wintypes
    import msvcrt
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                  ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    # Share mode zero remains exclusive until the last inherited handle closes.
    handle = kernel.CreateFileW(str(path), 0xC0000000, 0, None, 4, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        error = ctypes.get_last_error()
        if error in (32, 33):
            raise RuntimeError("run is busy: a controller or worker holds the lock")
        raise ctypes.WinError(error)
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDWR)
    except BaseException:
        kernel.CloseHandle(handle)
        raise
    try:
        yield fd
    finally:
        os.close(fd)


@contextmanager
def process_options(lock_fd):
    if os.name != "nt":
        yield {"start_new_session": True, "pass_fds": (lock_fd,)}
        return
    import msvcrt
    handle = msvcrt.get_osfhandle(lock_fd)
    startup = subprocess.STARTUPINFO()
    startup.lpAttributeList = {"handle_list": [handle]}
    os.set_handle_inheritable(handle, True)
    try:
        yield {"startupinfo": startup, "close_fds": True,
               "creationflags": subprocess.CREATE_NO_WINDOW}
    finally:
        os.set_handle_inheritable(handle, False)


def terminate_tree(proc):
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       creationflags=subprocess.CREATE_NO_WINDOW, timeout=10, check=False)
        if proc.poll() is None:
            proc.kill()
    else:
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait(timeout=10)
