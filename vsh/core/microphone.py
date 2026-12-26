import fcntl
import os
import stat
from pathlib import Path
from typing import TextIO


def _runtime_directory() -> Path:
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if runtime:
        base = Path(runtime)
        info = base.lstat()
        if (
            not base.is_absolute()
            or not stat.S_ISDIR(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_mode & 0o022
        ):
            raise PermissionError("XDG_RUNTIME_DIR must be an owned directory not writable by others")
        directory = base / "vsh"
    else:
        directory = Path.home() / ".cache" / "vsh"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    dir_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        dir_info = os.fstat(dir_fd)
        if dir_info.st_uid != os.getuid() or stat.S_IMODE(dir_info.st_mode) != 0o700:
            raise PermissionError("vsh runtime directory must be owned by this user with mode 0700")
    finally:
        os.close(dir_fd)
    return directory


def acquire_microphone() -> TextIO | None:
    """Acquire the per-user microphone lease without blocking."""
    runtime_dir = _runtime_directory()
    lock_path = runtime_dir / "microphone.lock"
    lock = open(lock_path, "a+", opener=lambda path, flags: os.open(path, flags | os.O_NOFOLLOW, 0o600))
    try:
        info = os.fstat(lock.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise PermissionError("microphone.lock must be a regular file")
        os.fchmod(lock.fileno(), 0o600)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return None
    except BaseException:
        lock.close()
        raise
    return lock


def release_microphone(lock: TextIO | None) -> None:
    if lock is not None:
        lock.close()
