"""Exclusive lock between processes, on POSIX systems and on Windows."""

import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None

try:
    import msvcrt
except ImportError:  # POSIX
    msvcrt = None

RETRY_SECONDS = 0.1


def _acquire_on_windows(descriptor: int, wait: bool) -> None:
    while True:
        try:
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
            return
        except OSError as error:
            if not wait:
                raise BlockingIOError("the lock is held by another process") from error
            time.sleep(RETRY_SECONDS)


@contextmanager
def exclusive_lock(path: Path, *, wait: bool = True) -> Iterator[None]:
    """Hold `path` locked. With `wait=False`, raise `BlockingIOError` when it is taken."""
    with path.open("a+b") as handle:
        if fcntl is not None:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
            yield
            return
        # Windows locks a byte range from the current position, so every process must use the same one.
        handle.seek(0)
        _acquire_on_windows(handle.fileno(), wait)
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
