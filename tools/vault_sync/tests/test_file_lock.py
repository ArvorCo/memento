import builtins
import importlib
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools.vault_sync import file_lock


class FakeMsvcrt(SimpleNamespace):
    """Byte-range locking as Windows does it: a second lock on a locked range fails."""

    LK_NBLCK, LK_UNLCK = 2, 0

    def __init__(self):
        super().__init__(locked=False, refusals=0, on_refusal=lambda: None)

    def locking(self, _descriptor, mode, _length):
        if mode == self.LK_UNLCK:
            self.locked = False
        elif self.locked:
            self.refusals += 1
            self.on_refusal()
            raise PermissionError("locked")
        else:
            self.locked = True


class FileLockTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "worker.lock"

    def on_windows(self, msvcrt):
        return patch.multiple(file_lock, fcntl=None, msvcrt=msvcrt, RETRY_SECONDS=0)

    def test_second_holder_is_refused_and_the_lock_is_released(self):
        with (
            file_lock.exclusive_lock(self.path),
            self.assertRaises(BlockingIOError),
            file_lock.exclusive_lock(self.path, wait=False),
        ):
            self.fail("both hold the lock")
        with file_lock.exclusive_lock(self.path, wait=False):
            pass

    def test_waits_for_the_other_holder(self):
        done = []
        with file_lock.exclusive_lock(self.path):
            waiter = threading.Thread(target=self._append_when_locked, args=(done,))
            waiter.start()
            waiter.join(0.2)
            self.assertEqual(done, [])
        waiter.join(10)
        self.assertEqual(done, ["locked"])

    def _append_when_locked(self, done):
        with file_lock.exclusive_lock(self.path):
            done.append("locked")

    def test_windows_refuses_or_waits_and_releases_after_an_error(self):
        msvcrt = FakeMsvcrt()
        with self.on_windows(msvcrt):
            with self.assertRaises(ValueError), file_lock.exclusive_lock(self.path):
                with self.assertRaises(BlockingIOError), file_lock.exclusive_lock(self.path, wait=False):
                    self.fail("both hold the lock")
                raise ValueError
            self.assertFalse(msvcrt.locked)

            msvcrt.locked = True
            msvcrt.on_refusal = lambda: setattr(msvcrt, "locked", msvcrt.refusals < 3)
            with file_lock.exclusive_lock(self.path):
                self.assertEqual((msvcrt.locked, msvcrt.refusals), (True, 3))

    def test_modules_that_lock_load_without_fcntl(self):
        real_import = builtins.__import__

        def without_fcntl(name, *args, **kwargs):
            if name == "fcntl":
                raise ImportError(name)
            return real_import(name, *args, **kwargs)

        self.addCleanup(importlib.reload, file_lock)
        with patch("builtins.__import__", without_fcntl):
            importlib.reload(file_lock)
            self.assertIsNone(file_lock.fcntl)
            for module in ("vs_corpus", "vs_orphans"):
                importlib.reload(importlib.import_module(f"tools.vault_sync.{module}"))


if __name__ == "__main__":
    unittest.main()
