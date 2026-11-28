"""Atomic native File writes with restart cleanup of abandoned staging."""

import fcntl
import os
import re
from pathlib import Path
from uuid import uuid4

_STAGED_NAME = re.compile(r"[0-9a-f]{32}\.tmp")


class FileWriteStaging:
    def __init__(self, file_path: str):
        self.directory = Path(file_path) / ".dsv41-staging"
        self.directory.mkdir(exist_ok=True)
        self._guard = self.directory / ".creation-lock"
        self._cleanup_pending = True
        with self._guard.open("a") as guard:
            self._try_cleanup(guard)

    def _try_cleanup(self, guard):
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return

        self._cleanup_pending = False
        for path in self.directory.iterdir():
            if (
                not _STAGED_NAME.fullmatch(path.name)
                or path.is_symlink()
                or not path.is_file()
            ):
                continue
            try:
                with path.open("r+b") as candidate:
                    fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    path.unlink(missing_ok=True)
            except FileNotFoundError:
                continue
            except BlockingIOError:
                self._cleanup_pending = True

    def replace(self, destination: str, contents) -> None:
        """Write through the locked descriptor and keep its lock through rename."""
        path = self.directory / (uuid4().hex + ".tmp")
        output = None
        try:
            with self._guard.open("a") as guard:
                if self._cleanup_pending:
                    self._try_cleanup(guard)
                # Keep the creation guard until the visible file is locked.
                fcntl.flock(guard, fcntl.LOCK_SH)
                output = path.open("xb")
                fcntl.flock(output, fcntl.LOCK_EX)
            output.write(contents)
            output.flush()
            os.replace(path, destination)
        except BaseException:
            if output is not None:
                path.unlink(missing_ok=True)
            raise
        finally:
            if output is not None:
                output.close()
