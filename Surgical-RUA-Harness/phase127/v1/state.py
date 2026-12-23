"""Immutable attempt directories in the private CPU demo sandbox."""
import fcntl
import hashlib
import json
import os
import stat
import tempfile
from contextlib import contextmanager

from .contracts import SCHEMA_VERSION, directories, guard_queue, read_bytes, safe_path


MAX_ATTEMPTS = 2


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


@contextmanager
def locked(root):
    """One nonblocking local writer per demo directory. Closing releases flock."""
    lock_path = safe_path(guard_queue(root), "mock_gpu.lock")
    flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(lock_path, flags, 0o600), "r+b") as f:
        info = os.fstat(f.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("invalid mock lock")
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield info.st_ino


def _publish(folder, name, data):
    """Adjacent temporary file + rename. Only called under the per-demo flock."""
    dest = safe_path(guard_queue(folder), name)
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as out:
        try:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
            os.replace(out.name, dest)
        except BaseException:
            os.unlink(out.name)
            raise
    return dest


class BadCache(ValueError):
    """A completion receipt exists but its evidence is inconsistent."""


class Entry:
    """A cache identity owns immutable attempts. Never modify another attempt."""

    def __init__(self, root, key):
        self.key = key
        self.folder = safe_path(guard_queue(root), "job-" + key)
        self.folder.mkdir(mode=0o700, exist_ok=True)
        directories(self.folder)
        self.count = 0
        self.result_path = None

    def _state(self, status):
        return dict(schema_version=SCHEMA_VERSION, key=self.key,
                    attempt=self.count, status=status)

    def _receipt(self, result):
        return encode(dict(**self._state("success"), result_sha256=digest(result)))

    def restore(self, issues):
        """Only a matching triple of success state, result and receipt is reusable."""
        for i in range(1, MAX_ATTEMPTS + 1):
            folder = safe_path(self.folder, f"try-{i}")
            if not folder.exists():
                return None
            directories(folder)
            self.count = i
            receipt = safe_path(folder, "complete.json")
            if not receipt.exists():
                issues.append(f"{folder.name} {self.key}: no receipt, not reused")
                continue
            state = safe_path(folder, "state.json")
            result = safe_path(folder, "result.json")
            try:
                value = json.loads(read_bytes(result, limit=1024))
                if (type(value) is not int
                        or read_bytes(state, limit=1024) != encode(self._state("success"))
                        or read_bytes(receipt, limit=1024) != self._receipt(value)):
                    raise ValueError("invalid value, state or digest")
            except (ValueError, OSError, RecursionError) as exc:
                raise BadCache(f"bad cache retained at {folder}: {exc}") from exc
            self.result_path = result
            return value
        return None

    def begin(self):
        self.count += 1
        self.attempt = safe_path(self.folder, f"try-{self.count}")
        self.attempt.mkdir(mode=0o700)
        _publish(self.attempt, "running.json", encode(self._state("running")))

    def stop(self, status):
        _publish(self.attempt, "state.json", encode(self._state(status)))

    def save(self, value, partial=False):
        data = encode(value)
        if partial:
            # Preserve a truncated staged write as evidence, never publish a result.
            _publish(self.attempt, "result.partial", data[:len(data) // 2])
            self.stop("interrupted")
            return
        self.result_path = _publish(self.attempt, "result.json", data)
        self.stop("success")
        _publish(self.attempt, "complete.json", self._receipt(value))
