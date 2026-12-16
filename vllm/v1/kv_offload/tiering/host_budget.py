# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Cross-process byte admission for secondary-tier transfers."""

import errno
import fcntl
import hashlib
import os
import threading
import uuid
from contextlib import nullcontext
from pathlib import Path


class RankByteLease:
    __slots__ = ("_budget", "nbytes")

    def __init__(self, budget: "RankByteBudget", nbytes: int) -> None:
        self._budget = budget
        self.nbytes = nbytes

    def release(self) -> None:
        self._budget.release(self)


class RankByteBudget:
    """A fixed share of a host transfer limit for one engine process."""

    def __init__(self, capacity_bytes: int, *, owner_serialized: bool = False) -> None:
        if capacity_bytes <= 0:
            raise ValueError("Rank byte budget must be positive")
        self.capacity_bytes = capacity_bytes
        # A DP1 transfer-only pool is entered under its tier manager's
        # ownership lock. Lease methods never run on the SDK worker.
        self._lock = nullcontext() if owner_serialized else threading.Lock()
        self._remaining = capacity_bytes
        self._leases: set[RankByteLease] = set()
        self._closed = False

    def reserve(self, nbytes: int, *, reserve_bytes: int = 0) -> RankByteLease | None:
        if reserve_bytes < 0:
            raise ValueError("Reserved capacity must be non-negative")
        with self._lock:
            if self._closed or not 0 < nbytes <= self._remaining - reserve_bytes:
                return None
            lease = RankByteLease(self, nbytes)
            self._leases.add(lease)
            self._remaining -= nbytes
            return lease

    def release(self, lease: RankByteLease) -> None:
        with self._lock:
            if lease in self._leases:
                self._leases.remove(lease)
                self._remaining += lease.nbytes

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._leases.clear()
            self._remaining = self.capacity_bytes


class HostByteLease:
    __slots__ = ("_budget", "_fd", "_path", "nbytes", "released")

    def __init__(
        self,
        budget: "HostByteBudget",
        fd: int,
        path: Path,
        nbytes: int,
    ) -> None:
        self._budget = budget
        self._fd = fd
        self._path = path
        self.nbytes = nbytes
        self.released = False

    def release(self) -> None:
        if not self.released:
            self._budget.release(self)


class HostByteBudget:
    """Share an in-flight byte limit through a host IPC namespace.

    Each live lease owns an exclusive ``flock``. The kernel releases that lock
    when its process exits, so a later admission can remove stale lease files
    without relying on PIDs, which can be namespaced or reused.
    """

    def __init__(
        self,
        name: str,
        capacity_bytes: int,
        root: str | os.PathLike[str] = "/dev/shm",
    ) -> None:
        if not name or capacity_bytes <= 0:
            raise ValueError("Host byte budget requires a name and positive capacity")
        budget_id = hashlib.sha256(name.encode()).hexdigest()[:24]
        self.capacity_bytes = capacity_bytes
        self._path = Path(root) / f"vllm-eic-budget-{budget_id}"
        self._path.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._gate_fd = os.open(
            self._path / "gate.lock",
            os.O_RDWR | os.O_CREAT | os.O_CLOEXEC,
            0o600,
        )
        self._leases: set[HostByteLease] = set()
        try:
            with self._gate():
                self._reap_and_measure()
                limit_path = self._path / "capacity"
                existing = self._read_int(limit_path)
                if existing is not None and existing != capacity_bytes:
                    raise ValueError(
                        "Host byte budget capacity cannot change while "
                        "the shared budget exists"
                    )
                self._write_int(limit_path, capacity_bytes)
        except BaseException:
            os.close(self._gate_fd)
            raise

    class _Gate:
        def __init__(self, fd: int) -> None:
            self._fd = fd

        def __enter__(self) -> None:
            fcntl.flock(self._fd, fcntl.LOCK_EX)

        def __exit__(self, *_args: object) -> None:
            fcntl.flock(self._fd, fcntl.LOCK_UN)

    def _gate(self) -> _Gate:
        return self._Gate(self._gate_fd)

    @staticmethod
    def _read_int(path: Path) -> int | None:
        try:
            return int(path.read_text())
        except FileNotFoundError:
            return None

    @staticmethod
    def _write_int(path: Path, value: int) -> None:
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
        tmp.write_text(str(value))
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)

    def _reap_and_measure(self) -> int:
        usage = 0
        for path in self._path.glob("lease-*"):
            try:
                fd = os.open(path, os.O_RDWR | os.O_CLOEXEC)
            except FileNotFoundError:
                continue
            try:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN):
                        raise
                    os.lseek(fd, 0, os.SEEK_SET)
                    raw = os.read(fd, 64)
                    usage += int(raw)
                else:
                    path.unlink(missing_ok=True)
            finally:
                os.close(fd)
        return usage

    def reserve(self, nbytes: int, *, reserve_bytes: int = 0) -> HostByteLease | None:
        if reserve_bytes < 0:
            raise ValueError("Reserved capacity must be non-negative")
        if nbytes <= 0 or nbytes > self.capacity_bytes:
            return None
        with self._gate():
            usage = self._reap_and_measure()
            if usage + nbytes + reserve_bytes > self.capacity_bytes:
                return None
            path = self._path / f"lease-{uuid.uuid4().hex}"
            fd = os.open(
                path,
                os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC,
                0o600,
            )
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                os.write(fd, str(nbytes).encode())
                os.fsync(fd)
            except BaseException:
                os.close(fd)
                path.unlink(missing_ok=True)
                raise
            lease = HostByteLease(self, fd, path, nbytes)
            self._leases.add(lease)
            return lease

    def release(self, lease: HostByteLease) -> None:
        if lease._budget is not self:
            raise ValueError("Host byte lease belongs to another budget")
        with self._gate():
            if lease.released:
                return
            lease.released = True
            self._leases.discard(lease)
            os.close(lease._fd)
            lease._path.unlink(missing_ok=True)

    def close(self) -> None:
        for lease in tuple(self._leases):
            lease.release()
        os.close(self._gate_fd)
