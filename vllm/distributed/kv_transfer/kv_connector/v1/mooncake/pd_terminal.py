# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Receiver-owned, positive-only PD transport receipts."""

import hashlib
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


class PDTerminalJournal:
    def __init__(self, directory: Path, owner_epoch: str):
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        owner_key = hashlib.sha256(owner_epoch.encode()).hexdigest()
        self.path = directory / f"{owner_key}.sqlite3"
        with self._connect() as journal, journal:
            journal.execute("""
                CREATE TABLE IF NOT EXISTS terminal (
                    transfer TEXT NOT NULL,
                    producer TEXT NOT NULL,
                    request TEXT NOT NULL,
                    PRIMARY KEY (transfer, producer, request)
                ) WITHOUT ROWID
            """)

            journal.executescript("""
                CREATE TABLE IF NOT EXISTS cancelled (
                    transfer TEXT NOT NULL,
                    producer TEXT NOT NULL,
                    request TEXT NOT NULL,
                    PRIMARY KEY (transfer, producer, request)
                ) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS writer_grant (
                    transfer TEXT NOT NULL,
                    producer TEXT NOT NULL,
                    request TEXT NOT NULL,
                    attempt TEXT NOT NULL,
                    writer TEXT NOT NULL,
                    token TEXT NOT NULL UNIQUE,
                    region_digest TEXT NOT NULL,
                    completed INTEGER NOT NULL DEFAULT 0 CHECK(completed IN (0, 1)),
                    PRIMARY KEY (transfer, producer, request, writer)
                ) WITHOUT ROWID;
                """)

    def grant_writers(
        self,
        transfer_id: str,
        producer_epoch: str,
        request_id: str,
        attempt: str,
        region_digest: str,
        writer_tokens: Mapping[str, str],
    ) -> None:
        """Bind the complete writer set before exposing the destination."""
        if not writer_tokens or not attempt or not region_digest:
            raise ValueError(
                "A terminal grant requires writers, attempt and destination"
            )
        if not all(writer and token for writer, token in writer_tokens.items()):
            raise ValueError("A terminal grant requires nonempty writer identities")
        key = (transfer_id, producer_epoch, request_id)
        expected = set(writer_tokens.items())
        with self._connect() as journal, journal:
            journal.execute("BEGIN IMMEDIATE")
            rows = journal.execute(
                "SELECT writer, token, attempt, region_digest FROM writer_grant "
                "WHERE transfer=? AND producer=? AND request=?",
                key,
            ).fetchall()
            if rows:
                if (
                    {(writer, token) for writer, token, _, _ in rows} != expected
                    or any(row[2:] != (attempt, region_digest) for row in rows)
                ):
                    raise ValueError("The terminal grant already binds another write")
                return
            journal.executemany(
                "INSERT INTO writer_grant "
                "(transfer, producer, request, attempt, writer, token, region_digest) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                [(*key, attempt, writer, token, region_digest)
                 for writer, token in writer_tokens.items()],
            )

    def record_writer_success(self, token: str) -> bool:
        """Consume a completion token provisioned to exactly one writer."""
        with self._connect() as journal, journal:
            cursor = journal.execute(
                "UPDATE writer_grant SET completed=1 WHERE token=?", (token,)
            )
            return cursor.rowcount == 1

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=0.25)) as journal:
            journal.execute("PRAGMA synchronous=FULL")
            yield journal

    def record_success(
        self, transfer_id: str, producer_epoch: str, request_id: str
    ) -> None:
        try:
            with self._connect() as journal, journal:
                journal.execute(
                    "INSERT OR IGNORE INTO terminal VALUES (?, ?, ?)",
                    (transfer_id, producer_epoch, request_id),
                )
        except sqlite3.Error:
            logger.exception("PD terminal receipt could not be persisted")

    def has_success(
        self, transfer_id: str, producer_epoch: str, request_id: str
    ) -> bool:
        try:
            with self._connect() as journal:
                key = (transfer_id, producer_epoch, request_id)
                granted, completed = journal.execute(
                    "SELECT COUNT(*), COALESCE(SUM(completed), 0) FROM writer_grant "
                    "WHERE transfer=? AND producer=? AND request=?",
                    key,
                ).fetchone()
                if granted:
                    return completed == granted
                receipt = journal.execute(
                    "SELECT 1 FROM terminal "
                    "WHERE transfer=? AND producer=? AND request=?",
                    (transfer_id, producer_epoch, request_id),
                ).fetchone()
        except sqlite3.Error:
            logger.exception("PD terminal receipt could not be read")
            return False
        return receipt is not None

    def record_cancel(
        self, transfer_id: str, producer_epoch: str, request_id: str
    ) -> None:
        """Signal the receiver only after the scheduler has fenced this request."""
        try:
            with self._connect() as journal, journal:
                journal.execute(
                    "INSERT OR IGNORE INTO cancelled VALUES (?, ?, ?)",
                    (transfer_id, producer_epoch, request_id),
                )
        except sqlite3.Error:
            logger.exception("Could not signal a fenced PD cancellation")

    def cancelled_and_complete(
        self, transfer_id: str, producer_epoch: str, request_id: str, token: str
    ) -> bool:
        """Require this exact grant and all writers in the same snapshot."""
        try:
            with self._connect() as journal:
                row = journal.execute(
                    "SELECT MIN(completed), MAX(token=?) FROM writer_grant "
                    "JOIN cancelled USING (transfer, producer, request) "
                    "WHERE transfer=? AND producer=? AND request=?",
                    (token, transfer_id, producer_epoch, request_id),
                ).fetchone()
                return row == (1, 1)
        except sqlite3.Error:
            logger.exception("Could not read PD cancellation")
            return False

    def discard(
        self, transfer_id: str, producer_epoch: str, request_id: str
    ) -> None:
        try:
            with self._connect() as journal, journal:
                journal.execute(
                    "DELETE FROM cancelled "
                    "WHERE transfer=? AND producer=? AND request=?",
                    (transfer_id, producer_epoch, request_id),
                )
                journal.execute(
                    "DELETE FROM writer_grant "
                    "WHERE transfer=? AND producer=? AND request=?",
                    (transfer_id, producer_epoch, request_id),
                )
                journal.execute(
                    "DELETE FROM terminal "
                    "WHERE transfer=? AND producer=? AND request=?",
                    (transfer_id, producer_epoch, request_id),
                )
        except sqlite3.Error:
            logger.exception("Settled PD terminal receipt could not be deleted")


def make_pd_terminal_journal(config: "VllmConfig") -> PDTerminalJournal | None:
    transfer = config.kv_transfer_config
    if transfer is None:
        return None
    directory = transfer.kv_connector_extra_config.get("pd_terminal_journal")
    if directory is None:
        return None
    parallel = config.parallel_config
    if (
        transfer.kv_connector != "MooncakeConnector"
        or transfer.kv_role != "kv_consumer"
        or parallel.tensor_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
    ):
        raise ValueError("PD terminal journals require one Mooncake worker per owner")
    if not isinstance(directory, str) or not Path(directory).is_absolute():
        raise ValueError("PD terminal journal requires an absolute directory")
    return PDTerminalJournal(Path(directory), transfer.engine_id)
