# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Receiver-owned, positive-only PD transport receipts."""

import hashlib
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from collections.abc import Iterator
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
                receipt = journal.execute(
                    "SELECT 1 FROM terminal "
                    "WHERE transfer=? AND producer=? AND request=?",
                    (transfer_id, producer_epoch, request_id),
                ).fetchone()
        except sqlite3.Error:
            logger.exception("PD terminal receipt could not be read")
            return False
        return receipt is not None

    def discard(
        self, transfer_id: str, producer_epoch: str, request_id: str
    ) -> None:
        try:
            with self._connect() as journal, journal:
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
