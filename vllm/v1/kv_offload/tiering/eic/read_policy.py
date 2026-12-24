# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bound a v5 promotion by the cost of recomputing its usable prefix."""

from dataclasses import dataclass

_STALL = 0.30


@dataclass
class ReadCost:
    recompute_tokens_per_second: int
    page_bytes: int
    ranks: int
    readers: int
    batch: int
    timeout_ms: int
    bytes_per_second: float = 900_000_000
    measured: bool = False

    def budgets(
        self, pages: int, reusable_tokens: int, pending: int
    ) -> tuple[float, float]:
        """Return scheduler patience and the SDK budget, in seconds from submit."""
        queued = max(pending + 1 - self.readers, 0) / self.readers
        size = pages * self.page_bytes
        one_batch = pages <= self.batch
        io = (0.01 if one_batch else 0.10) + size / self.bytes_per_second * (1 + queued)
        # PCP fetches one host copy, but restores it on every GPU. Reserve the
        # bounded replay tail rather than charging all hit tokens as saved work.
        economic = (
            0.65 * reusable_tokens - 134
        ) / self.recompute_tokens_per_second - size * self.ranks / 40_000_000_000
        hard = min(economic, (self.timeout_ms or 60_000) / 1000)
        if io > hard:
            return 0.0, 0.0
        return min(2.75 * io + (0.05 if one_batch else 0.0), hard), hard

    def observe(self, nbytes: int, seconds: float) -> None:
        if nbytes >= 16 * self.page_bytes and seconds > 0:
            sample = nbytes / seconds
            self.bytes_per_second = (
                0.75 * self.bytes_per_second + 0.25 * sample
                if self.measured
                else sample
            )
            self.measured = True


@dataclass
class ReadProgress:
    started_at: float
    economic_deadline: float | None
    recovery_window: tuple[float, float] | None
    staged: int = 0
    last_verified_at: float = 0.0
    recovered_gap: float = 0.0

    def mark_verified(self, now: float) -> None:
        """Record progress under the job lock, excluding initial queue latency."""
        if self.last_verified_at:
            self.recovered_gap = max(self.recovered_gap, now - self.last_verified_at)
        self.last_verified_at = now

    def retry_at(
        self, now: float, total: int, verified: int, *, running: bool = False
    ) -> float | None:
        """Keep useful in-flight reads inside their original economic budget."""
        staged = self.staged
        # A missing first batch leaves the contiguous prefix empty even
        # when most pages passed validation. Use those pages as evidence
        # of progress only; they cannot be published across a gap.
        has_progress = verified > 0 or 2 * staged > total
        if self.recovery_window is not None and 2 * verified <= total:
            soft, hard = self.recovery_window
            until = soft + min(soft - self.started_at, _STALL)
            if not has_progress:
                # A shared storage stall can delay all first batches together.
                # Only an executing read may wait once without positive evidence.
                # Reserve at least half its original economic budget for recovery.
                if (
                    running
                    and now < until
                    and until - self.started_at <= (hard - self.started_at) / 2
                ):
                    return until
                return None
            # Only a minority is usable. A retrying SDK batch can block an
            # otherwise fast read. Reserve the projected service time of
            # missing pages at the verified rate, using only observations
            # from this job. Charge the whole wait to the remaining prefix.
            if verified <= staged < total and self.last_verified_at > self.started_at:
                elapsed = self.last_verified_at - self.started_at
                remaining = elapsed * (total - staged) / staged
                marginal = (hard - self.started_at) * (total - verified) / total
                # Anchor at the original soft limit. Neither another poll
                # nor another successful batch can reset this window.
                if now < until and until + remaining <= self.started_at + marginal:
                    return until

        if self.economic_deadline is None or total < 2048 or not verified:
            return None
        remaining_seconds = (now - self.started_at) * (total - verified) / verified
        if now + remaining_seconds >= self.economic_deadline:
            return None
        stall = _STALL
        if 2 * verified > total:
            allowance = self.recovered_gap
            if verified < staged < total:
                # Parallel lanes have already verified pages behind a gap.
                # Allow one remaining service time at the observed rate,
                # anchored at the last successful batch, never at poll time.
                elapsed = self.last_verified_at - self.started_at
                service = elapsed * (total - staged) / staged
                allowance = max(allowance, stall + service)
            # Never expose pages beyond the contiguous prefix. Bound the
            # wait by its remaining value and one extra stall interval.
            marginal = (
                (self.economic_deadline - self.started_at) * (total - verified) / total
            )
            stall = max(stall, min(allowance, marginal, 2 * stall))
        until = min(self.economic_deadline, self.last_verified_at + stall)
        return until if now < until else None
