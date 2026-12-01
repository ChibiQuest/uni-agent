"""Gateway-local lifecycle and live trajectory checkpoints.

All mutations run on one asyncio loop. Checkpoints own the actual partial output;
they are NOT durable snapshots, Claude JSONL files, or sandbox snapshots.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4


class RolloutStopped(RuntimeError):
    pass


@dataclass
class LiveCheckpoint:
    checkpoint_id: str
    request_id: str
    prompt_ids: list[int]
    sampling_params: dict[str, Any]
    output: Any
    segments: list[dict[str, int]] = field(default_factory=list)


@dataclass
class RolloutRecord:
    rollout_id: str
    paused: bool = False
    paused_at: float | None = None
    terminal: str | None = None
    reason: str | None = None
    oldest_version: int | None = None
    active: int = 0
    checkpoints: dict[str, LiveCheckpoint] = field(default_factory=dict)
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    stopped: asyncio.Event = field(default_factory=asyncio.Event)
    pause_timer: asyncio.TimerHandle | None = None
    tasks: set[asyncio.Task] = field(default_factory=set)


class TrajectoryLifecycleManager:
    """Live same-owner state; generation pause does not mean tool suspension."""

    def __init__(self, *, pause_timeout_s=900.0, max_policy_lag=2, drain_timeout_s=60.0):
        if pause_timeout_s <= 0 or drain_timeout_s <= 0:
            raise ValueError("pause/drain timeouts must be positive")
        if type(max_policy_lag) is not int or max_policy_lag < 0:
            raise ValueError("max_policy_lag must be a non-negative integer")
        self.pause_timeout_s = float(pause_timeout_s)
        self.drain_timeout_s = float(drain_timeout_s)
        self.max_policy_lag = max_policy_lag
        self.ready_version: int | None = None
        self.epoch = 0
        self.global_paused = True  # Explicit ready publication required.
        self.global_paused_at = time.monotonic()
        self.records: dict[str, RolloutRecord] = {}
        self._activity = asyncio.Event()
        self.sandboxes = None

    def create(self, rollout_id: str) -> None:
        if rollout_id in self.records:
            raise ValueError(f"duplicate rollout {rollout_id}")
        record = self.records[rollout_id] = RolloutRecord(rollout_id)
        if self.global_paused:
            self._arm_timeout(record, self.global_paused_at)

    def _arm_timeout(self, record, since):
        if record.pause_timer is None:
            record.paused_at = since
            remaining = max(0, self.pause_timeout_s - (time.monotonic() - since))
            record.pause_timer = asyncio.get_running_loop().call_later(
                remaining, self.cancel, record.rollout_id, "pause_timeout"
            )

    def _disarm_timeout(self, record):
        if record.pause_timer is not None:
            record.pause_timer.cancel()
            record.pause_timer = None
        record.paused_at = None

    def pause(self, rollout_id: str | None = None) -> list[dict]:
        if rollout_id is None:
            if not self.global_paused:
                self.epoch += 1
                self.global_paused = True
                self.global_paused_at = time.monotonic()
            records = list(self.records.values())
        else:
            records = [self.records[rollout_id]]
            records[0].paused = True
        for record in records:
            if not record.terminal:
                self._arm_timeout(record, self.global_paused_at if rollout_id is None else time.monotonic())
                record.changed.set()
        return [self.status(r.rollout_id) for r in records]

    def resume(self, version: int, rollout_id: str | None = None) -> list[dict]:
        if type(version) is not int or version < 0:
            raise ValueError("ready version must be a non-negative integer")
        if self.ready_version is not None and version < self.ready_version:
            raise ValueError("cannot publish an older policy version")
        if rollout_id is None:
            self.ready_version = version
            self.global_paused = False
            records = list(self.records.values())
        else:
            if self.global_paused or version != self.ready_version:
                raise ValueError("individual resume requires the current globally ready version")
            records = [self.records[rollout_id]]
            records[0].paused = False
        for record in records:
            if record.oldest_version is not None and version - record.oldest_version > self.max_policy_lag:
                self.cancel(record.rollout_id, "policy_lag_exceeded")
            if not record.paused:
                self._disarm_timeout(record)
            record.changed.set()
        return [self.status(r.rollout_id) for r in records]

    async def admitted(self, rollout_id: str) -> tuple[int, int]:
        record = self.records[rollout_id]
        while True:
            record.changed.clear()
            if record.terminal:
                raise RolloutStopped(record.reason or record.terminal)
            if not self.global_paused and not record.paused:
                assert self.ready_version is not None
                if record.oldest_version is not None:
                    if self.ready_version - record.oldest_version > self.max_policy_lag:
                        self.cancel(rollout_id, "policy_lag_exceeded")
                        continue
                return self.ready_version, self.epoch
            await record.changed.wait()

    def checkpoint(self, rollout_id, prompt_ids, sampling_params, output):
        record = self.records[rollout_id]
        checkpoint_id = uuid4().hex
        checkpoint = LiveCheckpoint(checkpoint_id, rollout_id, list(prompt_ids), dict(sampling_params), output)
        record.checkpoints[checkpoint_id] = checkpoint
        return checkpoint

    def observe(self, rollout_id, version: int):
        record = self.records[rollout_id]
        record.oldest_version = version if record.oldest_version is None else min(record.oldest_version, version)

    def cancel(self, rollout_id: str, reason="cancelled") -> dict:
        record = self.records[rollout_id]
        if record.terminal is None:
            record.terminal = "CANCELLED"
            record.reason = reason
            self._disarm_timeout(record)
            record.stopped.set()
            record.changed.set()
        return self.status(rollout_id)

    async def wait_failure(self, rollout_id: str) -> str | None:
        record = self.records[rollout_id]
        await record.stopped.wait()
        return record.reason

    def finish(self, rollout_id: str):
        record = self.records.pop(rollout_id, None)
        if record is not None:
            record.terminal = record.terminal or "COMPLETED"
            for task in record.tasks:
                if task is not asyncio.current_task():
                    task.cancel()
            self._disarm_timeout(record)
            record.stopped.set()
            record.changed.set()
            self._activity.set()

    def activity(self, rollout_id: str, delta: int):
        if rollout_id in self.records:
            self.records[rollout_id].active += delta
        self._activity.set()

    async def wait_drained(self):
        """Called AFTER vLLM abort; never claim checkpoint-ready before output arrives."""
        async with asyncio.timeout(self.drain_timeout_s):
            while any(record.active for record in self.records.values()):
                self._activity.clear()
                await self._activity.wait()
        return self.status_all()

    def status(self, rollout_id: str) -> dict:
        record = self.records[rollout_id]
        paused = self.global_paused or record.paused
        status = record.terminal or (
            "PAUSE_REQUESTED"
            if paused and record.active
            else "GENERATION_PAUSED"
            if paused
            else "GENERATING"
            if record.active
            else "RUNNING_AGENT"
        )
        result = {
            "rollout_id": rollout_id,
            "status": status,
            "checkpoint_ids": list(record.checkpoints),
            "ready_version": self.ready_version,
            "oldest_behavior_version": record.oldest_version,
            "reason": record.reason,
            "active_generations": record.active,
            "confirmed_partial_tokens": sum(len(c.output.token_ids) for c in record.checkpoints.values()),
            "environment_quiescent": False,
        }
        if self.sandboxes is not None:
            result.update(self.sandboxes.status(rollout_id))
        return result

    def status_all(self):
        return [self.status(key) for key in self.records]
