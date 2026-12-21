"""Freeze managed sandbox VMs after native model requests reach their barrier."""

import asyncio
import contextlib
import json
import logging
import math
import shlex
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


def emit(event, **fields):
    logger.info("%s %s", event, fields)


PROCESS_CENSUS = """import json,pathlib
items = {}
for path in pathlib.Path('/proc').glob('[0-9]*/stat'):
    try:
        fields = path.read_text().rsplit(')', 1)[1].split()
        pid = path.parent.name
        if fields[0] != 'Z':
            items[pid] = {'key': pid + ':' + fields[19]}
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        continue
print(json.dumps(items))
"""


async def process_census(client):
    result = await client.commands.run(
        "exec " + shlex.join(["python3", "-c", PROCESS_CENSUS]),
        user="root",
        timeout=15,
    )
    if result.exit_code:
        raise RuntimeError("Cannot confirm sandbox process activity")
    return json.loads(result.stdout)


async def wait_registered_command(
    client, handle, session, sandbox_id, *, relay_signal_path=None, runtime_timeout=3600
):
    """Reconnect result transport to the original PID, never rerun the command."""
    owner, rollout_id = session.lifecycle_owner, session.session_id

    async def rpc(operation, **kwargs):
        return await owner.lifecycle_control.remote(operation, session_id=rollout_id, **kwargs)

    completed = False
    registered = False
    waiting = change = None
    sequence = 0
    pid = handle.pid
    stdout_prefix = stderr_prefix = ""
    try:
        await rpc(
            "sandbox_register",
            sandbox_id=sandbox_id,
            agent_pid=pid,
            relay_signal_path=relay_signal_path,
            runtime_timeout=runtime_timeout,
        )
        registered = True
        waiting = asyncio.create_task(handle.wait())
        change = asyncio.ensure_future(rpc("sandbox_wait", sequence=sequence))
        while True:
            pending = [task for task in (waiting, change) if task is not None]
            done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            if change in done and waiting not in done:
                notice = change.result()
                if notice is None or notice["state"] in ("FAILED", "DETACHED"):
                    raise RuntimeError("Sandbox lifecycle ended while agent command was running")
                sequence = notice["sequence"]
                if notice["state"] == "PAUSING":
                    if waiting is not None:
                        # Closing the SDK event iterator is required; cancelling
                        # wait() alone can leave the HTTP stream alive at snapshot.
                        await handle.disconnect()
                        waiting.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await waiting
                        stdout_prefix += handle.stdout or ""
                        stderr_prefix += handle.stderr or ""
                        waiting = None
                    await rpc("sandbox_stream_quiet", sequence=sequence)
                elif notice["state"] == "RECONNECTING" and waiting is None:
                    handle = await client.commands.connect(pid, timeout=0)
                    waiting = asyncio.create_task(handle.wait())
                    await rpc("sandbox_stream_ready", sequence=sequence)
                change = asyncio.ensure_future(rpc("sandbox_wait", sequence=sequence))
            if waiting is not None and waiting in done:
                # A transport error without a confirmed pause is a task failure.
                from e2b import CommandExitException

                try:
                    result = waiting.result()
                    completed = True
                except CommandExitException as exc:
                    completed = True
                    exc.stdout = stdout_prefix + (exc.stdout or "")
                    exc.stderr = stderr_prefix + (exc.stderr or "")
                    raise
                # AgentENV reconnect starts at the current output cursor rather
                # than replaying history. Preserve every earlier transport chunk.
                result.stdout = stdout_prefix + (result.stdout or "")
                result.stderr = stderr_prefix + (result.stderr or "")
                return result
    finally:
        with contextlib.suppress(Exception):
            await handle.disconnect()
        for pending in (waiting, change):
            if pending is not None:
                pending.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await pending
        if registered and completed:
            await asyncio.shield(rpc("sandbox_unregister", completed=True))


@dataclass
class SandboxLease:
    sandbox_id: str
    client: object
    agent_pid: int
    agent_key: str
    relay_signal_path: str | None = None
    runtime_timeout: int = 3600
    state: str = "RUNNING"
    sequence: int = 0
    completed: bool = False
    pause_attempted: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    changed: asyncio.Condition = field(default_factory=asyncio.Condition)
    stream_quiet: asyncio.Event = field(default_factory=asyncio.Event)
    stream_ready: asyncio.Event = field(default_factory=asyncio.Event)


class SandboxPauseCoordinator:
    def __init__(self, lifecycle, *, connect=None, census=process_census, timeout=90):
        self.lifecycle = lifecycle
        self.connect = connect or self._connect
        self.census = census
        self.timeout = timeout
        self.leases = {}
        self.launches = set()
        self.failed_launches = set()
        self.launch_changed = asyncio.Event()
        self.registering = set()

    @staticmethod
    async def _connect(sandbox_id):
        from e2b import AsyncSandbox

        return await AsyncSandbox.connect(sandbox_id)

    async def _state(self, lease, state):
        async with lease.changed:
            lease.state = state
            lease.sequence += 1
            lease.changed.notify_all()

    async def register(
        self, rollout_id, *, sandbox_id, agent_pid, relay_signal_path=None, runtime_timeout=3600
    ):
        if not math.isfinite(runtime_timeout) or runtime_timeout <= 0:
            raise ValueError("Sandbox runtime timeout must be positive and finite")
        if rollout_id not in self.lifecycle.records:
            raise KeyError(rollout_id)
        if rollout_id in self.leases or rollout_id in self.registering:
            raise ValueError("A sandbox is already registered for this rollout")
        self.registering.add(rollout_id)
        try:
            client = await self.connect(sandbox_id)
            processes = await self.census(client)
            agent = processes.get(str(agent_pid))
            if not agent:
                raise RuntimeError("Cannot identify the sandbox agent process")
            record = self.lifecycle.records.get(rollout_id)
            if record is None or record.terminal:
                raise RuntimeError("Rollout ended during sandbox registration")
            self.leases[rollout_id] = SandboxLease(
                sandbox_id,
                client,
                agent_pid,
                agent["key"],
                relay_signal_path,
                math.ceil(runtime_timeout),
            )
            self.settle_launch(rollout_id)
        finally:
            self.registering.discard(rollout_id)
        emit("sandbox_registered", rollout_id=rollout_id, sandbox_id=sandbox_id, agent_pid=agent_pid)
        return self.status(rollout_id)

    def status(self, rollout_id):
        lease = self.leases.get(rollout_id)
        return {
            "sandbox_id": lease.sandbox_id if lease else None,
            "sandbox_state": lease.state if lease else "UNREGISTERED",
            "environment_quiescent": bool(lease and lease.state == "PAUSED"),
        }

    async def wait_change(self, rollout_id, sequence):
        lease = self.leases.get(rollout_id)
        if lease is None:
            return {"state": "DETACHED", "sequence": sequence + 1}
        async with lease.changed:
            await lease.changed.wait_for(lambda: lease.sequence != sequence)
            return {"state": lease.state, "sequence": lease.sequence}

    def acknowledge(self, rollout_id, sequence):
        lease = self.leases.get(rollout_id)
        if lease and lease.sequence == sequence and lease.state == "PAUSING":
            lease.stream_quiet.set()

    def acknowledge_ready(self, rollout_id, sequence):
        lease = self.leases.get(rollout_id)
        if lease and lease.sequence == sequence and lease.state == "RECONNECTING":
            lease.stream_ready.set()

    async def _reconnect(self, lease):
        lease.stream_ready.clear()
        await self._state(lease, "RECONNECTING")
        await asyncio.wait_for(lease.stream_ready.wait(), self.timeout)
        await self._state(lease, "RUNNING")

    async def reserve_launch(self, rollout_id):
        await self.lifecycle.admitted(rollout_id)
        if rollout_id in self.launches or rollout_id in self.leases:
            raise RuntimeError("Managed command already started for this rollout")
        self.launches.add(rollout_id)
        return True

    def settle_launch(self, rollout_id, *, failed=False):
        if failed and rollout_id in self.launches:
            self.failed_launches.add(rollout_id)
        self.launches.discard(rollout_id)
        self.launch_changed.set()

    async def _pause_one(self, rollout_id, lease):
        async with lease.lock:
            if lease.state == "PAUSED" or self.leases.get(rollout_id) is not lease:
                return
            if lease.state != "RUNNING":
                raise RuntimeError(f"Cannot freeze sandbox in state {lease.state}")
            try:
                processes = await self.census(lease.client)
            except Exception:
                await self._state(lease, "FAILED")
                if rollout_id in self.lifecycle.records:
                    self.lifecycle.cancel(rollout_id, "sandbox_activity_unknown")
                raise
            if lease.completed:
                return
            if processes.get(str(lease.agent_pid), {}).get("key") != lease.agent_key:
                raise RuntimeError("Cannot confirm original sandbox agent before pause")
            lease.stream_quiet.clear()
            await self._state(lease, "PAUSING")
            try:
                async with asyncio.timeout(self.timeout):
                    await lease.stream_quiet.wait()
                    if lease.completed:
                        return
                    lease.pause_attempted = True  # A timed-out API call may still commit.
                from e2b.exceptions import ServiceBusyException, TimeoutException

                deadline = asyncio.get_running_loop().time() + self.timeout
                while True:
                    remaining = min(self.timeout, deadline - asyncio.get_running_loop().time())
                    if remaining <= 0:
                        raise TimeoutError("Sandbox remained busy during full pause")
                    try:
                        await lease.client.pause(mode="full", request_timeout=remaining)
                        break
                    except ServiceBusyException:
                        await asyncio.sleep(min(1, remaining))
                    except (TimeoutError, TimeoutException):
                        # A lost response can still mean the server took the snapshot.
                        emit("sandbox_pause_response_timeout", sandbox_id=lease.sandbox_id)
                        break
                info = await lease.client.get_info(request_timeout=15)
                if str(info.state) != "paused":
                    raise RuntimeError("Sandbox API did not confirm paused state")
                await self._state(lease, "PAUSED")
                record = self.lifecycle.records.get(rollout_id)
                emit(
                    "sandbox_paused",
                    rollout_id=rollout_id,
                    sandbox_id=lease.sandbox_id,
                    agent_pid=lease.agent_pid,
                    waiting_requests=len(record.requests) if record else 0,
                )
            except Exception:
                await self._state(lease, "FAILED")
                if rollout_id in self.lifecycle.records:
                    self.lifecycle.cancel(rollout_id, "sandbox_pause_failed")
                raise

    async def begin_pause(self):
        async with asyncio.timeout(self.timeout):
            while any(self.lifecycle.global_paused or self.lifecycle.is_paused(key) for key in self.launches):
                self.launch_changed.clear()
                await self.launch_changed.wait()
        if self.failed_launches:
            raise RuntimeError(f"Unconfirmed sandbox launches: {sorted(self.failed_launches)}")
        targets = [
            (key, lease) for key, lease in self.leases.items()
            if self.lifecycle.global_paused or self.lifecycle.is_paused(key)
        ]
        emit("sandbox_pause_targets", epoch=self.lifecycle.epoch, targets=len(targets))
        results = await asyncio.gather(
            *(self._pause_one(key, lease) for key, lease in targets), return_exceptions=True
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def _resume_one(self, rollout_id, lease, *, reconnect=True):
        if lease.pause_attempted:
            await self._state(lease, "RESUMING")
            try:
                async with asyncio.timeout(self.timeout):
                    # A paused sandbox otherwise resumes with the API's short
                    # default lifespan, even if it was created for a long task.
                    await lease.client.connect(
                        timeout=lease.runtime_timeout, on_resume="restore", request_timeout=self.timeout
                    )
                    processes = await self.census(lease.client)
                    if processes.get(str(lease.agent_pid), {}).get("key") != lease.agent_key:
                        raise RuntimeError("Sandbox resume lost the original agent process")
                    if reconnect and lease.relay_signal_path:
                        await lease.client.files.write(lease.relay_signal_path, str(lease.sequence), user="root")
                    if reconnect:
                        await self._reconnect(lease)
                    else:
                        await self._state(lease, "RUNNING")
                lease.pause_attempted = False
                emit("sandbox_resumed", rollout_id=rollout_id, sandbox_id=lease.sandbox_id, agent_pid=lease.agent_pid)
            except Exception:
                await self._state(lease, "FAILED")
                if rollout_id in self.lifecycle.records:
                    self.lifecycle.cancel(rollout_id, "sandbox_resume_failed")
                raise

    async def resume(self, rollout_id=None):
        failures = []

        async def restore(key, lease):
            async with lease.lock:
                await self._resume_one(key, lease)

        restoring = []
        for key, lease in list(self.leases.items()):
            record = self.lifecycle.records.get(key)
            if rollout_id is not None and key != rollout_id:
                continue
            if rollout_id is None and record and record.paused:
                continue
            restoring.append(restore(key, lease))
        results = await asyncio.gather(*restoring, return_exceptions=True)
        failures.extend(result for result in results if isinstance(result, BaseException))
        if failures:
            raise failures[0]

    async def unregister(self, rollout_id, *, completed=False):
        lease = self.leases.get(rollout_id)
        if lease is None:
            return
        if completed:
            lease.completed = True
            lease.stream_quiet.set()
        async with lease.lock:
            try:
                await self._resume_one(rollout_id, lease, reconnect=False)
            except Exception:
                emit("sandbox_unregister_failed", rollout_id=rollout_id, sandbox_id=lease.sandbox_id)
                raise
            await self._state(lease, "DETACHED")
            self.leases.pop(rollout_id, None)

    async def close(self):
        # Shutdown has no live observer requirement. Restore paused VMs for cleanup.
        results = await asyncio.gather(*(self.unregister(key) for key in list(self.leases)), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result
