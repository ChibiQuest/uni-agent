"""Run a single sandbox-resident agent against its per-session model endpoint."""

from __future__ import annotations

import asyncio
import json
import shlex
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from .sandbox_context import task_session

if TYPE_CHECKING:
    from uni_agent.sandbox.base import ExecResult, Sandbox


def sandbox_temp_root() -> str:
    """Default for launcher-owned paths. AgentENV may unlink /tmp during a full restore."""
    return "/var/tmp" if getattr(task_session.get(), "lifecycle_owner", None) is not None else "/tmp"


@dataclass
class AgentCommand:
    """One command and its endpoint. Preparation and grading use the original sandbox."""

    sandbox: Sandbox
    base_url: str | None
    _session: Any = None
    _directory: str | None = None
    _started: bool = False
    _closed: bool = False

    async def exec(self, argv: list[str], **kwargs: Any) -> ExecResult:
        return await self._run(argv, **kwargs)

    async def exec_shell(self, script: str, **kwargs: Any) -> ExecResult:
        return await self._run(script, **kwargs)

    async def _run(self, command: list[str] | str, **kwargs: Any) -> ExecResult:
        if self._closed or self._started:
            raise RuntimeError("Agent command must run once inside its launch context")
        self._started = True
        if self._directory is None:
            if isinstance(command, str):
                return await self.sandbox.exec_shell(command, **kwargs)
            return await self.sandbox.exec(command, **kwargs)

        argv = ["bash", "-c", command] if isinstance(command, str) else command
        # Preserve an explicitly configured TMPDIR and never mutate the caller's env.
        kwargs["env"] = {"TMPDIR": self._directory + "/tmp", **(kwargs.get("env") or {})}
        return await self.sandbox._exec_managed(
            argv,
            session=self._session,
            directory=self._directory,
            relay_signal_path=self._directory + "/resume" if self.base_url is not None else None,
            **kwargs,
        )


def _proxy_target(base_url: str) -> tuple[str, str]:
    """Keep the session path upstream and expose the same API suffix locally."""
    url = urlsplit(base_url)
    if url.scheme not in {"http", "https"} or not url.hostname or url.username is not None or url.query or url.fragment:
        raise ValueError("Expected a Gateway HTTP(S) API root without credentials, query or fragment")
    if url.port == 0:
        raise ValueError("Invalid Gateway port")
    root = base_url.rstrip("/")
    if url.path.rstrip("/").endswith("/v1"):
        return root[:-3], "/v1"
    return root, ""


@asynccontextmanager
async def managed_command(sandbox: Sandbox, base_url: str | None = None):
    """Own one guest command. Omit the endpoint only for local-only workloads.

    The VM lease and SDK reconnection do not depend on a model protocol. If a
    Gateway URL is supplied, use launch.base_url when rendering agent inputs.
    """
    session = task_session.get()
    owner = getattr(session, "lifecycle_owner", None)
    if owner is None:
        launch = AgentCommand(sandbox, base_url)
        try:
            yield launch
        finally:
            launch._closed = True
        return

    from uni_agent.sandbox.e2b import E2BSandbox

    if not isinstance(sandbox, E2BSandbox):
        raise ValueError("Full sandbox pause requires the E2B backend")
    upstream, suffix = _proxy_target(base_url) if base_url is not None else (None, "")
    control = owner.lifecycle_control.remote
    if not await control("sandbox_reserve", session_id=session.session_id):
        raise RuntimeError("Managed rollout ended before sandbox launch")
    launch = None
    try:
        directory = await _command_directory(sandbox)
        async with _sandbox_proxy(sandbox, directory, upstream) as local_url:
            launch = AgentCommand(sandbox, local_url + suffix if local_url else None, session, directory)
            try:
                yield launch
                if not launch._started:
                    raise RuntimeError("No agent command launched after reserving the sandbox")
            finally:
                launch._closed = True
    except BaseException:
        # Registration consumes a reservation. This also covers failures in
        # proxy startup, rendering the command, file transfer and cancellation.
        # An error before exec leaves no agent whose state needs to be confirmed.
        await asyncio.shield(
            control("sandbox_settle", session_id=session.session_id, failed=bool(launch and launch._started))
        )
        raise


async def _command_directory(sandbox):
    client = sandbox._require_sandbox()
    setup = await client.commands.run(
        "exec "
        + shlex.join(
            [
                "python3",
                "-c",
                "import os,tempfile; home=os.path.realpath(os.path.expanduser('~')); "
                "base='/var/tmp' if home=='/tmp' or home.startswith('/tmp/') else home; "
                "d=tempfile.mkdtemp(prefix='.uni-agent-command-',dir=base); os.mkdir(d+'/tmp',0o700); print(d)",
            ]
        ),
        timeout=15,
        user=sandbox.user,
    )
    directory = setup.stdout.strip()
    if not directory.startswith("/") or "\n" in directory:
        raise RuntimeError("Cannot create sandbox command output directory")
    return directory


@asynccontextmanager
async def _sandbox_proxy(sandbox, directory, upstream):
    if upstream is None:
        yield None
        return
    client = sandbox._require_sandbox()
    source = Path(__file__).with_name("callback_relay.py").read_text()
    await sandbox.write_file(directory + "/relay.py", source)
    relay = await client.commands.run(
        "exec "
        + shlex.join(["python3", directory + "/relay.py", upstream, directory])
        + " > "
        + shlex.quote(directory + "/relay.stdout")
        + " 2> "
        + shlex.quote(directory + "/relay.stderr"),
        background=True,
        timeout=0,
        user=sandbox.user,
    )
    try:
        try:
            async with asyncio.timeout(20):
                while True:
                    try:
                        ready = json.loads(await sandbox.read_file(directory + "/ready.json"))
                        break
                    except Exception as exc:
                        if type(exc).__name__ != "FileNotFoundException":
                            raise
                        await asyncio.sleep(0.1)
        except TimeoutError as exc:
            detail = await sandbox.read_file(directory + "/relay.stderr")
            raise RuntimeError(
                "Sandbox callback relay did not start: " + detail.decode(errors="replace")[-2000:]
            ) from exc
        await relay.disconnect()
        local_url = f"http://127.0.0.1:{int(ready['port'])}"
        health = local_url + "/__uniagent_ready"
        await client.commands.run(
            "exec "
            + shlex.join(
                [
                    "python3",
                    "-c",
                    "import urllib.request; o=urllib.request.build_opener(urllib.request.ProxyHandler({})); "
                    + "assert o.open("
                    + repr(health)
                    + ",timeout=10).read()==b'ok'",
                ]
            ),
            timeout=15,
            user=sandbox.user,
        )
        yield local_url
    finally:
        try:
            await asyncio.shield(relay.kill())
        finally:
            await relay.disconnect()
