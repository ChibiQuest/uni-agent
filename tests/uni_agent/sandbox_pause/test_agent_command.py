"""Use the real adapters and control path with a simulated E2B command transport."""

import asyncio
import base64
import json
import shlex
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from uni_agent.agents import get_agent_cls
from uni_agent.sandbox import ExecResult, managed_command, sandbox_temp_root
from uni_agent.sandbox.e2b import E2BSandbox
from uni_agent.sandbox_pause.lifecycle import SandboxLifecycle
from uni_agent.sandbox_pause.sandbox_context import sandbox_session
from uni_agent.sandbox_pause.sandbox_pause import SandboxPauseCoordinator

pytestmark = [pytest.mark.cpu, pytest.mark.level0, pytest.mark.asyncio]

ROOT = "http://gateway/sessions/one"
LOCAL = "http://127.0.0.1:32123"


class Guest:
    """The SDK reports one original PID and one new stream after restore."""

    def __init__(self):
        self.sandbox = E2BSandbox(template="test", runtime_timeout=7200)
        self.sandbox.sandbox_id = "vm"
        self.files = {"/home/guest/result/ready.json": b'{"port":32123}'}
        self.sandbox.read_file = AsyncMock(side_effect=lambda path: self.files.get(path, b""))
        self.sandbox.write_file = AsyncMock(side_effect=self.write)
        self.sandbox.exec_shell = AsyncMock(return_value=ExecResult(exit_code=0, stdout="", stderr=""))
        self.registered = asyncio.Event()
        self.calls = []
        self.operations = []
        self.relay = SimpleNamespace(disconnect=AsyncMock(), kill=AsyncMock())
        self.original = SimpleNamespace(
            pid=37,
            wait=AsyncMock(side_effect=asyncio.Event().wait),
            disconnect=AsyncMock(),
            kill=AsyncMock(),
            stdout="",
            stderr="",
        )
        self.release = asyncio.Event()
        self.restored = SimpleNamespace(pid=37, wait=self.finish, disconnect=AsyncMock())
        self.commands = SimpleNamespace(run=self.run, connect=AsyncMock(return_value=self.restored))
        self.client = SimpleNamespace(
            commands=self.commands,
            files=SimpleNamespace(write=AsyncMock(side_effect=self.write)),
            pause=AsyncMock(return_value=True),
            connect=AsyncMock(),
            get_info=AsyncMock(return_value=SimpleNamespace(state="paused")),
        )
        self.sandbox._sandbox = self.client
        self.control = SandboxLifecycle()
        self.control.resume(1)
        self.control.create("one")
        self.coordinator = SandboxPauseCoordinator(
            self.control,
            connect=AsyncMock(return_value=self.client),
            census=AsyncMock(return_value={"37": {"key": "37:100", "ppid": 1}}),
            timeout=2,
        )
        self.control.sandboxes = self.coordinator
        self.session = SimpleNamespace(
            session_id="one", lifecycle_owner=SimpleNamespace(lifecycle_control=SimpleNamespace(remote=self.rpc))
        )

    def write(self, path, value, **kwargs):
        self.files[path] = value

    async def run(self, command, **kwargs):
        self.calls.append((command, kwargs))
        if not kwargs.get("background"):
            return SimpleNamespace(exit_code=0, stdout="/home/guest/result\n")
        if "/home/guest/result/relay.py" in command:
            return self.relay
        return self.original

    async def finish(self):
        await self.release.wait()
        return SimpleNamespace(exit_code=0, stdout="", stderr="")

    async def rpc(self, operation, *, session_id, **kwargs):
        assert session_id == "one"
        self.operations.append((operation, kwargs))
        c = self.coordinator
        if operation == "sandbox_reserve":
            return await c.reserve_launch(session_id)
        if operation == "sandbox_settle":
            return c.settle_launch(session_id, **kwargs)
        if operation == "sandbox_register":
            await c.register(session_id, **kwargs)
            self.registered.set()
            return
        if operation == "sandbox_wait":
            return await c.wait_change(session_id, **kwargs)
        if operation == "sandbox_stream_quiet":
            return c.acknowledge(session_id, **kwargs)
        if operation == "sandbox_stream_ready":
            return c.acknowledge_ready(session_id, **kwargs)
        assert operation == "sandbox_unregister"
        await c.unregister(session_id, **kwargs)


@pytest.mark.parametrize("name", ["claude_code", "codex", "mini_swe_agent", "hermes", "openclaw", "deepseek_harness"])
async def test_adapter_launch_freeze_restore_and_output(name):
    guest = Guest()
    cls = get_agent_cls(name)
    extra = {"tool_python": "/opt/bin/python", "run_agent_script": "/opt/run.py"} if name == "mini_swe_agent" else {}
    cfg = cls.config_model(model={"base_url": ROOT + "/v1", "model_name": "policy"}, **extra)
    agent = cls(cfg)
    guest.files["/home/guest/result/stdout"] = b'{"type":"turn.completed","exit_status":"done"}\n'
    with sandbox_session(guest.session):
        task = asyncio.create_task(
            agent.run(sandbox=guest.sandbox, messages=[{"role": "user", "content": "work"}], workdir="/testbed")
        )
        started = asyncio.create_task(guest.registered.wait())
        try:
            done, _ = await asyncio.wait([started, task], timeout=3, return_when=asyncio.FIRST_COMPLETED)
            if task in done:
                await task
                pytest.fail("Agent finished without registering its command")
            assert started in done
            guest.control.pause()
            await guest.coordinator.begin_pause()
            assert guest.coordinator.status("one")["environment_quiescent"]
            assert not task.done()
            await guest.coordinator.resume()
            guest.control.resume(2)
            guest.commands.connect.assert_awaited_once_with(37, timeout=0)
            assert guest.files["/home/guest/result/resume"]
            guest.release.set()
            await asyncio.wait_for(task, 3)
        finally:
            started.cancel()
            task.cancel()
            await asyncio.gather(task, started, return_exceptions=True)
            guest.control.finish("one")

    assert cfg.model.base_url == ROOT + "/v1"
    assert not guest.coordinator.leases and not guest.coordinator.launches
    assert [op for op, _ in guest.operations].count("sandbox_register") == 1
    guest.relay.kill.assert_awaited_once()
    guest.original.kill.assert_not_awaited()
    background = [(cmd, opts) for cmd, opts in guest.calls if opts.get("background")]
    assert len(background) == 2
    (proxy, proxy_options), (cmd, options) = background
    assert shlex.split(proxy)[3] == ROOT
    assert not proxy_options.get("envs")
    assert ROOT not in cmd and options["timeout"] > 0
    assert "/home/guest/result/stdout" in cmd
    assert options["envs"]["TMPDIR"] == "/home/guest/result/tmp"
    if name == "claude_code":
        assert options["envs"]["ANTHROPIC_BASE_URL"] == LOCAL
    elif name == "codex":
        assert "CODEX_HOME=/var/tmp/codex-home-" in cmd
        assert "model_providers.gateway.base_url" in cmd and LOCAL + "/v1" in cmd
    elif name == "mini_swe_agent":
        script = shlex.split(cmd)[3]
        config = script.split("printf %s ", 1)[1].split(" |", 1)[0]
        assert json.loads(base64.b64decode(config))["gateway_url"] == LOCAL + "/v1"
    elif name == "hermes":
        assert any(k.startswith("/var/tmp/hermes-") for k in guest.files)
        config = next(v for k, v in guest.files.items() if k.endswith("/input.json"))
        assert json.loads(config)["model"]["endpoint"] == LOCAL + "/v1"
    elif name == "openclaw":
        assert options["envs"]["OPENCLAW_STATE_DIR"].startswith("/var/tmp/uni-agent-openclaw/")
        config = guest.files[options["envs"]["OPENCLAW_CONFIG_PATH"]]
        assert json.loads(config)["models"]["providers"]["vllm"]["baseUrl"] == LOCAL + "/v1"
    else:
        assert "DSH_HOME=/var/tmp/dsh-home" in cmd and "/var/tmp/dsh_model_patch.yml" in cmd
        assert "DEEPSEEK_BASE_URL=" + LOCAL + "/v1" in cmd


async def test_no_session_and_inactive_session_leave_direct_commands_unchanged():
    sandbox = SimpleNamespace(exec=AsyncMock(), exec_shell=AsyncMock())
    for session in (None, SimpleNamespace(lifecycle_owner=None)):
        with sandbox_session(session):
            async with managed_command(sandbox, ROOT + "/v1/") as launch:
                assert launch.base_url == ROOT + "/v1/"
                await launch.exec_shell("agent", timeout=100, workdir="/work")
                with pytest.raises(RuntimeError, match="once"):
                    await launch.exec(["another-agent"])
            with pytest.raises(RuntimeError, match="once"):
                await launch.exec_shell("stale")
    assert sandbox.exec_shell.await_count == 2
    sandbox.exec_shell.assert_awaited_with("agent", timeout=100, workdir="/work")
    sandbox.exec.assert_not_awaited()


@pytest.mark.parametrize("case", ["missing", "prepare", "cancel", "start"])
async def test_preparation_and_launch_errors_release_the_reservation(case):
    guest = Guest()
    error = {"missing": RuntimeError, "prepare": ValueError, "cancel": asyncio.CancelledError, "start": OSError}[case]
    with sandbox_session(guest.session), pytest.raises(error):
        async with managed_command(guest.sandbox, ROOT + "/v1/") as launch:
            assert launch.base_url == LOCAL + "/v1"
            if case == "start":
                guest.commands.run = AsyncMock(side_effect=OSError("unknown command state"))
                await launch.exec(["some-agent"])
            elif case != "missing":
                raise error()
    guest.relay.kill.assert_awaited_once()
    assert not guest.coordinator.launches
    assert bool(guest.coordinator.failed_launches) == (case == "start")
    guest.control.finish("one")


async def test_unsupported_backend_or_bad_url_does_not_start_any_process():
    guest = Guest()
    with sandbox_session(guest.session):
        with pytest.raises(ValueError, match="E2B"):
            async with managed_command(object(), ROOT):
                pytest.fail()
        for url in ["file:///tmp/test", "http://user:pass@host", "http://gateway/?key=secret", "http://host:0"]:
            with pytest.raises(ValueError):
                async with managed_command(guest.sandbox, url):
                    pytest.fail()
    assert not guest.calls and not guest.operations
    guest.control.finish("one")


async def test_agent_timeout_releases_relay_but_not_sandbox_or_pending_generation():
    from e2b import CommandExitException

    from uni_agent.sandbox_pause.request_replay import RequestReplay

    guest = Guest()
    guest.client.kill = AsyncMock()
    replay = RequestReplay()
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def generate():
        started.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    async def timed_out():
        await started.wait()
        raise CommandExitException(stderr="", stdout="", exit_code=-1, error="execution time limit exceeded")

    guest.original.wait = timed_out
    pending = asyncio.create_task(replay.run("one", "request", {}, generate))
    try:
        with sandbox_session(guest.session):
            async with managed_command(guest.sandbox, ROOT + "/v1") as launch:
                result = await launch.exec(["agent"], timeout=4800)
                assert result.exit_code == -1
                assert not guest.coordinator.leases
                guest.relay.kill.assert_not_awaited()
            guest.relay.kill.assert_awaited_once()
            guest.client.kill.assert_not_awaited()
            assert not pending.done() and not cancelled.is_set()
            # A normal grading command still goes through the original SDK client.
            grade = SimpleNamespace(wait=AsyncMock(return_value=ExecResult(exit_code=0, stdout="passed", stderr="")))
            guest.commands.run = AsyncMock(return_value=grade)
            assert (await guest.sandbox.exec(["pytest"])).stdout == "passed"
            assert guest.sandbox.sandbox_id == "vm"
            guest.commands.run.assert_awaited_once()
            assert guest.commands.run.await_args.args[0] == "exec pytest"
    finally:
        await replay.discard("one")
        await asyncio.gather(pending, return_exceptions=True)
        guest.control.finish("one")
        await guest.sandbox.stop()
    assert cancelled.is_set()
    guest.client.kill.assert_awaited_once()


async def test_unknown_local_command_needs_no_agent_registration_or_model_transport():
    guest = Guest()
    # The launch site knows neither the program's protocol nor its process tree.
    # Children may come and go between the two census calls; only the SDK root is stable.
    guest.coordinator.census = AsyncMock(
        side_effect=[
            {"37": {"key": "37:100"}},
            {"37": {"key": "37:100"}, "40": {"key": "40:101"}, "41": {"key": "41:103"}},
            {"37": {"key": "37:100"}, "41": {"key": "41:103"}},
        ]
    )
    guest.files["/home/guest/result/stdout"] = b"finished once"
    with sandbox_session(guest.session):
        async with managed_command(guest.sandbox) as launch:
            assert launch.base_url is None
            task = asyncio.create_task(launch.exec(["custom-runner", "--work", "a b"], workdir="/work"))
            try:
                await asyncio.wait_for(guest.registered.wait(), 3)
                assert guest.coordinator.leases["one"].relay_signal_path is None
                guest.control.pause()
                await guest.coordinator.begin_pause()
                assert guest.coordinator.status("one")["environment_quiescent"]
                guest.client.pause.assert_awaited_once()
                await guest.coordinator.resume()
                guest.control.resume(2)
                guest.commands.connect.assert_awaited_once_with(37, timeout=0)
                guest.release.set()
                result = await asyncio.wait_for(task, 3)
                assert result.stdout == "finished once"
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                guest.control.finish("one")
    background = [(cmd, opts) for cmd, opts in guest.calls if opts.get("background")]
    assert len(background) == 1
    command, options = background[0]
    assert shlex.split(command)[:4] == ["exec", "custom-runner", "--work", "a b"]
    assert options["cwd"] == "/work" and options["envs"] == {"TMPDIR": "/home/guest/result/tmp"}
    guest.sandbox.write_file.assert_not_awaited()
    guest.client.files.write.assert_not_awaited()
    guest.relay.kill.assert_not_awaited()
    assert not guest.coordinator.leases and not guest.coordinator.launches


async def test_command_temp_root_is_task_local_and_keeps_explicit_paths():
    guest = Guest()
    assert sandbox_temp_root() == "/tmp"
    env = {"TMPDIR": "/custom", "OTHER": "unchanged"}
    with sandbox_session(guest.session):
        assert sandbox_temp_root() == "/var/tmp"
        guest.sandbox._exec_managed = AsyncMock(return_value=ExecResult(exit_code=0, stdout="", stderr=""))
        async with managed_command(guest.sandbox) as launch:
            await launch.exec(["test"], env=env)
        passed = guest.sandbox._exec_managed.await_args.kwargs["env"]
        assert passed == env == {"TMPDIR": "/custom", "OTHER": "unchanged"}
        assert passed is not env
        guest.coordinator.settle_launch("one")
    guest.control.finish("one")
    assert sandbox_temp_root() == "/tmp"
