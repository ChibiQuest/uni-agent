import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from uni_agent.sandbox import SandboxConfig, build_sandbox


@pytest.mark.asyncio
async def test_config_and_lifecycle(monkeypatch):
    import e2b
    backend = SimpleNamespace(sandbox_id='test-sandbox', kill=AsyncMock())
    create = AsyncMock(return_value=backend)
    monkeypatch.setattr(e2b.AsyncSandbox, 'create', create)
    config = SandboxConfig(provider='e2b', runtime_timeout=7200,
                           sandbox_kwargs={'template': 'existing-template', 'user': 'root'})
    async with build_sandbox(config) as sandbox:
        assert sandbox.sandbox_id == 'test-sandbox'
        assert create.call_args.kwargs['template'] == 'existing-template'
        assert create.call_args.kwargs['timeout'] == 7200
    backend.kill.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancelled_command_kills_remote_process(monkeypatch):
    import e2b
    from uni_agent.sandbox.e2b import E2BSandbox
    started = asyncio.Event()
    async def wait():
        started.set()
        await asyncio.Future()
    handle = SimpleNamespace(wait=wait, kill=AsyncMock())
    commands = SimpleNamespace(run=AsyncMock(return_value=handle))
    sandbox = E2BSandbox(template='existing-template')
    sandbox._sandbox = SimpleNamespace(commands=commands)
    operation = asyncio.create_task(sandbox._exec(['bash', '-lc', 'sleep 600'], timeout=650))
    await started.wait()
    operation.cancel()
    with pytest.raises(asyncio.CancelledError):
        await operation
    handle.kill.assert_awaited_once()
    assert commands.run.call_args.args[0].startswith('exec bash ')


@pytest.mark.asyncio
async def test_sandbox_released_after_failed_operation(monkeypatch):
    import e2b
    backend = SimpleNamespace(sandbox_id='test-sandbox', kill=AsyncMock())
    monkeypatch.setattr(e2b.AsyncSandbox, 'create', AsyncMock(return_value=backend))
    config = SandboxConfig(provider='e2b', sandbox_kwargs={'template': 'existing-template'})
    with pytest.raises(ValueError, match='failed task'):
        async with build_sandbox(config):
            raise ValueError('failed task')
    backend.kill.assert_awaited_once()
