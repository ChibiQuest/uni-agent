import asyncio
from types import SimpleNamespace

import httpx
import pytest

from tests.uni_agent.sandbox_pause.support import NativeRoutingClient
from tests.uni_agent.support import FakeTokenizer
from uni_agent.gateway.config import GatewayActorConfig
from uni_agent.gateway.gateway import _GatewayActor
from uni_agent.sandbox_pause.trainer import SandboxPauseTrainer
from verl.trainer.ppo.v1.trainer_colocate_async import PPOTrainerColocateAsync
from verl.workers.rollout.replica import TokenOutput

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route,body",
    [
        ("messages", {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 20}),
        ("chat/completions", {"messages": [{"role": "user", "content": "hello"}]}),
        ("responses", {"input": "hello"}),
    ],
)
async def test_gateway_uses_native_client_and_same_session(route, body):
    async def respond(**kwargs):
        ids = FakeTokenizer().encode("OK")
        return TokenOutput(
            token_ids=ids, log_probs=[-0.1] * len(ids), stop_reason="stop", extra_fields={"global_steps": 2}
        )

    routing = NativeRoutingClient(respond)
    actor = _GatewayActor(
        GatewayActorConfig(
            tokenizer=FakeTokenizer(), prompt_length=1000, response_length=100, sandbox_pause={"enabled": True}
        ),
        backend=routing,
    )
    actor._server_base_url = "http://test"
    await actor.create_session("agent")
    original = actor._sessions["agent"]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=actor._app), base_url="http://test") as client:

        async def send():
            return await client.post(
                f"/sessions/agent/v1/{route}",
                json={"model": "test", **body},
                headers={"X-Uniagent-Request-Id": "same-request"},
            )

        task = asyncio.create_task(send())
        await asyncio.sleep(0.02)
        assert not task.done()
        assert not routing.calls
        await actor.lifecycle_control("resume", version=2)
        result = await asyncio.wait_for(task, 5)
        assert result.status_code == 200, result.text
        assert (await send()).content == result.content
        if route == "messages":
            # An identical payload on another protocol must not receive the cached wire format.
            conflict = await client.post(
                "/sessions/agent/v1/chat/completions",
                json={"model": "test", **body},
                headers={"X-Uniagent-Request-Id": "same-request"},
            )
            assert conflict.status_code == 409, conflict.text
    assert actor._sessions["agent"] is original
    assert len(routing.calls) == 1
    trajectories = await actor.finalize_session("agent")
    assert not actor._request_replay.sessions
    assert trajectories[0].extra_fields["min_global_steps"] == 2
    assert not actor._lifecycle.records


def test_native_sampler_and_weight_update_are_inherited_and_barriers_are_ordered(monkeypatch):
    assert SandboxPauseTrainer._build_replay_buffer is PPOTrainerColocateAsync._build_replay_buffer
    events = []
    trainer = object.__new__(SandboxPauseTrainer)
    trainer.agent_loop_manager = SimpleNamespace(
        pause=lambda: events.append("close"),
        wait_paused=lambda: events.append("drain"),
        resume=lambda version: events.append(("open", version)),
    )
    trainer.checkpoint_manager = SimpleNamespace(
        abort_replicas=lambda *, reject_request: events.append(("abort", reject_request)),
        sleep_replicas=lambda: events.append("sleep"),
    )
    trainer.curr_step_profile = False
    trainer.global_steps = 2
    monkeypatch.setattr(PPOTrainerColocateAsync, "on_step_end", lambda self: events.append("weights_ready"))
    trainer.on_sample_end()
    trainer.on_step_end()
    assert events == ["close", ("abort", True), "drain", "sleep", "weights_ready", ("open", 2)]


@pytest.mark.parametrize("tree,multiple", [(True, False), (False, True)])
def test_unsupported_sandbox_layout_is_rejected(tree, multiple):
    cfg = GatewayActorConfig(
        tokenizer=FakeTokenizer(), sandbox_pause={"enabled": True}, use_tree_trajectory_manager=tree
    )
    with pytest.raises(ValueError, match="one policy and sequential"):
        _GatewayActor(
            {"a": cfg, "b": cfg} if multiple else cfg, backend={"a": object(), "b": object()} if multiple else object()
        )
