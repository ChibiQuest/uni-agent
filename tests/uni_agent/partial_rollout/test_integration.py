import asyncio
from types import SimpleNamespace

import httpx
import pytest

from tests.uni_agent.framework.test_generate_sequences_on_cpu import (
    _async_noop_runner,
    _build_framework_with_agent_runners,
    _FakeGatewayManager,
    _inline_runner_config,
    _trajectory,
)
from tests.uni_agent.support import FakeTokenizer
from uni_agent.framework import framework as framework_module
from uni_agent.gateway.config import GatewayActorConfig
from uni_agent.gateway.gateway import _GatewayActor
from uni_agent.partial_rollout.trainer import PartialRolloutTrainer
from verl.workers.rollout.replica import TokenOutput

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


@pytest.mark.asyncio
async def test_anthropic_http_request_waits_and_same_session_continues():
    actor = _GatewayActor(
        GatewayActorConfig(
            tokenizer=FakeTokenizer(),
            prompt_length=1000,
            response_length=100,
            partial_rollout={"enabled": True},
        ),
        backend=object(),
    )
    actor._server_base_url = "http://test"
    await actor.create_session("claude")
    original_session = actor._sessions["claude"]
    calls = []

    async def send(**kwargs):
        calls.append(kwargs)
        return TokenOutput(
            token_ids=FakeTokenizer().encode("OK"), log_probs=None, stop_reason="stop", extra_fields={"global_steps": 2}
        )

    actor._backend._send = send
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=actor._app), base_url="http://test") as client:
        request = asyncio.create_task(
            client.post(
                "/sessions/claude/v1/messages",
                json={
                    "model": "test",
                    "max_tokens": 20,
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )
        )
        await asyncio.sleep(0.02)
        assert not request.done()
        assert not calls
        await actor.lifecycle_control("resume", version=2)
        response = await request
    assert response.status_code == 200
    assert actor._sessions["claude"] is original_session
    assert len(calls) == 1
    trajectories = await actor.finalize_session("claude")
    assert trajectories[0].extra_fields["min_global_steps"] == 2
    assert not actor._lifecycle.records


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["failed", "unfinished"])
async def test_incomplete_prompt_group_is_not_published(monkeypatch, bad):
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=_FakeGatewayManager({}),
    )
    framework._partial_rollout = True
    tags, writes = [], []

    async def put(**kwargs):
        tags.append(kwargs["tag"])

    async def episode(**kwargs):
        if kwargs["session_index"] == 1 and bad == "failed":
            raise RuntimeError("failure")
        return [_trajectory(finished=not (kwargs["session_index"] == 1 and bad == "unfinished"))], {}

    async def write(**kwargs):
        writes.append(kwargs)

    monkeypatch.setattr(framework_module, "tq", SimpleNamespace(async_kv_put=put))
    monkeypatch.setattr(framework, "_run_agent_episode_with_concurrency_limit", episode)
    monkeypatch.setattr(framework, "_write_session_trajectories_to_tq", write)
    summary = await framework._run_prompt_rollouts(
        sample_fields={"uid": "group"}, sample_index=0, global_steps=1, partition_id="train", num_sessions=2
    )
    assert summary["num_failed_uids"] == 1
    assert not writes
    assert tags[-1] == {"status": "failure"}


@pytest.mark.asyncio
async def test_explicit_cancel_is_idempotent_and_does_not_cancel_siblings(monkeypatch):
    framework = await _build_framework_with_agent_runners(
        agent_runners={"runner": _inline_runner_config(_async_noop_runner)},
        gateway_manager=_FakeGatewayManager({}),
    )
    started, release = asyncio.Event(), asyncio.Event()
    cleaned = []

    async def implementation(*, session_id, **kwargs):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            # Repeated cancellation must not interrupt sandbox cleanup.
            await release.wait()
            cleaned.append(session_id)

    monkeypatch.setattr(framework, "_run_agent_episode_impl", implementation)
    task = asyncio.create_task(framework._run_agent_episode(sample_index=0, session_index=0))
    await started.wait()
    session_id = next(iter(framework._episode_tasks))
    await framework.cancel_rollout(session_id)
    await asyncio.sleep(0)
    await framework.cancel_rollout(session_id)
    release.set()
    with pytest.raises(RuntimeError, match="rollout cancelled"):
        await task
    assert cleaned == [session_id]
    assert not framework._episode_tasks


def test_trainer_pause_barrier_precedes_sleep_and_weight_update_precedes_resume(monkeypatch):
    events = []
    trainer = object.__new__(PartialRolloutTrainer)
    trainer.agent_loop_manager = SimpleNamespace(
        pause=lambda: events.append("gate_close"),
        wait_paused=lambda: events.append("checkpoint_ack"),
        resume=lambda version: events.append(("gate_open", version)),
    )
    trainer.checkpoint_manager = SimpleNamespace(
        abort_replicas=lambda *, reject_request: events.append(("abort", reject_request)),
        sleep_replicas=lambda: events.append("sleep"),
    )
    trainer.curr_step_profile = False
    trainer.global_steps = 2
    monkeypatch.setattr(
        "verl.trainer.ppo.v1.trainer_colocate_async.PPOTrainerColocateAsync.on_step_end",
        lambda self: events.append("weights_ready"),
    )
    trainer.on_sample_end()
    trainer.on_step_end()
    assert events == ["gate_close", ("abort", True), "checkpoint_ack", "sleep", "weights_ready", ("gate_open", 2)]
