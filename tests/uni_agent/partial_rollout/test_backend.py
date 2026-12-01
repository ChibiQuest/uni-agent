import asyncio

import pytest

from uni_agent.partial_rollout.backend import PartialRolloutBackend
from uni_agent.partial_rollout.lifecycle import TrajectoryLifecycleManager
from verl.workers.rollout.replica import TokenOutput

pytestmark = [pytest.mark.cpu, pytest.mark.level0, pytest.mark.asyncio]


def result(tokens, version, stop="stop"):
    return TokenOutput(
        token_ids=tokens, log_probs=[-0.2] * len(tokens), stop_reason=stop, extra_fields={"global_steps": version}
    )


async def test_partial_output_keeps_same_request_and_old_logprobs():
    control = TrajectoryLifecycleManager()
    control.resume(1)
    control.create("a")
    started, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def send(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            started.set()
            await release.wait()
            return result([11, 12], 1, "aborted")
        return result([13], 2)

    backend = PartialRolloutBackend(None, control, response_length=5, send=send)
    params = {"logprobs": True, "max_tokens": 5}
    request = asyncio.create_task(backend.generate("a", prompt_ids=[9], sampling_params=params))
    await started.wait()
    control.pause()
    release.set()
    await control.wait_drained()
    assert not request.done()
    snapshot = control.status("a")
    assert snapshot["confirmed_partial_tokens"] == 2
    assert len(snapshot["checkpoint_ids"]) == 1
    checkpoint = next(iter(control.records["a"].checkpoints.values()))
    assert checkpoint.output.log_probs == [-0.2, -0.2]
    assert checkpoint.prompt_ids == [9]
    control.resume(2)
    output = await request
    assert output.token_ids == [11, 12, 13]
    assert output.log_probs == [-0.2] * 3
    assert calls[1]["prompt_ids"] == [9, 11, 12]
    assert calls[1]["sampling_params"]["max_tokens"] == 3
    assert all(call["request_id"] == "a" for call in calls)
    assert params["max_tokens"] == 5
    assert output.extra_fields["min_global_steps"] == 1
    assert output.extra_fields["max_global_steps"] == 2
    assert output.extra_fields["behavior_segments"] == [
        {"start": 0, "end": 2, "version": 1},
        {"start": 2, "end": 3, "version": 2},
    ]
    assert not control.records["a"].checkpoints
    control.finish("a")


@pytest.mark.parametrize("fault", ["abort", "network", "version", "logprobs"])
async def test_faults_are_terminal_not_infinite_retries(fault):
    control = TrajectoryLifecycleManager()
    control.resume(1)
    control.create("a")
    calls = 0

    async def send(**kwargs):
        nonlocal calls
        calls += 1
        if fault == "network":
            raise ConnectionError("lost")
        part = result([1], 9 if fault == "version" else 1, "abort" if fault == "abort" else "stop")
        if fault == "logprobs":
            part.log_probs = []
        return part

    backend = PartialRolloutBackend(None, control, response_length=5, send=send)
    with pytest.raises((RuntimeError, ConnectionError)):
        await backend.generate("a", prompt_ids=[], sampling_params={"logprobs": True})
    assert calls == 1
    assert control.status("a")["status"] == "CANCELLED"
    control.finish("a")


async def test_finish_cancels_live_http_generation_and_releases_checkpoint():
    control = TrajectoryLifecycleManager()
    control.resume(1)
    control.create("a")
    started = asyncio.Event()

    async def send(**kwargs):
        started.set()
        await asyncio.Event().wait()

    request = asyncio.create_task(
        PartialRolloutBackend(None, control, response_length=5, send=send).generate(
            "a", prompt_ids=[], sampling_params={}
        )
    )
    await started.wait()
    control.finish("a")
    with pytest.raises(asyncio.CancelledError):
        await request
    assert not control.records


async def test_late_request_rejected_by_closed_vllm_gate_can_continue():
    control = TrajectoryLifecycleManager()
    control.resume(1)
    control.create("a")
    first = True

    async def send(**kwargs):
        nonlocal first
        if first:
            first = False
            control.pause()
            return TokenOutput(token_ids=[], log_probs=None, stop_reason="aborted", extra_fields={"global_steps": 1})
        return result([3], 2)

    request = asyncio.create_task(
        PartialRolloutBackend(None, control, response_length=5, send=send).generate(
            "a", prompt_ids=[], sampling_params={"logprobs": True}
        )
    )
    await asyncio.sleep(0)
    await control.wait_drained()
    assert not request.done()
    assert control.status("a")["oldest_behavior_version"] is None
    control.resume(2)
    output = await request
    assert output.token_ids == [3]
    assert output.extra_fields["min_global_steps"] == 2
    control.finish("a")
