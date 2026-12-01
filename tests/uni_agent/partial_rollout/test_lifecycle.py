import asyncio

import pytest

from uni_agent.partial_rollout.lifecycle import RolloutStopped, TrajectoryLifecycleManager

pytestmark = [pytest.mark.cpu, pytest.mark.level0, pytest.mark.asyncio]


async def test_tool_can_finish_after_new_version_without_extra_pause():
    manager = TrajectoryLifecycleManager()
    manager.resume(1)
    manager.create("tool")
    manager.observe("tool", 1)
    manager.pause()
    assert manager.status("tool")["status"] == "GENERATION_PAUSED"
    assert manager.status("tool")["environment_quiescent"] is False
    manager.resume(2)
    assert await manager.admitted("tool") == (2, 1)
    assert manager.status("tool")["oldest_behavior_version"] == 1
    manager.finish("tool")


async def test_long_tool_crossing_multiple_updates_expires_and_wakes_owner():
    manager = TrajectoryLifecycleManager(max_policy_lag=2)
    manager.resume(1)
    manager.create("tool")
    manager.observe("tool", 1)
    watcher = asyncio.create_task(manager.wait_failure("tool"))
    manager.pause()
    manager.resume(3)
    assert manager.status("tool")["reason"] is None
    manager.pause()
    manager.resume(4)
    assert await watcher == "policy_lag_exceeded"
    with pytest.raises(RolloutStopped, match="policy_lag"):
        await manager.admitted("tool")
    manager.finish("tool")


async def test_pause_timeout_is_wall_time_and_repeated_pause_does_not_reset_it():
    manager = TrajectoryLifecycleManager(pause_timeout_s=0.03)
    manager.create("a")
    since = manager.records["a"].paused_at
    manager.pause()
    assert manager.records["a"].paused_at == since
    with pytest.raises(RolloutStopped, match="pause_timeout"):
        await asyncio.wait_for(manager.admitted("a"), 1)
    manager.finish("a")


async def test_manual_pause_is_not_cleared_by_global_resume():
    manager = TrajectoryLifecycleManager()
    manager.resume(1)
    manager.create("a")
    manager.pause("a")
    manager.pause()
    manager.resume(2)
    assert manager.status("a")["status"] == "GENERATION_PAUSED"
    waiter = asyncio.create_task(manager.admitted("a"))
    await asyncio.sleep(0)
    assert not waiter.done()
    manager.resume(2, "a")
    assert (await waiter)[0] == 2
    with pytest.raises(ValueError, match="older"):
        manager.resume(1)
    manager.finish("a")


async def test_pause_is_requested_until_all_inflight_outputs_arrive():
    manager = TrajectoryLifecycleManager(drain_timeout_s=0.02)
    manager.resume(0)
    manager.create("a")
    manager.activity("a", 1)
    assert manager.pause()[0]["status"] == "PAUSE_REQUESTED"
    with pytest.raises(TimeoutError):
        await manager.wait_drained()
    manager.activity("a", -1)
    assert (await manager.wait_drained())[0]["status"] == "GENERATION_PAUSED"
    manager.finish("a")
