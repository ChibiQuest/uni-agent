from collections import defaultdict

import pytest

from uni_agent.partial_rollout.replay_buffer import BehaviorVersionReplayBuffer

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


def test_filter_uses_oldest_behavior_not_submission_and_keeps_whole_groups():
    buffer = object.__new__(BehaviorVersionReplayBuffer)
    buffer.consumer_version = lambda: 4
    buffer.max_policy_lag = 2
    buffer.finished_keys = defaultdict(set, train={"old", "ok", "unknown", "future"})
    buffer.partitions = defaultdict(
        dict,
        train={
            "old_0": {"uid": "old", "min_global_steps": 1},
            "old_1": {"uid": "old", "min_global_steps": 4},
            "ok_0": {"uid": "ok", "min_global_steps": 2},
            "unknown_0": {"uid": "unknown"},
            "future_0": {"uid": "future", "min_global_steps": 5},
        },
    )
    assert buffer._stale_terminal_keys(99, "train") == {"old", "unknown", "future"}
    assert buffer._stale_terminal_keys(99, "val") == set()
