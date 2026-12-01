"""Filter whole finished prompt groups using their actual oldest token version."""

from verl.trainer.ppo.v1.replay_buffer import ReplayBufferAsync


class BehaviorVersionReplayBuffer(ReplayBufferAsync):
    def __init__(self, *args, consumer_version, max_policy_lag, **kwargs):
        self.consumer_version = consumer_version
        self.max_policy_lag = max_policy_lag
        super().__init__(*args, **kwargs)

    def _stale_terminal_keys(self, global_steps, partition_id):
        if partition_id == "val":
            return set()
        versions = {}
        for tag in self.partitions[partition_id].values():
            versions.setdefault(tag.get("uid"), []).append(tag.get("min_global_steps"))
        current = self.consumer_version()
        stale = set()
        for uid in self.finished_keys[partition_id]:
            group_versions = versions.get(uid, [])
            if not group_versions or any(type(version) is not int for version in group_versions):
                stale.add(uid)  # Unknown behavior version must not bypass the bound.
            elif min(group_versions) > current or current - min(group_versions) > self.max_policy_lag:
                stale.add(uid)
        return stale
