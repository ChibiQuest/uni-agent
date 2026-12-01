"""VERL v1 colocate_async integration without modifying the shared /verl tree."""

from uni_agent.partial_rollout.audit import emit, finish_tool_probe, publish_version
from uni_agent.partial_rollout.replay_buffer import BehaviorVersionReplayBuffer
from verl.trainer.ppo.v1.trainer_colocate_async import PPOTrainerColocateAsync


class PartialRolloutTrainer(PPOTrainerColocateAsync):
    def get_llm_client(self):
        client = super().get_llm_client()
        client.uniagent_partial_control = True
        return client

    def _build_replay_buffer(self):
        cfg = self.config.trainer.v1.sampler
        partial = self.config.actor_rollout_ref.rollout.custom.agent_framework.partial_rollout
        if (cfg.get("custom_sampler") or {}).get("path"):
            raise ValueError("partial rollout v1 owns the sampler; custom samplers are not supported")
        return BehaviorVersionReplayBuffer(
            trainer_mode=self.trainer_mode,
            trainer_config=self.config.trainer.v1.colocate_async,
            max_off_policy_threshold=None,  # Replaced by actual behavior-version checks.
            max_off_policy_strategy="drop",
            sampler_kwargs=cfg.sampler_kwargs,
            refill_fn=self._add_prompts_to_generate,
            filter_groups_metric=self._resolve_filter_groups_metric(),
            consumer_version=lambda: self.published_version,
            max_policy_lag=int(partial.get("max_policy_lag", 2)),
        )

    def on_init_end(self):
        super().on_init_end()
        self.published_version = self.global_steps
        publish_version(self.published_version)

    def on_sample_end(self):
        emit("pause_requested", step=self.global_steps, rollouts=self.agent_loop_manager.pause())
        # Late Ray RPCs must return an empty aborted fragment, not park behind
        # vLLM's gate: otherwise our drain barrier and engine resume deadlock.
        self.checkpoint_manager.abort_replicas(reject_request=True)
        # This barrier confirms the partial output reached its owner. A stuck
        # request fails the step; it must not be reported as safely checkpointed.
        emit("pause_ack", step=self.global_steps, rollouts=self.agent_loop_manager.wait_paused())
        self.checkpoint_manager.sleep_replicas()
        if self.curr_step_profile:
            self._stop_rollout_profiling()

    def on_step_end(self):
        super().on_step_end()
        self.published_version = self.global_steps
        # super returns only after weight transfer + engine resume. The Gateway
        # gate stays closed throughout even if VERL wakes its own gate earlier.
        self.agent_loop_manager.resume(self.published_version)
        publish_version(self.published_version)
        finish_tool_probe(self.published_version)
