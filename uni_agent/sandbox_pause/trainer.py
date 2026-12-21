"""Add sandbox barriers to VERL colocate_async; retain its native sampler."""

from verl.trainer.ppo.v1.trainer_colocate_async import PPOTrainerColocateAsync


class SandboxPauseTrainer(PPOTrainerColocateAsync):
    def get_llm_client(self):
        client = super().get_llm_client()
        client.uniagent_sandbox_control = True
        return client

    def on_sample_end(self):
        self.agent_loop_manager.pause()
        self.checkpoint_manager.abort_replicas(reject_request=True)
        self.agent_loop_manager.wait_paused()
        self.checkpoint_manager.sleep_replicas()
        if self.curr_step_profile:
            self._stop_rollout_profiling()

    def _update_actor(self, batch, metrics):
        pause = self.config.actor_rollout_ref.rollout.custom.agent_framework.sandbox_pause
        directory = pause.get("actor_trace_dir")
        if not directory:
            return super()._update_actor(batch, metrics)

        from uni_agent.sandbox_pause.actor_trace import actor_rows, install_observer, save_update

        # Fetch after balancing, padding, GRPO and rollout correction. Keep
        # the native actor call and persist evidence only after it returns.
        rows = actor_rows(batch)
        if pause.get("trace_backward", False):
            install_observer(self, directory)
        updated = super()._update_actor(batch, metrics)
        save_update(directory, self.global_steps, rows, metrics)
        return updated

    def on_step_end(self):
        super().on_step_end()
        self.agent_loop_manager.resume(self.global_steps)
