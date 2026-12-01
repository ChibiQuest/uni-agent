"""True baseline-vs-modified training, no wait between updates, bounded final drain."""

import json
import os
import time
from pathlib import Path

import hydra
import ray
from omegaconf import OmegaConf

import verl
from abort_probe.observe import client_class, install_framework, install_gateway, install_server, record, record_sources
from uni_agent.partial_rollout.audit import publish_version
from verl.trainer.main_ppo import run_ppo
from verl.trainer.ppo.v1.trainer_colocate_async import PPOTrainerColocateAsync
from verl.utils.device import auto_set_device
from verl.utils.logging_utils import configure_verl_logging


def final_drain(timeout=600):
    root = Path(os.environ["UNIAGENT_E2E_DIR"])
    record("final_drain_begin", timeout=timeout)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        events = []
        for path in root.glob("probe-*.jsonl"):
            for line in path.read_text().splitlines():
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        aborted_sessions = {
            e["session_id"]
            for e in events
            if e["event"] == "rpc_return" and e["stop_reason"] in ("abort", "aborted") and e["token_ids"]
        }
        finalized = {e["session_id"] for e in events if e["event"] == "gateway_final"}
        if aborted_sessions and aborted_sessions <= finalized:
            # Let group-level TQ publication complete; no new weight update occurs.
            time.sleep(5)
            record("final_drain_done", aborted_sessions=len(aborted_sessions))
            return
        time.sleep(2)
    record("final_drain_timeout")


@ray.remote
class ProbeTaskRunner:
    def run(self, config):
        import transfer_queue as tq

        import uni_agent.framework.entry as entry

        configure_verl_logging()
        record_sources()
        install_server()
        install_gateway()
        install_framework()
        Client = client_class()
        baseline = os.environ["UNIAGENT_ABORT_PROBE_MODE"] == "baseline"
        if baseline:
            parent = PPOTrainerColocateAsync
        else:
            from uni_agent.partial_rollout.trainer import PartialRolloutTrainer

            parent = PartialRolloutTrainer

        class ObservedTrainer(parent):
            def get_llm_client(self):
                client = self.llm_server_manager.get_client(client_cls=Client)
                if not baseline:
                    client.uniagent_partial_control = True
                return client

            def on_init_end(self):
                super().on_init_end()
                if baseline:
                    publish_version(self.global_steps)

            def on_sample_end(self):
                record("training_cut_begin", step=self.global_steps)
                super().on_sample_end()
                record("training_cut_done", step=self.global_steps)

            def on_step_end(self):
                record("weight_update_begin", step=self.global_steps)
                super().on_step_end()
                if baseline:
                    publish_version(self.global_steps)
                record("weight_update_done", step=self.global_steps)

        OmegaConf.resolve(config)
        config.transfer_queue.enable = True
        tq.init(config.transfer_queue)
        adapter = trainer = None
        succeeded = False
        try:
            trainer = ObservedTrainer(config=config)
            trainer.init()
            adapter = entry.AgentFrameworkRolloutAdapter.create(
                config=config,
                llm_client=trainer.get_llm_client(),
                teacher_client=trainer.get_teacher_client(),
                reward_loop_worker_handles=trainer.get_reward_handles(),
            )
            if not baseline:
                adapter.resume(trainer.published_version)
            trainer.fit(adapter)
            record("training_finished")
            final_drain()
            succeeded = True
        finally:
            try:
                if adapter is not None:
                    ray.get(adapter.framework_worker.probe_shutdown.remote(), timeout=120)
            finally:
                logger = getattr(trainer, "logger", None)
                if logger:
                    logger.finish(exit_code=0 if succeeded else 1)
                tq.close()


@hydra.main(
    config_path=str(Path(verl.__file__).parent / "trainer" / "config"), config_name="ppo_trainer", version_base=None
)
def main(config):
    auto_set_device(config)
    run_ppo(config, task_runner_class=ProbeTaskRunner)


if __name__ == "__main__":
    main()
