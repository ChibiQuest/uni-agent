"""Opt-in entry: python -m uni_agent.partial_rollout.main_ppo [normal VERL args]."""

from pathlib import Path

import hydra
import ray
from omegaconf import OmegaConf

import verl
from uni_agent.framework.entry import AgentFrameworkRolloutAdapter
from uni_agent.partial_rollout.trainer import PartialRolloutTrainer
from verl.trainer.main_ppo import run_ppo
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.utils.config import validate_config
from verl.utils.device import auto_set_device
from verl.utils.logging_utils import configure_verl_logging


def validate_partial_config(config):
    if not config.trainer.use_v1 or config.trainer.v1.trainer_mode != "colocate_async":
        raise ValueError("partial rollout v1 requires trainer.use_v1 + colocate_async")
    rollout = config.actor_rollout_ref.rollout
    if rollout.name != "vllm":
        raise ValueError("partial rollout v1 supports only vLLM")
    partial = rollout.custom.agent_framework.get("partial_rollout", {})
    if partial.get("enabled") is not True:
        raise ValueError("set rollout.custom.agent_framework.partial_rollout.enabled=true")
    configured_adapter = rollout.agent.get("agent_loop_manager_class")
    if configured_adapter != "uni_agent.framework.entry.AgentFrameworkRolloutAdapter":
        raise ValueError("partial rollout entry requires AgentFrameworkRolloutAdapter")
    if not config.actor_rollout_ref.hybrid_engine:
        raise ValueError("partial rollout v1 requires colocated hybrid_engine")


@ray.remote
class PartialTaskRunner:
    """Keep trainer_mode=colocate_async so VERL's topology/step logic is unchanged."""

    def run(self, config):
        import transfer_queue as tq

        configure_verl_logging()
        validate_partial_config(config)
        OmegaConf.resolve(config)
        config.transfer_queue.enable = True
        tq.init(config.transfer_queue)
        trainer = None
        adapter = None
        succeeded = False
        try:
            trainer = PartialRolloutTrainer(config=config)
            trainer.init()
            adapter = AgentFrameworkRolloutAdapter.create(
                config=config,
                llm_client=trainer.get_llm_client(),
                teacher_client=trainer.get_teacher_client(),
                reward_loop_worker_handles=trainer.get_reward_handles(),
            )
            adapter.resume(trainer.published_version)
            trainer.fit(adapter)
            succeeded = True
        finally:
            try:
                if adapter is not None:
                    # Training termination is not a partial pause: cancel live
                    # runners so their sandbox contexts can clean up.
                    ray.get(adapter.framework_worker.shutdown.remote(), timeout=120)
            finally:
                tracking = getattr(trainer, "logger", None)
                if tracking is not None:
                    tracking.finish(exit_code=0 if succeeded else 1)
                tq.close()


@hydra.main(
    config_path=str(Path(verl.__file__).parent / "trainer" / "config"), config_name="ppo_trainer", version_base=None
)
def main(config):
    auto_set_device(config)
    validate_partial_config(config)
    validate_config(config=config, use_reference_policy=need_reference_policy(config), use_critic=need_critic(config))
    run_ppo(config, task_runner_class=PartialTaskRunner)


if __name__ == "__main__":
    main()
