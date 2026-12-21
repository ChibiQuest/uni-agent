"""CPU controls for tracing accepted Actor inputs and distinguishing all-zero GRPO groups."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from uni_agent.framework.framework import GatewayAgentFramework
from uni_agent.sandbox_pause import actor_trace
from uni_agent.sandbox_pause.trainer import SandboxPauseTrainer
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage, compute_policy_loss_vanilla
from verl.trainer.ppo.v1.trainer_colocate_async import PPOTrainerColocateAsync

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


def trace_trainer(folder):
    trainer = object.__new__(SandboxPauseTrainer)
    trainer.global_steps = 2
    pause = {"actor_trace_dir": str(folder) if folder else None}
    rollout = {"custom": {"agent_framework": {"sandbox_pause": pause}}}
    trainer.config = OmegaConf.create({"actor_rollout_ref": {"rollout": rollout}})
    return trainer


@pytest.mark.parametrize("wins", [True, False])
def test_cpu_grpo_actor_inputs_and_backward(tmp_path, monkeypatch, wins):
    # Deliberately unsorted and padded. A masked token must never count.
    keys = ["group_x_1_0", "pad", "group_x_0_0"]
    tags = [
        {
            "uid": "group_x",
            "min_global_steps": 0,
            "max_global_steps": 1,
            "pause_session_hash": hashlib.sha256(k.encode()).hexdigest(),
        }
        for k in keys
    ]
    tags[1] = {"is_padding": True}
    batch = SimpleNamespace(keys=keys, tags=tags, partition_id="train")
    mask = torch.tensor([[1, 0, 1], [0, 0, 0], [0, 1, 0]])
    scores = torch.tensor([[0.0, 0.0, float(wins)], [0.0] * 3, [0.0] * 3])
    advantages, _ = compute_grpo_outcome_advantage(scores, mask, ["x", "pad", "x"])
    data = {"advantages": advantages, "response_mask": mask, "rm_scores": scores, "responses": mask}

    def fetch(**kwargs):
        assert kwargs["keys"] == keys and kwargs["partition_id"] == "train"
        return {k: torch.nested.as_nested_tensor(list(data[k]), layout=torch.jagged) for k in kwargs["select_fields"]}

    monkeypatch.setattr(actor_trace.tq, "kv_batch_get", fetch)
    logits = torch.nn.Parameter(torch.zeros_like(scores))
    optimizer = torch.optim.SGD([logits], lr=0.1, foreach=False, fused=False)

    def update(self, given, metrics):
        assert given is batch and not list(tmp_path.iterdir())
        config = OmegaConf.create(
            {"clip_ratio": 0.2, "clip_ratio_low": None, "clip_ratio_high": None, "global_batch_info": {}}
        )
        loss, _ = compute_policy_loss_vanilla(logits.detach(), logits, advantages, mask, config=config)
        loss.backward()
        metrics.update({"actor/pg_loss": loss.item(), "actor/grad_norm": logits.grad.norm().item()})
        optimizer.step()
        return given

    monkeypatch.setattr(PPOTrainerColocateAsync, "_update_actor", update)
    assert trace_trainer(tmp_path)._update_actor(batch, {}) is batch
    (file,) = tmp_path.glob("update-*.json")
    record = json.loads(file.read_text())
    assert "group_x" not in file.read_text()
    assert record["step"] == 2
    assert (record["metrics"]["actor/grad_norm"] > 0) == wins
    assert [r["sibling"] for r in record["rows"]] == [1, 0]
    assert [r["tokens"] for r in record["rows"]] == [2, 1]
    for i, row in zip([0, 2], record["rows"], strict=True):
        assert row["session"] == tags[i]["pause_session_hash"]
        assert row["versions"] == [0, 1]
        assert row["nonzero_tokens"] == int(logits[i].count_nonzero()) == (row["tokens"] if wins else 0)
    assert not logits[~mask.bool()].count_nonzero()


def test_failed_update_never_produces_success_record(tmp_path, monkeypatch):
    def fail(*args):
        raise RuntimeError("simulated worker failure")

    monkeypatch.setattr(actor_trace, "actor_rows", lambda batch: [])
    monkeypatch.setattr(PPOTrainerColocateAsync, "_update_actor", fail)
    with pytest.raises(RuntimeError, match="worker failure"):
        trace_trainer(tmp_path)._update_actor(None, {})
    assert not list(tmp_path.iterdir())


def test_trace_disabled_does_not_read_tensors(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("read queue when tracing was disabled")

    monkeypatch.setattr(actor_trace.tq, "kv_batch_get", unexpected)
    monkeypatch.setattr(PPOTrainerColocateAsync, "_update_actor", lambda self, batch, metrics: batch)
    batch = object()
    assert trace_trainer(None)._update_actor(batch, {}) is batch


@pytest.mark.asyncio
async def test_trace_rides_session_tags_without_overwriting_siblings(monkeypatch):
    from uni_agent.framework import framework

    manager = object.__new__(GatewayAgentFramework)
    manager._trace_actor = True
    monkeypatch.setattr(manager, "_trajectory_to_tq_field_and_tag", lambda **kwargs: ({}, {}))
    monkeypatch.setattr(framework, "_list_of_tq_fields_to_tensordict", lambda data: data)
    written = []

    async def put(**kwargs):
        written.append(kwargs)

    monkeypatch.setattr(framework.tq, "async_kv_batch_put", put)
    for sibling in (0, 1):
        await manager._write_session_trajectories_to_tq(
            uid="same_group",
            session_index=sibling,
            trajectories=[None, None],
            sample_fields={"_pause_session_hash": f"s{sibling}"},
            global_steps=1,
            partition_id="train",
        )
    assert [item["keys"] for item in written] == [
        ["same_group_0_0", "same_group_0_1"],
        ["same_group_1_0", "same_group_1_1"],
    ]
    assert [t["pause_session_hash"] for item in written for t in item["tags"]] == ["s0", "s0", "s1", "s1"]


@pytest.mark.parametrize("as_nested", [False, True])
def test_loss_observer_matches_uninstrumented_verl_backward(tmp_path, as_nested):
    from tensordict import TensorDict

    from verl.workers.utils.losses import ppo_loss

    def ragged(a, b):
        return torch.nested.as_nested_tensor([torch.tensor(a), torch.tensor(b)], layout=torch.jagged)

    data = TensorDict(
        {
            "prompts": ragged([10, 11], [12]),
            "responses": ragged([5, 6, 7], [8, 9]),
            "response_mask": ragged([1, 0, 1], [1, 1]),
            "advantages": ragged([0.7, 0.0, 0.7], [0.0, 0.0]),
            "old_log_probs": ragged([-1.0] * 3, [-1.0] * 2),
        },
        batch_size=[2],
    )
    for k, v in {"dp_size": 1, "global_batch_size": 2, "batch_num_tokens": 4}.items():
        data.set_non_tensor(k, v)
    config = OmegaConf.create(
        dict(
            clip_ratio=0.2,
            clip_ratio_low=None,
            clip_ratio_high=None,
            global_batch_info={},
            loss_agg_mode="token-mean",
            loss_scale_factor=None,
            policy_loss={"loss_mode": "vanilla"},
            use_kl_loss=False,
        )
    )

    def backward(fn, **kwargs):
        values = torch.full((8,), -1.0, requires_grad=True)
        out = torch.nested.nested_tensor_from_jagged(values, torch.tensor([0, 5, 8])) if as_nested else values
        loss, _ = fn(config=config, model_output={"log_probs": out}, data=data, **kwargs)
        loss.backward()
        return loss.detach(), values.grad

    ref_loss, ref_grad = backward(ppo_loss)
    actual_loss, actual_grad = backward(actor_trace._observe_loss, directory=tmp_path, step=2)
    assert torch.equal(ref_loss, actual_loss) and torch.equal(ref_grad, actual_grad)
    (file,) = tmp_path.glob("backward-2-*.json")
    rows = json.loads(file.read_text())["rows"]
    assert [r["nonzero_grad_tokens"] for r in rows] == [2, 0]
    assert [r["response"] for r in rows] == [actor_trace.response_id(r) for r in data["responses"].unbind()]
