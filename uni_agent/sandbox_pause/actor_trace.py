"""Opt-in per-batch audit for partial rollouts. No prompt or response text is logged."""

import hashlib
import json
from functools import partial
from pathlib import Path
from uuid import uuid4

import transfer_queue as tq


def response_id(tokens):
    return hashlib.sha256(tokens.detach().cpu().numpy().astype("<i8", copy=False).tobytes()).hexdigest()


def actor_rows(batch):
    """Inspect the post-GRPO tensors for exactly the keys sent to update_actor."""
    fields = ["response_mask", "advantages", "rm_scores", "responses"]
    data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)
    masks, advantages, scores, responses = (data[name].unbind() for name in fields)
    rows = []
    values = zip(batch.keys, batch.tags, masks, advantages, scores, responses, strict=True)
    for key, tag, mask, advantage, score, response in values:
        if tag.get("is_padding"):
            continue
        uid, sibling, segment = key.rsplit("_", 2)
        if uid != str(tag["uid"]) or mask.shape != advantage.shape or mask.shape != score.shape:
            raise ValueError("Mismatched actor row")
        active = advantage[mask.bool()].float()
        rows.append(
            {
                "trajectory": hashlib.sha256(key.encode()).hexdigest(),
                "response": response_id(response),
                "group": hashlib.sha256(uid.encode()).hexdigest(),
                "session": tag["pause_session_hash"],
                "sibling": int(sibling),
                "segment": int(segment),
                "versions": [int(tag["min_global_steps"]), int(tag["max_global_steps"])],
                "reward": float(score.float().sum()),
                "tokens": active.numel(),
                "nonzero_tokens": int(active.count_nonzero()),
                "advantage_l1": float(active.abs().sum()),
            }
        )
    return rows


def save_update(directory, step, rows, metrics):
    """One file per successful Actor RPC, including multiple updates per step."""
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    result = {
        "step": int(step),
        "rows": rows,
        "metrics": {k: float(metrics[k]) for k in ("actor/grad_norm", "actor/pg_loss", "actor/lr") if k in metrics},
    }
    target = path / f"update-{step}-{uuid4().hex}.json"
    payload = json.dumps(result, allow_nan=False, separators=(",", ":"))
    temporary = target.with_suffix(".tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(target)


def _observe_loss(model_output, data, dp_group=None, *, config, directory, step):
    """Call VERL's stock loss and observe d(loss)/d(log_prob) without modifying it."""
    from verl.workers.utils.losses import ppo_loss
    from verl.workers.utils.padding import no_padding_2_padding

    log_probs = model_output["log_probs"]
    if log_probs.requires_grad:
        identities = [response_id(response) for response in data["responses"].unbind()]

        def observe(gradient):
            padded = no_padding_2_padding(gradient.detach(), data)
            rows = []
            for digest, grad in zip(identities, padded.unbind(), strict=True):
                rows.append(
                    {
                        "response": digest,
                        "nonzero_grad_tokens": int(grad.count_nonzero()),
                        "grad_l1": float(grad.float().abs().sum()),
                    }
                )
            target = Path(directory) / f"backward-{step}-{uuid4().hex}.json"
            target.write_text(json.dumps({"step": step, "rows": rows}, allow_nan=False), encoding="utf-8")

        log_probs.register_hook(observe)
    return ppo_loss(config=config, model_output=model_output, data=data, dp_group=dp_group)


def install_observer(trainer, directory):
    """Opt-in single-host PPO diagnostic. Do not replace a different loss family."""
    from verl.trainer.distillation import is_distillation_enabled
    from verl.utils.config import omega_conf_to_dataclass

    actor = omega_conf_to_dataclass(trainer.config.actor_rollout_ref.actor)
    correction = actor.policy_loss.get("rollout_correction") or {}
    if is_distillation_enabled(trainer.config.get("distillation")) or correction.get("score_centering"):
        raise ValueError("Backward tracing requires the native PPO loss")
    if actor.use_kl_loss or actor.entropy_coeff != 0 or trainer.config.trainer.nnodes != 1:
        raise ValueError("Backward tracing requires single-node PPO without auxiliary losses")
    Path(directory).mkdir(parents=True, exist_ok=True)
    handler = partial(_observe_loss, config=actor, directory=directory, step=int(trainer.global_steps))
    trainer.actor_rollout_wg.set_loss_fn(handler)
