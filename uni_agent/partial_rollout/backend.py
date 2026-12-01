"""Event-driven partial generation over VERL's single-attempt LLM client."""

from __future__ import annotations

import asyncio

import numpy as np

from uni_agent.partial_rollout.audit import emit
from uni_agent.partial_rollout.content_audit import record as record_content
from uni_agent.partial_rollout.lifecycle import RolloutStopped, TrajectoryLifecycleManager
from verl.workers.rollout.llm_server import LLMServerClient
from verl.workers.rollout.replica import TokenOutput


class PartialRolloutBackend:
    def __init__(self, client, lifecycle: TrajectoryLifecycleManager, *, response_length: int, send=None):
        self.lifecycle = lifecycle
        self.response_length = response_length
        # Deliberately bypass FullyAsyncLLMServerClient's polling retry loop.
        self._send = send or (lambda **kwargs: LLMServerClient.generate(client, **kwargs))

    async def generate(self, request_id, *, prompt_ids, sampling_params, **kwargs):
        control = self.lifecycle
        params = dict(sampling_params)
        limit_key = "max_new_tokens" if "max_new_tokens" in params and "max_tokens" not in params else "max_tokens"
        budget = params.get(limit_key, self.response_length)
        if type(budget) is not int or budget <= 0:
            raise ValueError("a positive cumulative response token budget is required")
        params[limit_key] = budget
        output = TokenOutput(token_ids=[], log_probs=[] if params.get("logprobs") else None, num_preempted=0)
        checkpoint = control.checkpoint(request_id, prompt_ids, params, output)
        record_content(
            "request",
            checkpoint_id=checkpoint.checkpoint_id,
            rollout_id=request_id,
            prompt_ids=list(prompt_ids),
            sampling_params=dict(params),
        )
        record = control.records[request_id]
        task = asyncio.current_task()
        record.tasks.add(task)
        cached_tokens = None
        try:
            while True:
                version, epoch = await control.admitted(request_id)
                emit(
                    "generation_attempt",
                    rollout_id=request_id,
                    checkpoint_id=checkpoint.checkpoint_id,
                    version=version,
                    retained_tokens=len(output.token_ids),
                    remaining_tokens=params[limit_key],
                )
                control.activity(request_id, 1)
                try:
                    part = await self._send(
                        request_id=request_id,
                        prompt_ids=list(prompt_ids) + output.token_ids,
                        sampling_params=dict(params),
                        **kwargs,
                    )
                    record_content(
                        "fragment",
                        checkpoint_id=checkpoint.checkpoint_id,
                        rollout_id=request_id,
                        prompt_ids=list(prompt_ids) + output.token_ids,
                        sampling_params=dict(params),
                        token_ids=list(part.token_ids),
                        log_probs=part.log_probs,
                        stop_reason=part.stop_reason,
                        version=part.extra_fields.get("global_steps"),
                    )
                    if control.records[request_id].terminal:
                        raise RolloutStopped(control.records[request_id].reason)
                    start = len(output.token_ids)
                    if part.token_ids:
                        actual = part.extra_fields.get("global_steps")
                        if type(actual) is not int or actual != version:
                            raise RuntimeError(f"unexpected behavior version: admitted={version}, reported={actual}")
                        control.observe(request_id, actual)
                        checkpoint.segments.append(
                            {"start": start, "end": start + len(part.token_ids), "version": actual}
                        )
                    output.token_ids.extend(part.token_ids)
                    if output.log_probs is not None:
                        if (part.token_ids and part.log_probs is None) or (
                            part.log_probs is not None and len(part.log_probs) != len(part.token_ids)
                        ):
                            raise RuntimeError("partial token/logprob alignment failure")
                        output.log_probs.extend(part.log_probs or [])
                    if part.routed_experts is not None and part.token_ids:
                        output.routed_experts = (
                            part.routed_experts
                            if output.routed_experts is None
                            else np.concatenate([output.routed_experts, part.routed_experts[-len(part.token_ids) :]])
                        )
                    output.num_preempted += part.num_preempted or 0
                    output.stop_reason = part.stop_reason
                    emit(
                        "generation_fragment",
                        rollout_id=request_id,
                        checkpoint_id=checkpoint.checkpoint_id,
                        version=part.extra_fields.get("global_steps"),
                        stop_reason=part.stop_reason,
                        tokens=len(part.token_ids),
                        cumulative_tokens=len(output.token_ids),
                        logprobs=len(output.log_probs or []),
                    )
                    if cached_tokens is None:
                        cached_tokens = part.extra_fields.get("num_cached_tokens")
                    params[limit_key] = budget - len(output.token_ids)
                    if params[limit_key] < 0:
                        raise RuntimeError("backend exceeded cumulative token budget")
                finally:
                    control.activity(request_id, -1)
                if not params[limit_key]:
                    output.stop_reason = "length"
                    break
                if part.stop_reason not in ("aborted", "abort"):
                    break
                # Only an explicit training pause authorizes partial continuation.
                # Faults and unknown aborts fail closed instead of busy-retrying.
                if not control.global_paused and control.epoch == epoch:
                    raise RuntimeError("unexpected backend abort outside a training pause")
            # Hold even naturally completed responses while the environment is
            # suspended: releasing one could start a tool during the train phase.
            if control.sandboxes is not None:
                await control.admitted(request_id)
            versions = [segment["version"] for segment in checkpoint.segments]
            output.extra_fields.update(
                global_steps=versions[-1] if versions else version,
                min_global_steps=min(versions) if versions else None,
                max_global_steps=max(versions) if versions else None,
                behavior_segments=checkpoint.segments,
                num_cached_tokens=cached_tokens,
            )
            record_content(
                "final",
                checkpoint_id=checkpoint.checkpoint_id,
                rollout_id=request_id,
                token_ids=output.token_ids,
                log_probs=output.log_probs,
                stop_reason=output.stop_reason,
                extra_fields=output.extra_fields,
            )
            return output
        except Exception as exc:
            control.cancel(request_id, f"generation_failed: {type(exc).__name__}: {exc}")
            raise
        finally:
            record.tasks.discard(task)
            # Completed turns are committed by GatewaySession. Retain only live
            # requests here, avoiding unbounded duplicate trajectory storage.
            record = control.records.get(request_id)
            if record is not None:
                record.checkpoints.pop(checkpoint.checkpoint_id, None)
