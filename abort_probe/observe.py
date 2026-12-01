"""Read-only observations around ORIGINAL methods, including live vLLM yields."""

import asyncio
import contextvars
import functools
import hashlib
import inspect
import json
import os
import time
from pathlib import Path
from uuid import uuid4

TURN = contextvars.ContextVar("abort_probe_turn", default=None)


def current_turn():
    return TURN.get()


def start_turn(session_id):
    turn = {"session_id": session_id, "turn_id": uuid4().hex, "initial_prompt": None, "tokens": []}
    return turn, TURN.set(turn)


def end_turn(token):
    TURN.reset(token)


def record(event, **fields):
    root = Path(os.environ["UNIAGENT_E2E_DIR"])
    fd = os.open(root / f"probe-{os.getpid()}.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a") as stream:
        stream.write(json.dumps({"event": event, "time": time.time(), **fields}, default=str) + "\n")


def sha(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


class RemoteGenerate:
    def __init__(self, server, turn):
        self.server, self.turn = server, turn

    async def remote(self, **kwargs):
        turn = self.turn
        engine_id = kwargs["request_id"]
        prompt = list(kwargs["prompt_ids"])
        if turn["initial_prompt"] is None:
            turn["initial_prompt"] = prompt
        expected = turn["initial_prompt"] + turn["tokens"]
        record(
            "rpc_submit",
            session_id=turn["session_id"],
            turn_id=turn["turn_id"],
            engine_request_id=engine_id,
            retained_tokens=len(turn["tokens"]),
            prefix_exact=prompt == expected,
            prompt_hash=sha(prompt),
        )
        try:
            output = await self.server.generate.remote(**kwargs)
            turn["tokens"].extend(output.token_ids)
            record(
                "rpc_return",
                session_id=turn["session_id"],
                turn_id=turn["turn_id"],
                engine_request_id=engine_id,
                stop_reason=output.stop_reason,
                token_ids=list(output.token_ids),
                log_probs=output.log_probs,
                version=output.extra_fields.get("global_steps"),
                cumulative_tokens=len(turn["tokens"]),
            )
            return output
        except BaseException as exc:
            record(
                "rpc_error",
                session_id=turn["session_id"],
                turn_id=turn["turn_id"],
                engine_request_id=engine_id,
                error_type=type(exc).__name__,
            )
            raise


class ServerProxy:
    def __init__(self, server, turn):
        self.generate = RemoteGenerate(server, turn)


def client_class():
    from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient

    class ObservedClient(FullyAsyncLLMServerClient):
        async def _acquire_server(self, request_id, **extra):
            server_id, server = await super()._acquire_server(request_id, **extra)
            turn = current_turn()
            if turn is None:
                raise RuntimeError("probe lost request correlation")
            return server_id, ServerProxy(server, turn)

    return ObservedClient


def install_gateway():
    import ray

    import uni_agent.gateway.gateway as module

    original = module._GatewayActor

    class ObservedGateway(original):
        async def _handle_anthropic_messages(self, *, session_id, payload):
            turn, token = start_turn(session_id)
            record("http_begin", session_id=session_id, turn_id=turn["turn_id"])
            try:
                result = await super()._handle_anthropic_messages(session_id=session_id, payload=payload)
                record(
                    "http_complete",
                    session_id=session_id,
                    turn_id=turn["turn_id"],
                    token_ids=turn["tokens"],
                    tokens_hash=sha(turn["tokens"]),
                )
                return result
            except BaseException as exc:
                record("http_error", session_id=session_id, turn_id=turn["turn_id"], error_type=type(exc).__name__)
                raise
            finally:
                end_turn(token)

        async def finalize_session(self, session_id):
            trajectories = await super().finalize_session(session_id)
            record(
                "gateway_final",
                session_id=session_id,
                trajectories=[
                    {
                        "response_ids": t.response_ids,
                        "response_mask": t.response_mask,
                        "response_logprobs": t.response_logprobs,
                    }
                    for t in trajectories
                ],
            )
            return trajectories

    module.GatewayActor = ray.remote(ObservedGateway)


def install_server():
    import verl.workers.rollout.vllm_rollout.vllm_async_server as module

    original = module.vLLMHttpServer

    class ObservedServer(original):
        async def launch_server(self, *args, **kwargs):
            result = await super().launch_server(*args, **kwargs)
            if self.node_rank != 0:
                return result
            original_generate = self.engine.generate

            @functools.wraps(original_generate)
            async def observed_generate(*gargs, **gkwargs):
                engine_id = gkwargs["request_id"]
                first = False
                try:
                    async for output in original_generate(*gargs, **gkwargs):
                        count = sum(len(item.token_ids) for item in output.outputs)
                        if count and not first:
                            first = True
                            record(
                                "vllm_first_token", engine_request_id=engine_id, version=self.global_steps, tokens=count
                            )
                        yield output
                except BaseException as exc:
                    record("vllm_stream_error", engine_request_id=engine_id, error_type=type(exc).__name__)
                    raise

            self.engine.generate = observed_generate
            record("server_instrumented", rank=self.replica_rank)
            return result

        async def generate(self, *args, **kwargs):
            record(
                "vllm_rpc_enter",
                engine_request_id=kwargs.get("request_id"),
                version=self.global_steps,
                gate_paused=self._submission_paused,
            )
            return await super().generate(*args, **kwargs)

        async def abort_all_requests(self, *args, **kwargs):
            record("vllm_abort_begin", version=self.global_steps, reject_request=kwargs.get("reject_request", False))
            result = await super().abort_all_requests(*args, **kwargs)
            record("vllm_abort_done", version=self.global_steps, **result)
            return result

        async def open_submission_gate(self):
            result = await super().open_submission_gate()
            record("vllm_gate_open", version=self.global_steps)
            return result

    module.vLLMHttpServer = ObservedServer


def install_framework():
    """Only track/clean live tasks; original episode and TQ implementation run unchanged."""
    import ray

    import uni_agent.framework.entry as entry
    from uni_agent.framework.framework import GatewayAgentFramework

    class ObservedFramework(GatewayAgentFramework):
        async def generate_sequences(self, *args, **kwargs):
            if not hasattr(self, "_probe_tasks"):
                self._probe_tasks = set()
            task = asyncio.current_task()
            self._probe_tasks.add(task)
            try:
                return await super().generate_sequences(*args, **kwargs)
            finally:
                self._probe_tasks.discard(task)

        async def _write_session_trajectories_to_tq(self, **kwargs):
            await super()._write_session_trajectories_to_tq(**kwargs)
            record(
                "tq_commit",
                uid=kwargs["uid"],
                session_index=kwargs["session_index"],
                trajectories=[
                    {
                        "response_ids": t.response_ids,
                        "response_mask": t.response_mask,
                        "response_logprobs": t.response_logprobs,
                    }
                    for t in kwargs["trajectories"]
                ],
            )

    class Worker:
        def __init__(self, **kwargs):
            from uni_agent.rl_insight.adapter import init_rollout_trace_config
            from verl.utils.transferqueue_utils import tq

            tq.init()
            init_rollout_trace_config(kwargs["config"])
            import uni_agent.framework.framework as framework_module

            framework_module.GatewayAgentFramework = ObservedFramework
            self.framework = entry.build_agent_framework(**kwargs)

        async def generate_sequences(self, prompts):
            return await self.framework.generate_sequences(prompts)

        async def probe_shutdown(self):
            tasks = list(getattr(self.framework, "_probe_tasks", set()))
            record("probe_cleanup_begin", pending_batches=len(tasks))
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            manager = self.framework.gateway_manager if hasattr(self.framework, "gateway_manager") else None
            if manager is not None and hasattr(manager, "shutdown"):
                await manager.shutdown()
            record("probe_cleanup_done")

    entry.AgentFrameworkWorker = ray.remote(Worker)


def record_sources():
    import uni_agent.framework.entry as entry
    import uni_agent.framework.framework as framework
    import uni_agent.gateway.gateway as gateway
    import verl.trainer.ppo.v1.trainer_colocate_async as trainer
    import verl.workers.rollout.llm_server as client

    record(
        "source_manifest",
        files={
            inspect.getfile(m): hashlib.sha256(Path(inspect.getfile(m)).read_bytes()).hexdigest()
            for m in (entry, gateway, framework, client, trainer)
        },
    )
