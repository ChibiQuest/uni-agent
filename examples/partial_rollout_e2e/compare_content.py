"""Replay identical fragments through installed VERL clients; do not rewrite retry logic.

The RPC transport is a deterministic replay endpoint, NOT a live inference engine.
With --directory, fragments come from a separately executed real training run.
"""

import argparse
import asyncio
import hashlib
import inspect
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

from uni_agent.partial_rollout.backend import PartialRolloutBackend
from uni_agent.partial_rollout.lifecycle import TrajectoryLifecycleManager
from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient
from verl.workers.rollout.replica import TokenOutput


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


async def replay(fragments, prompt, params, mode):
    config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(
            rollout=SimpleNamespace(name="vllm", response_length=params["max_tokens"], full_determinism=True)
        )
    )
    if mode == "explicitly_disabled":
        config.async_training = SimpleNamespace(partial_rollout=False)
    client = FullyAsyncLLMServerClient(config)
    control = TrajectoryLifecycleManager()
    control.resume(fragments[0]["version"])
    control.create("comparison")
    calls = []

    async def remote(**kwargs):
        index = len(calls)
        calls.append({"prompt_ids": list(kwargs["prompt_ids"]), "sampling_params": dict(kwargs["sampling_params"])})
        fragment = fragments[index]
        if mode == "modified" and fragment["stop_reason"] in ("abort", "aborted") and index + 1 < len(fragments):
            control.pause()
            next_version = fragments[index + 1]["version"]
            asyncio.get_running_loop().call_later(0.01, control.resume, next_version)
        return TokenOutput(
            token_ids=list(fragment["token_ids"]),
            log_probs=list(fragment["log_probs"] or []),
            stop_reason=fragment["stop_reason"],
            extra_fields={"global_steps": fragment["version"]},
        )

    async def acquire(*args, **kwargs):
        return "replayed-server", SimpleNamespace(generate=SimpleNamespace(remote=remote))

    # Only the RPC boundary is replaced. Both original generate methods execute unchanged.
    client._acquire_server = acquire
    client._release_server = lambda *args, **kwargs: None
    backend = (
        PartialRolloutBackend(client, control, response_length=params["max_tokens"]) if mode == "modified" else client
    )
    output = await backend.generate("comparison", prompt_ids=list(prompt), sampling_params=dict(params))
    expected_ids = sum((f["token_ids"] for f in fragments), [])
    expected_probs = sum((f["log_probs"] or [] for f in fragments), [])
    prefixes = []
    for index, call in enumerate(calls):
        previous = sum((f["token_ids"] for f in fragments[:index]), [])
        prefixes.append(call["prompt_ids"] == prompt + previous)
    return {
        "mode": mode,
        "attempts": len(calls),
        "output_tokens": len(output.token_ids),
        "expected_tokens": len(expected_ids),
        "tokens_exact": output.token_ids == expected_ids,
        "logprobs_exact": output.log_probs == expected_probs,
        "resume_inputs_exact": all(prefixes),
        "output_sha256": digest(output.token_ids),
        "expected_sha256": digest(expected_ids),
        "stop_reason": output.stop_reason,
        "min_version": output.extra_fields.get("min_global_steps"),
        "max_version": output.extra_fields.get("max_global_steps"),
    }


async def gateway_synthetic(mode):
    import httpx

    from tests.uni_agent.support import FakeTokenizer
    from uni_agent.gateway.config import GatewayActorConfig
    from uni_agent.gateway.gateway import _GatewayActor

    tokenizer = FakeTokenizer()
    parts = ["PREFIX_A|", "MIDDLE_B|", "TAIL_C"]
    config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(
            rollout=SimpleNamespace(name="vllm", response_length=100, full_determinism=True)
        )
    )
    if mode == "explicitly_disabled":
        config.async_training = SimpleNamespace(partial_rollout=False)
    client = FullyAsyncLLMServerClient(config)
    actor = _GatewayActor(
        GatewayActorConfig(
            tokenizer=tokenizer,
            prompt_length=1000,
            response_length=100,
            partial_rollout={"enabled": mode == "modified"},
        ),
        backend=client,
    )
    actor._server_base_url = "http://test"
    await actor.create_session("comparison")
    if mode == "modified":
        await actor.lifecycle_control("resume", version=0)
    attempts = 0

    async def remote(**kwargs):
        nonlocal attempts
        index = attempts
        attempts += 1
        if index < 2 and mode == "modified":
            actor._lifecycle.pause()
            asyncio.get_running_loop().call_later(0.01, actor._lifecycle.resume, index + 1)
        ids = tokenizer.encode(parts[index])
        return TokenOutput(
            token_ids=ids,
            log_probs=[-0.1 * (index + 1)] * len(ids),
            stop_reason="aborted" if index < 2 else "stop",
            extra_fields={"global_steps": index},
        )

    async def acquire(*args, **kwargs):
        return "replayed", SimpleNamespace(generate=SimpleNamespace(remote=remote))

    client._acquire_server = acquire
    client._release_server = lambda *args, **kwargs: None
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=actor._app), base_url="http://test") as http:
        response = await http.post(
            "/sessions/comparison/v1/messages",
            json={"model": "test", "max_tokens": 80, "messages": [{"role": "user", "content": "audit"}]},
        )
    response.raise_for_status()
    text = "".join(block.get("text", "") for block in response.json()["content"])
    trajectories = await actor.finalize_session("comparison")
    model_ids = [
        token for t in trajectories for token, mask in zip(t.response_ids, t.response_mask, strict=True) if mask
    ]
    expected = "".join(parts)
    return {
        "mode": mode,
        "http_text": text,
        "expected_text": expected,
        "http_exact": text == expected,
        "trajectory_text": tokenizer.decode(model_ids),
        "trajectory_exact": model_ids == tokenizer.encode(expected),
        "attempts": attempts,
    }


async def main(args):
    report = {
        "comparison_type": "deterministic RPC replay of unchanged installed client code",
        "original_client_file": inspect.getfile(FullyAsyncLLMServerClient),
        "original_client_sha256": hashlib.sha256(
            Path(inspect.getfile(FullyAsyncLLMServerClient)).read_bytes()
        ).hexdigest(),
    }
    if not args.directory:
        report["gateway_cases"] = [
            await gateway_synthetic(mode) for mode in ("original_colocate_async", "modified", "explicitly_disabled")
        ]
    else:
        root = Path(args.directory)
        events = []
        for path in root.glob("content-*.jsonl"):
            events.extend(json.loads(line) for line in path.read_text().splitlines())
        events.sort(key=lambda e: e["time"])
        checkpoints = defaultdict(list)
        sessions = {}
        tq_fields = []
        for event in events:
            if "checkpoint_id" in event:
                checkpoints[event["checkpoint_id"]].append(event)
            elif event["event"] == "gateway_final":
                sessions[event["session_id"]] = event["trajectories"]
            elif event["event"] == "tq_committed":
                tq_fields.extend(event["fields"])
        results = []
        for cid, entries in checkpoints.items():
            fragments = [e for e in entries if e["event"] == "fragment"]
            finals = [e for e in entries if e["event"] == "final"]
            if not finals or not any(f["token_ids"] and f["stop_reason"] in ("aborted", "abort") for f in fragments):
                continue
            request = entries[0]
            final = finals[-1]
            ids = sum((f["token_ids"] for f in fragments), [])
            probs = sum((f["log_probs"] or [] for f in fragments), [])
            input_exact = all(
                f["prompt_ids"] == request["prompt_ids"] + sum((prev["token_ids"] for prev in fragments[:i]), [])
                for i, f in enumerate(fragments)
            )

            # A generated span must appear unchanged and be labelled as model output.
            def span_ok(tokens, mask, values, ids=ids, probs=probs):
                for offset in range(len(tokens) - len(ids) + 1):
                    if tokens[offset : offset + len(ids)] == ids and all(mask[offset : offset + len(ids)]):
                        return values is not None and all(
                            abs(a - b) < 1e-5 for a, b in zip(values[offset : offset + len(ids)], probs, strict=True)
                        )
                return False

            trajectories = sessions.get(request["rollout_id"], [])
            gateway_ok = any(
                span_ok(t["response_ids"], t["response_mask"], t["response_logprobs"]) for t in trajectories
            )
            tq_ok = any(span_ok(f["responses"], f["response_mask"], f.get("rollout_log_probs")) for f in tq_fields)
            modes = [
                await replay(fragments, request["prompt_ids"], request["sampling_params"], mode)
                for mode in ("original_colocate_async", "modified", "explicitly_disabled")
            ]
            results.append(
                {
                    "checkpoint_id": cid,
                    "rollout_id": request["rollout_id"],
                    "fragment_lengths": [len(f["token_ids"]) for f in fragments],
                    "versions": [f["version"] for f in fragments],
                    "live_final_tokens_exact": final["token_ids"] == ids,
                    "live_final_logprobs_exact": final["log_probs"] == probs,
                    "live_resume_inputs_exact": input_exact,
                    "gateway_trajectory_contains_exact_span": gateway_ok,
                    "tq_committed_contains_exact_span": tq_ok,
                    "replay": modes,
                }
            )
        report["real_completed_partial_requests"] = results
        report["unfinished_partial_requests"] = sum(
            any(e["event"] == "fragment" and e["stop_reason"] in ("abort", "aborted") and e["token_ids"] for e in es)
            and not any(e["event"] == "final" for e in es)
            for es in checkpoints.values()
        )
        report["live_content_retention_passed"] = bool(results) and all(
            r["live_final_tokens_exact"]
            and r["live_final_logprobs_exact"]
            and r["live_resume_inputs_exact"]
            and r["gateway_trajectory_contains_exact_span"]
            for r in results
        )
        report["some_partial_content_committed_to_training_queue"] = any(
            r["tq_committed_contains_exact_span"] for r in results
        )
        report["counts"] = {
            "completed_partial_generations": len(results),
            "gateway_finalized": sum(r["gateway_trajectory_contains_exact_span"] for r in results),
            "tq_committed": sum(r["tq_committed_contains_exact_span"] for r in results),
        }
        for mode in ("original_colocate_async", "modified"):
            report[f"{mode}_replay_passed"] = bool(results) and all(
                m["tokens_exact"] and m["logprobs_exact"] and m["resume_inputs_exact"]
                for r in results
                for m in r["replay"]
                if m["mode"] == mode
            )
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory")
    parser.add_argument("--output", required=True)
    asyncio.run(main(parser.parse_args()))
