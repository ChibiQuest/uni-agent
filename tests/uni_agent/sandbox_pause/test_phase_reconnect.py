"""One client call across multiple admission epochs, with real HTTP and VERL retries."""

import asyncio
import json
import socket
import subprocess
import sys

import httpx
import pytest
import uvicorn

from tests.uni_agent.sandbox_pause.support import NativeRoutingClient
from tests.uni_agent.support import FakeTokenizer
from uni_agent.gateway.config import GatewayActorConfig
from uni_agent.gateway.gateway import _GatewayActor
from verl.workers.rollout.replica import TokenOutput

pytestmark = [pytest.mark.cpu, pytest.mark.level0, pytest.mark.asyncio]


async def reference_trajectory(ids, body):
    """One unpaused request. num_turns is a message-history metric, not a POST count."""

    async def reference(**kwargs):
        return TokenOutput(
            token_ids=ids, log_probs=[-v / 100 for v in ids], stop_reason="stop", extra_fields={"global_steps": 0}
        )

    routing = NativeRoutingClient(reference)
    actor = _GatewayActor(
        GatewayActorConfig(
            tokenizer=FakeTokenizer(), prompt_length=1000, response_length=100, sandbox_pause={"enabled": True}
        ),
        backend=routing,
    )
    actor._server_base_url = "http://test"
    await actor.create_session("reference", sampling_params={"logprobs": True, "max_tokens": 12})
    await actor.lifecycle_control("resume", version=0)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=actor._app), base_url="http://test") as client:
            response = await client.post("/sessions/reference/v1/chat/completions", json=body)
            assert response.status_code == 200
        assert len(routing.calls) == 1
        (trajectory,) = await actor.finalize_session("reference")
        return trajectory
    finally:
        await actor.abort_session("reference")


async def until(predicate):
    async with asyncio.timeout(8):
        while not predicate():
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("scenario", ["admission", "no_output", "two_decodes", "delivery"])
async def test_reconnect_during_pause_preserves_one_trajectory(tmp_path, scenario):
    # An empty aborted return models the observable contract shared by engine
    # queueing and prefill. Only the separate NPU probe observes the engine stage.
    segments = {
        "admission": ["ANSWER"],
        "no_output": ["", "ANSWER"],
        "two_decodes": ["AN", "SW", "ER"],
        "delivery": ["ANSWER"],
    }[scenario]
    ids = FakeTokenizer().encode("ANSWER")
    entered, release = asyncio.Queue(), asyncio.Queue()
    seen = []
    current_epoch = 0

    async def respond(**kwargs):
        index = len(routing.calls) - 1
        if scenario != "admission" and (index < len(segments) - 1 or scenario == "delivery"):
            entered.put_nowait(index)
            await release.get()
        piece = FakeTokenizer().encode(segments[index])
        return TokenOutput(
            token_ids=piece,
            log_probs=[-v / 100 for v in piece],
            stop_reason="stop" if index == len(segments) - 1 else "aborted",
            extra_fields={"global_steps": current_epoch},
        )

    routing = NativeRoutingClient(respond)
    actor = _GatewayActor(
        GatewayActorConfig(
            tokenizer=FakeTokenizer(), prompt_length=1000, response_length=100, sandbox_pause={"enabled": True}
        ),
        backend=routing,
    )
    actor._server_base_url = "http://test"
    await actor.create_session("one", sampling_params={"logprobs": True, "max_tokens": 12})
    if scenario != "admission":
        await actor.lifecycle_control("resume", version=0)

    async def observe_http(scope, receive, send):
        if scope["type"] == "http":
            seen.append(dict(scope["headers"])[b"x-uniagent-request-id"])
        await actor._app(scope, receive, send)

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    server = uvicorn.Server(uvicorn.Config(observe_http, log_level="error", lifespan="off"))
    serving = asyncio.create_task(server.serve(sockets=[listener]))
    process = request = None
    try:
        await until(lambda: server.started)
        with (tmp_path / "relay.log").open("wb") as log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uni_agent.sandbox_pause.callback_relay",
                    f"http://127.0.0.1:{listener.getsockname()[1]}/sessions/one",
                    str(tmp_path),
                ],
                stdout=log,
                stderr=log,
            )
        ready = tmp_path / "ready.json"
        await until(lambda: ready.exists() and ready.stat().st_size)
        port = json.loads(ready.read_text())["port"]
        body = {"model": "test", "messages": [{"role": "user", "content": "hello"}]}
        async with httpx.AsyncClient(timeout=24, trust_env=False) as client:
            request = asyncio.create_task(client.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body))
            for index in range(max(1, len(segments) - 1)):
                if scenario == "admission":
                    await until(lambda: actor._lifecycle.waiting("one"))
                    assert not routing.calls
                else:
                    assert await asyncio.wait_for(entered.get(), 6) == index
                    await actor.lifecycle_control("pause")
                    release.put_nowait(None)
                await asyncio.wait_for(actor.lifecycle_control("drain"), 6)
                assert actor._lifecycle.waiting("one")
                calls = len(routing.calls)
                assert calls == (0 if scenario == "admission" else index + 1)
                await actor.lifecycle_control("restore", version=current_epoch + 1)
                # Match the coordinator's restore signal. Require a new incoming
                # HTTP attempt while the original generation is still parked.
                count = len(seen)
                (tmp_path / "resume").write_text(str(index + 1))
                await until(lambda: len(seen) > count)
                assert not request.done() and len(routing.calls) == calls
                assert len(set(seen)) == 1
                current_epoch += 1
                await actor.lifecycle_control("resume", version=current_epoch)
            reply = await asyncio.wait_for(request, 8)
            assert reply.status_code == 200, reply.text
            assert reply.json()["choices"][0]["message"]["content"] == "ANSWER"
        assert len(routing.calls) == len(segments) == len(routing.releases)
        assert len(seen) >= 2 and len(set(seen)) == 1
        original = routing.calls[0]
        for i, call in enumerate(routing.calls):
            prefix = FakeTokenizer().encode("".join(segments[:i]))
            assert call["prompt_ids"] == original["prompt_ids"] + prefix
            assert call["sampling_params"]["max_tokens"] == original["sampling_params"]["max_tokens"] - len(prefix)
        (trajectory,) = await actor.finalize_session("one")
        reference = await reference_trajectory(ids, body)
        assert trajectory.num_turns == reference.num_turns
        assert trajectory.prompt_ids == reference.prompt_ids
        assert trajectory.response_ids == reference.response_ids
        assert trajectory.response_mask == reference.response_mask
        assert trajectory.response_logprobs == pytest.approx(reference.response_logprobs)
        trained_ids = [v for v, mask in zip(trajectory.response_ids, trajectory.response_mask, strict=True) if mask]
        assert trained_ids == ids
        assert trajectory.extra_fields["min_global_steps"] == int(scenario == "admission")
        assert trajectory.extra_fields["max_global_steps"] == (0 if scenario == "delivery" else current_epoch)
        assert not actor._request_replay.sessions and not actor._lifecycle.records
    finally:
        if request is not None:
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)
        if process is not None and process.poll() is None:
            process.terminate()
            await asyncio.to_thread(process.wait, 5)
        await actor.abort_session("one")
        server.should_exit = True
        await asyncio.wait_for(serving, 6)
        listener.close()


@pytest.mark.parametrize("closing", ["abort", "shutdown"])
async def test_shutdown_with_reconnected_http_waiters(closing):
    entered = asyncio.Event()

    async def pending(**kwargs):
        entered.set()
        await asyncio.Future()

    routing = NativeRoutingClient(pending)
    actor = _GatewayActor(
        GatewayActorConfig(
            tokenizer=FakeTokenizer(), prompt_length=1000, response_length=100, sandbox_pause={"enabled": True}
        ),
        backend=routing,
    )
    actor._server_base_url = "http://test"
    await actor.create_session("one", sampling_params={"logprobs": True, "max_tokens": 12})
    await actor.lifecycle_control("resume", version=0)
    body = {"model": "test", "messages": [{"role": "user", "content": "hello"}]}
    url = "/sessions/one/v1/chat/completions"
    headers = {"X-Uniagent-Request-Id": "original"}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=actor._app), base_url="http://test") as client:
        requests = [asyncio.create_task(client.post(url, json=body, headers=headers)) for _ in range(2)]
        await asyncio.wait_for(entered.wait(), 5)
        if closing == "abort":
            await actor.abort_session("one")
        else:
            await actor.shutdown()
        responses = await asyncio.wait_for(asyncio.gather(*requests), 5)
        assert [r.status_code for r in responses] == [410, 410]
        assert all("closed" in r.json()["error"]["message"] for r in responses)
        assert len(routing.calls) == 1
        assert not actor._request_replay.sessions
        await actor.abort_session("one")
        late = await client.post(url, json=body, headers=headers)
        assert late.status_code == (404 if closing == "abort" else 410)
        assert not actor._request_replay.sessions
