"""Thin FastAPI/Ray actor layer for routing and session ownership.

The actor owns routing, capability gates, and per-session ``GatewaySession``
instances. Provider adapters own wire-to-internal translation and the response
or SSE envelopes returned to clients.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import ray
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from uni_agent.gateway.adapters.anthropic import (
    anthropic_build_response,
    anthropic_error_body,
    anthropic_stream_response,
    anthropic_to_internal,
)
from uni_agent.gateway.adapters.openai import (
    openai_build_response,
    openai_error_body,
    openai_stream_response,
    openai_to_internal,
)
from uni_agent.gateway.adapters.types import AnthropicRequest, MalformedRequestError, OpenAIChatCompletionRequest
from uni_agent.gateway.config import GatewayActorConfig
from uni_agent.gateway.session import (
    GatewaySession,
    MessageCodec,
    SessionHandle,
    Trajectory,
)
from verl.utils.net_utils import is_valid_ipv6_address
from verl.workers.rollout.utils import run_uvicorn

DEFAULT_ALLOWED_REQUEST_SAMPLING_KEYS = frozenset({"max_tokens", "stop"})

logger = logging.getLogger(__name__)


def _validate_sampling_params(sampling_params: dict[str, Any]) -> None:
    max_tokens = sampling_params.get("max_tokens")
    if "max_tokens" in sampling_params and (
        not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0
    ):
        raise MalformedRequestError("max_tokens must be a positive integer")


class _GatewayActor:
    """Ray actor implementation exposed as ``GatewayActor = ray.remote(...)``.

    Runtime and manager callers invoke public methods with
    ``actor.method.remote(...)``. The actor owns FastAPI routing, provider
    capability gates, response envelopes, and per-session ``GatewaySession``
    instances.
    """

    def __init__(self, config: GatewayActorConfig, backend):
        """Create an actor with model codec configuration and backend client."""
        self._server_address = ray.util.get_node_ip_address().strip("[]")
        self._backend = backend
        self._lifecycle = None
        if config.partial_rollout and config.partial_rollout.get("enabled"):
            from uni_agent.partial_rollout.backend import PartialRolloutBackend
            from uni_agent.partial_rollout.lifecycle import TrajectoryLifecycleManager

            self._lifecycle = TrajectoryLifecycleManager(
                pause_timeout_s=float(config.partial_rollout.get("pause_timeout_s", 900)),
                max_policy_lag=int(config.partial_rollout.get("max_policy_lag", 2)),
                drain_timeout_s=float(config.partial_rollout.get("drain_timeout_s", 60)),
            )
            if config.partial_rollout.get("pause_sandboxes", False):
                from uni_agent.partial_rollout.sandbox_pause import SandboxPauseCoordinator
                self._lifecycle.sandboxes = SandboxPauseCoordinator(
                    self._lifecycle,
                    timeout=float(config.partial_rollout.get("sandbox_timeout_s", 90)),
                )
            self._backend = PartialRolloutBackend(backend, self._lifecycle, response_length=config.response_length)
        self._codec = MessageCodec(
            tokenizer=config.tokenizer,
            processor=config.processor,
            vision_info_extractor=config.vision_info_extractor,
            vision_info_extractor_kwargs=config.vision_info_extractor_kwargs,
            tool_parser_name=config.tool_parser_name,
            rollout_backend=config.rollout_backend,
            enable_tool_parser_cache=config.enable_tool_parser_cache,
            hf_model_type=config.hf_model_type,
            apply_chat_template_kwargs=config.apply_chat_template_kwargs,
            mm_processor_kwargs=config.mm_processor_kwargs,
        )
        self._allowed_request_sampling_param_keys = frozenset(DEFAULT_ALLOWED_REQUEST_SAMPLING_KEYS).union(
            config.allowed_request_sampling_param_keys or ()
        )
        self._warned_discarded_request_sampling_param_keys: set[str] = set()
        self._prompt_length = config.prompt_length
        self._response_length = config.response_length
        self._enable_last_assistant_rollback = config.enable_last_assistant_rollback
        self._coalesce_reserved_exact_requests = config.coalesce_reserved_exact_requests
        self._sessions: dict[str, GatewaySession] = {}
        self._request_replay = None
        if self._lifecycle is not None and self._lifecycle.sandboxes is not None:
            from uni_agent.partial_rollout.request_replay import RequestReplay
            self._request_replay = RequestReplay()
        self._app = FastAPI()
        self._server_port: int | None = None
        self._server_task: asyncio.Task | None = None
        self._server_base_url: str | None = None
        self._register_routes()

    def _register_routes(self) -> None:
        """Register provider HTTP handlers."""

        def _error_body_for_path(path: str, status_code: int, message: str) -> dict[str, Any]:
            if path.endswith("/v1/messages"):
                return anthropic_error_body(status_code, message)
            return openai_error_body(status_code, message)

        @self._app.exception_handler(HTTPException)
        async def _http_exception_handler(request: Request, exc: HTTPException):
            if isinstance(exc.detail, str):
                message = exc.detail
            elif isinstance(exc.detail, dict) and "message" in exc.detail:
                message = str(exc.detail["message"])
            else:
                message = str(exc.detail)
            return JSONResponse(
                status_code=exc.status_code,
                content=_error_body_for_path(request.url.path, exc.status_code, message),
            )

        @self._app.exception_handler(Exception)
        async def _unhandled_exception_handler(request: Request, exc: Exception):
            # Any exception that escapes the route handlers (programmer bugs,
            # ungraceful third-party failures, etc.) reaches here. We log the
            # full traceback for diagnosis but return a provider-shaped error
            # body so client SDKs can still parse it.
            logger.exception("Unhandled exception in gateway route %s", request.url.path)
            return JSONResponse(
                status_code=500,
                content=_error_body_for_path(request.url.path, 500, "Internal server error"),
            )

        @self._app.post("/sessions/{session_id}/v1/chat/completions")
        async def _openai_chat_completions(session_id: str, request: Request):
            try:
                payload = await request.json()
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="Invalid JSON body") from exc
            handler = lambda: self._handle_openai_chat_completions(session_id=session_id, payload=payload)
            if self._request_replay is not None and request.headers.get('X-Uniagent-Request-Id'):
                self._get_session(session_id)
                return await self._request_replay.run(session_id, request.headers['X-Uniagent-Request-Id'], payload, handler)
            return await handler()

        @self._app.post("/sessions/{session_id}/v1/messages")
        async def _anthropic_messages(session_id: str, request: Request):
            try:
                payload = await request.json()
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="Invalid JSON body") from exc
            handler = lambda: self._handle_anthropic_messages(session_id=session_id, payload=payload)
            if self._request_replay is not None and request.headers.get('X-Uniagent-Request-Id'):
                self._get_session(session_id)
                return await self._request_replay.run(session_id, request.headers['X-Uniagent-Request-Id'], payload, handler)
            return await handler()

    def _require_started(self) -> None:
        """Raise if the HTTP server has not been started."""
        if self._server_base_url is None:
            raise RuntimeError("GatewayActor.start() must be called before session creation")

    def _get_session(self, session_id: str) -> GatewaySession:
        """Return a live session or raise for an unknown session id."""
        session = self._sessions.get(session_id)
        if session is None:
            raise KeyError(f"Unknown session_id: {session_id}")
        return session

    async def _handle_openai_chat_completions(
        self,
        session_id: str,
        payload: OpenAIChatCompletionRequest,
    ) -> JSONResponse | StreamingResponse:
        """Validate an OpenAI Chat Completions payload and serialize the session outcome."""
        session = self._sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"Unknown session_id: {session_id}")

        try:
            internal = openai_to_internal(
                payload,
                base_sampling_params=dict(session.sampling_params),
                allowed_sampling_keys=self._allowed_request_sampling_param_keys,
            )
            _validate_sampling_params(internal["sampling_params"])
            discarded_keys = (
                session.sampling_params.keys()
                & payload.keys()
                - self._allowed_request_sampling_param_keys
                - self._warned_discarded_request_sampling_param_keys
            )
            if discarded_keys:
                logger.warning(
                    "Ignoring request sampling parameters not enabled by allowed_request_sampling_param_keys: %s",
                    ", ".join(sorted(discarded_keys)),
                )
                self._warned_discarded_request_sampling_param_keys.update(discarded_keys)
        except MalformedRequestError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        outcome = await session.run_generation(internal, self._backend)
        model = str(payload.get("model") or "unknown")
        if payload.get("stream") is True:
            return openai_stream_response(outcome, model=model)
        return JSONResponse(openai_build_response(outcome, model=model))

    async def _handle_anthropic_messages(
        self,
        session_id: str,
        payload: AnthropicRequest,
    ) -> JSONResponse | StreamingResponse:
        """Validate an Anthropic Messages payload and serialize the session outcome."""
        session = self._sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"Unknown session_id: {session_id}")

        try:
            internal = anthropic_to_internal(
                payload,
                base_sampling_params=dict(session.sampling_params),
                allowed_sampling_keys=self._allowed_request_sampling_param_keys,
            )
            _validate_sampling_params(internal["sampling_params"])
            discarded_keys = (
                session.sampling_params.keys()
                & payload.keys()
                - self._allowed_request_sampling_param_keys
                - self._warned_discarded_request_sampling_param_keys
            )
            if discarded_keys:
                logger.warning(
                    "Ignoring request sampling parameters not enabled by allowed_request_sampling_param_keys: %s",
                    ", ".join(sorted(discarded_keys)),
                )
                self._warned_discarded_request_sampling_param_keys.update(discarded_keys)
        except MalformedRequestError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        outcome = await session.run_generation(internal, self._backend)
        model = str(payload.get("model") or "unknown")
        if payload.get("stream") is True:
            return anthropic_stream_response(outcome, model=model)
        return JSONResponse(anthropic_build_response(outcome, model=model))

    async def start(self) -> None:
        """Start the FastAPI server backing this gateway actor."""
        if self._server_task is not None:
            return
        self._server_port, self._server_task = await run_uvicorn(self._app, None, self._server_address)
        host = f"[{self._server_address}]" if is_valid_ipv6_address(self._server_address) else self._server_address
        self._server_base_url = f"http://{host}:{self._server_port}"

    async def shutdown(self) -> None:
        """Stop the FastAPI server backing this gateway actor."""
        if self._lifecycle is not None and self._lifecycle.sandboxes is not None:
            await self._lifecycle.sandboxes.close()
        if self._request_replay is not None:
            for key in list(self._request_replay.sessions):
                await self._request_replay.discard(key)
        if self._server_task is None:
            return
        self._server_task.cancel()
        try:
            await self._server_task
        except asyncio.CancelledError:
            pass
        self._server_task = None
        self._server_port = None
        self._server_base_url = None

    async def create_session(
        self,
        session_id: str,
        metadata: dict[str, Any] | None = None,
        sampling_params: dict[str, Any] | None = None,
    ) -> SessionHandle:
        """Create an actor-owned session and return its provider-compatible handle."""
        self._require_started()
        if session_id in self._sessions:
            raise RuntimeError(f"Session {session_id} already exists")

        handle = SessionHandle(
            session_id=session_id,
            base_url=f"{self._server_base_url}/sessions/{session_id}/v1",
        )
        self._sessions[session_id] = GatewaySession(
            handle=handle,
            codec=self._codec,
            prompt_length=self._prompt_length,
            response_length=self._response_length,
            sampling_params=sampling_params,
            enable_last_assistant_rollback=self._enable_last_assistant_rollback,
            coalesce_reserved_exact_requests=self._coalesce_reserved_exact_requests,
            metadata=metadata,
        )
        if self._lifecycle is not None:
            self._lifecycle.create(session_id)
        return handle

    async def finalize_session(self, session_id: str) -> list[Trajectory]:
        """Finalize a session, remove it from the actor, and return its trajectories."""
        session = self._get_session(session_id)
        trajectories = await session.finalize()
        from uni_agent.partial_rollout.content_audit import record_trajectories

        record_trajectories(session_id, trajectories)
        self._sessions.pop(session_id, None)
        if self._request_replay is not None:
            await self._request_replay.discard(session_id)
        if self._lifecycle is not None:
            if self._lifecycle.sandboxes is not None:
                await self._lifecycle.sandboxes.unregister(session_id)
            self._lifecycle.finish(session_id)
        return trajectories

    async def abort_session(self, session_id: str) -> None:
        """Abort a session and remove it from the actor if it still exists."""
        session = self._sessions.get(session_id)
        if session is None:
            return  # Already finalized or aborted — treat as idempotent.
        await session.abort()
        self._sessions.pop(session_id, None)
        if self._request_replay is not None:
            await self._request_replay.discard(session_id)
        if self._lifecycle is not None:
            if self._lifecycle.sandboxes is not None:
                await self._lifecycle.sandboxes.unregister(session_id)
            self._lifecycle.finish(session_id)

    async def lifecycle_control(self, operation: str, session_id: str | None = None, **kwargs):
        """Private Ray control plane, never an unauthenticated provider HTTP endpoint."""
        control = self._lifecycle
        if control is None:
            raise RuntimeError("partial_rollout is not enabled")
        if session_id is not None and session_id not in control.records and operation not in {"sandbox_unregister", "sandbox_wait"}:
            return None
        if operation == "pause":
            return control.pause(session_id)
        if operation == "resume":
            version = kwargs["version"]
            if type(version) is not int or version < 0 or (control.ready_version is not None and version < control.ready_version):
                raise ValueError("invalid policy version")
            if session_id is not None and (control.global_paused or version != control.ready_version):
                raise ValueError("individual resume requires the current globally ready version")
            if control.sandboxes is not None:
                await control.sandboxes.resume(session_id)
            return control.resume(kwargs["version"], session_id)
        if operation == "status":
            return control.status_all() if session_id is None else control.status(session_id)
        if operation == "cancel":
            return control.cancel(session_id, kwargs.get("reason", "cancelled"))
        if operation == "wait_failure":
            return await control.wait_failure(session_id)
        if operation == "drain":
            await control.wait_drained()
            if control.sandboxes is not None:
                await control.sandboxes.begin_pause()
            return control.status_all()
        if control.sandboxes is not None:
            if operation == "sandbox_register":
                return await control.sandboxes.register(session_id, **kwargs)
            if operation == "sandbox_unregister":
                return await control.sandboxes.unregister(session_id)
            if operation == "sandbox_wait":
                return await control.sandboxes.wait_change(session_id, kwargs["sequence"])
            if operation == "sandbox_stream_quiet":
                return control.sandboxes.acknowledge(session_id, kwargs["sequence"])
            if operation == "sandbox_stream_ready":
                return control.sandboxes.acknowledge_ready(session_id, kwargs["sequence"])
        raise ValueError(f"Unknown lifecycle operation {operation}")

    async def get_session_state(self, session_id: str) -> dict[str, Any]:
        """Return a snapshot of a live session's state."""
        session = self._get_session(session_id)
        return session.snapshot_state()


GatewayActor = ray.remote(_GatewayActor)
