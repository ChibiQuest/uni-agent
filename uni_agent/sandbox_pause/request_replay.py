"""Same-request replay across callback TCP reconnections, scoped to a session."""

import asyncio
import hashlib
import json
from dataclasses import dataclass

from fastapi import HTTPException
from fastapi.responses import Response


@dataclass
class _Entry:
    digest: str
    task: asyncio.Task
    discarded: bool = False


class RequestReplay:
    def __init__(self):
        self.sessions = {}

    async def run(self, session_id, request_id, payload, handler):
        if not request_id or len(request_id) > 128:
            raise HTTPException(400, "Invalid callback request ID")
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        entries = self.sessions.setdefault(session_id, {})
        if request_id in entries:
            entry = entries[request_id]
            if entry.digest != digest:
                raise HTTPException(409, "Callback request ID was reused with a different body")
        else:
            # A sequential agent only needs its latest response. Keep pending
            # work until completion; retries never invoke the model twice.
            for key, old in list(entries.items()):
                if old.task.done():
                    entries.pop(key)
            if len(entries) >= 2:
                raise HTTPException(409, "Too many pending callback requests")

            async def materialize():
                response = await handler()
                if hasattr(response, "body_iterator"):
                    chunks = [
                        chunk.encode() if isinstance(chunk, str) else chunk async for chunk in response.body_iterator
                    ]
                    body = b"".join(chunks)
                else:
                    body = response.body
                # This response is fully materialized. Recompute its framing;
                # streaming transport headers do not describe the cached body.
                excluded = {b"content-length", b"transfer-encoding", b"connection", b"keep-alive"}
                headers = [(key, value) for key, value in response.raw_headers if key.lower() not in excluded]
                headers.append((b"content-length", str(len(body)).encode("ascii")))
                return response.status_code, headers, body

            task = asyncio.create_task(materialize())
            task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
            entry = entries[request_id] = _Entry(digest, task)
        try:
            status, headers, body = await asyncio.shield(entry.task)
        except asyncio.CancelledError:
            # Only a deliberate session teardown ends the HTTP request. A lost
            # transport cancels its waiter independently of the shared generation.
            if not entry.discarded or not entry.task.cancelled() or asyncio.current_task().cancelling():
                raise
            raise HTTPException(410, "Rollout session closed") from None
        response = Response(body, status_code=status)
        response.raw_headers = list(headers)
        return response

    async def discard(self, session_id):
        entries = self.sessions.pop(session_id, {})
        for entry in entries.values():
            if not entry.task.cancelling():
                entry.discarded = entry.task.cancel()
        await asyncio.gather(*(entry.task for entry in entries.values()), return_exceptions=True)
