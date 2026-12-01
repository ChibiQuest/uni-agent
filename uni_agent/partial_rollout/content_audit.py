"""Explicitly opt-in private token evidence for synthetic E2E experiments only."""

import json
import os
import time
from pathlib import Path


def record(event, **fields):
    if os.environ.get("UNIAGENT_CONTENT_AUDIT") != "1":
        return
    root = Path(os.environ["UNIAGENT_E2E_DIR"])
    path = root / f"content-{os.getpid()}.jsonl"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a") as stream:
        stream.write(json.dumps({"event": event, "time": time.time(), **fields}) + "\n")


def record_trajectories(session_id, trajectories):
    if os.environ.get("UNIAGENT_CONTENT_AUDIT") != "1":
        return
    record(
        "gateway_final",
        session_id=session_id,
        trajectories=[
            {
                "prompt_ids": t.prompt_ids,
                "response_ids": t.response_ids,
                "response_mask": t.response_mask,
                "response_logprobs": t.response_logprobs,
                "min_global_steps": t.extra_fields.get("min_global_steps"),
                "max_global_steps": t.extra_fields.get("max_global_steps"),
            }
            for t in trajectories
        ],
    )


def record_tq(keys, fields):
    if os.environ.get("UNIAGENT_CONTENT_AUDIT") != "1":
        return
    record(
        "tq_committed",
        keys=keys,
        fields=[
            {k: f[k].tolist() for k in ("responses", "response_mask", "rollout_log_probs") if k in f} for f in fields
        ],
    )
