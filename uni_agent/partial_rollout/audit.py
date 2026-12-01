"""Opt-in E2E metadata evidence; never stores prompts or credentials."""

import json
import os
import time
from pathlib import Path


def emit(event, **fields):
    root = os.environ.get("UNIAGENT_E2E_DIR")
    if not root:
        return
    directory = Path(root)
    directory.mkdir(parents=True, exist_ok=True)
    entry = {"time": time.time(), "pid": os.getpid(), "event": event, **fields}
    with (directory / f"events-{os.getpid()}.jsonl").open("a") as stream:
        stream.write(json.dumps(entry, default=str) + "\n")


def publish_version(version):
    root = os.environ.get("UNIAGENT_E2E_DIR")
    if not root:
        return
    emit("weights_ready", version=version)
    target = Path(root) / "ready.json"
    temp = target.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps({"version": version, "time": time.time()}))
    temp.replace(target)


def finish_tool_probe(version):
    if os.environ.get("UNIAGENT_E2E_NO_INTERSTEP_WINDOW") == "1":
        return
    root = os.environ.get("UNIAGENT_E2E_DIR")
    if not root or version != 2:
        return
    # Experiment-only observation window: inference stays ready while the
    # instrumented long tools finish. No production behavior when env is unset.
    # A 1..1000 tokenized numeric reply takes longer than the tool-only probe.
    # This is an observation budget, not the production pause timeout.
    content_probe = os.environ.get("UNIAGENT_CONTENT_AUDIT") == "1"
    observation_timeout = 600 if content_probe else 180
    deadline = time.monotonic() + observation_timeout
    while time.monotonic() < deadline:
        long_complete = not content_probe or len(list(Path(root).glob("long-finished-*.json"))) >= 2
        if len(list(Path(root).glob("slow-finished-*.json"))) >= 2 and long_complete:
            emit("slow_tools_completed_after_update", version=version)
            return
        time.sleep(1)
    raise TimeoutError(f"E2E observation incomplete after {observation_timeout}s at version 2")
