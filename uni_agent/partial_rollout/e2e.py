"""Real Claude + OpenYuanRong tasks for a bounded, reproducible training experiment."""

import argparse
import asyncio
import json
import os
import shlex
from pathlib import Path

import yaml

from uni_agent.agents.claude_code.agent import ClaudeCodeAgent, ClaudeCodeConfig
from uni_agent.framework.task_runner import _extract_upstream, _rewrite_gateway_url
from uni_agent.partial_rollout.audit import emit
from uni_agent.sandbox.openyuanrong import OpenyuanrongSandbox
from uni_agent.tasks import TaskResult

IMAGE = "7.192.168.26:8091/openyuanrong/swe-rebench/jaraco_1776_zipp-60:latest"
RUNTIME = "/efs_rl/z00876269/agenticrl/scripts/runtime_env.yaml"
TASK_CONFIG = "/efs_rl/z00876269/agenticrl/scripts/task_config_claude_code.yaml"


class ObservedSandbox(OpenyuanrongSandbox):
    async def exec(self, argv, **kwargs):
        if argv and argv[0] == "claude":
            # exec preserves the shell PID, making identity stable throughout
            # the model waits and tool work without modifying the Claude CLI.
            argv = ["bash", "-c", "echo $$ > /tmp/e2e-claude.pid; exec " + shlex.join(argv)]
        return await super().exec(argv, **kwargs)


def sandbox_for(base_url=None):
    config = yaml.safe_load(Path(TASK_CONFIG).read_text())[0]["sandbox"]
    kwargs = dict(config["sandbox_kwargs"])
    kwargs["cpu"] = 1000
    kwargs["memory"] = 2048
    if base_url:
        kwargs["upstream"] = _extract_upstream(base_url)
    else:
        kwargs.pop("proxy_port", None)
    return ObservedSandbox(image=IMAGE, runtime_timeout=2400, **kwargs)


def ready_version():
    try:
        return json.loads((Path(os.environ["UNIAGENT_E2E_DIR"]) / "ready.json").read_text())["version"]
    except FileNotFoundError:
        return -1


async def run_task(*, session, raw_prompt, tools_kwargs=None, model_name=None, **kwargs):
    kind = (tools_kwargs or {}).get("e2e_kind", "fast")
    rollout_id = session.session_id
    root = Path(os.environ["UNIAGENT_E2E_DIR"])
    async with sandbox_for(session.base_url) as sandbox:
        sandbox_id = getattr(sandbox._sandbox, "sandbox_id", "unknown")
        emit("sandbox_started", rollout_id=rollout_id, sandbox_id=sandbox_id, kind=kind, version=ready_version())
        probe = """import json, os, pathlib, time
p = pathlib.Path('/tmp/e2e-tool-count')
count = int(p.read_text()) + 1 if p.exists() else 1
p.write_text(str(count))
pathlib.Path('/tmp/e2e-tool-started').write_text(str(time.time()))
deadline = time.monotonic() + 900
while not pathlib.Path('/tmp/e2e-release').exists():
    if time.monotonic() > deadline: raise TimeoutError('release not received')
    time.sleep(0.5)
print(json.dumps({'result': 'E2E_TOOL_OK', 'count': count, 'pid': os.getpid()}))
"""
        await sandbox.write_file("/tmp/e2e_tool.py", probe)
        if kind != "slow_tool":
            await sandbox.write_file("/tmp/e2e-release", "immediate")

        async def observe():
            previous = None
            while True:
                version = ready_version()
                if kind == "slow_tool" and version >= 2:
                    await sandbox.write_file("/tmp/e2e-release", str(version))
                result = await sandbox.exec_shell(
                    "p=$(cat /tmp/e2e-claude.pid 2>/dev/null); "
                    'test -n "$p" && ps -p "$p" -o pid=,etimes=,comm=; '
                    "test ! -f /tmp/e2e-tool-started || printf ' TOOL_STARTED '; "
                    "cat /tmp/e2e-tool-count 2>/dev/null || true",
                    timeout=20,
                )
                key = (version, result.stdout.strip())
                if key != previous:
                    emit(
                        "sandbox_observation",
                        rollout_id=rollout_id,
                        sandbox_id=sandbox_id,
                        kind=kind,
                        version=version,
                        process=result.stdout.strip(),
                    )
                    previous = key
                await asyncio.sleep(3)

        watcher = asyncio.create_task(observe())
        agent = ClaudeCodeAgent(
            ClaudeCodeConfig(
                model={
                    "base_url": _rewrite_gateway_url(session.base_url, 38197),
                    "model_name": model_name or "Qwen3.5-9B",
                    "api_key": "EMPTY",
                },
                max_turns=8,
                run_timeout=1800,
                extra_env={"CLAUDE_CODE_MAX_OUTPUT_TOKENS": "4096", "MAX_THINKING_TOKENS": "0"},
            )
        )
        try:
            result = await agent.run(sandbox=sandbox, messages=list(raw_prompt), workdir="/tmp")
            count = await sandbox.exec_shell("cat /tmp/e2e-tool-count 2>/dev/null || true")
            final = {
                "rollout_id": rollout_id,
                "sandbox_id": sandbox_id,
                "kind": kind,
                "finished": result.finished,
                "version": ready_version(),
                "tool_count": count.stdout.strip(),
                "agent_result": result.info,
            }
            (root / f"result-{rollout_id}.json").write_text(json.dumps(final))
            emit("agent_finished", **{k: v for k, v in final.items() if k != "agent_result"})
            tool_ok = count.stdout.strip() == "1" if kind != "long_generation" else True
            if kind == "slow_tool" and result.finished and tool_ok:
                (root / f"slow-finished-{rollout_id}.json").write_text(json.dumps(final))
            if kind == "long_generation" and result.finished:
                (root / f"long-finished-{rollout_id}.json").write_text(json.dumps(final))
            # Synthetic diagnostic reward: distinct rewards within each pair
            # exercise non-zero GRPO advantages. This is not a quality benchmark.
            reward = float(tool_ok and "-rollout-0-" in rollout_id)
            return TaskResult(reward=reward, accuracy=float(tool_ok), finished=result.finished)
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
            emit("sandbox_cleanup_requested", rollout_id=rollout_id, sandbox_id=sandbox_id, kind=kind)


def prepare(output):
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for index in range(16):
        kind = "slow_tool" if index == 0 else "long_generation" if index == 2 else "fast"
        if kind == "long_generation":
            prompt = (
                "Do not call tools. Output all integers from 1 to 1000 in order, separated by spaces, "
                "without skipping any. Do not use an ellipsis or code. Then say E2E_DONE."
            )
        else:
            prompt = (
                "Use the Bash tool exactly once to run: python /tmp/e2e_tool.py . "
                "Set the Bash timeout to 600000 milliseconds, do not run it in the background, "
                "and wait for its actual result. The script may wait for a test signal; this is intentional. "
                "Do not run the script a second time. When it prints E2E_TOOL_OK, respond with E2E_DONE "
                "and finish. Do not inspect or change files."
            )
        rows.append(
            {
                "prompt": [{"role": "user", "content": prompt}],
                "data_source": "partial_e2e",
                "agent_name": "task",
                "reward_model": {"style": "rule", "ground_truth": "E2E_DONE"},
                "extra_info": {"tools_kwargs": {"e2e_kind": kind, "sample_id": index}},
            }
        )
    pq.write_table(pa.Table.from_pylist(rows), root / "tasks.parquet")
    config = yaml.safe_load(Path(RUNTIME).read_text())
    config.setdefault("env_vars", {}).update(
        UNIAGENT_E2E_DIR=str(root),
        GLOO_SOCKET_IFNAME="enp23s0f3",
        HCCL_SOCKET_IFNAME="=enp23s0f3",
        RAY_AUTH_MODE="token",
        RAY_AUTH_TOKEN_PATH="/root/.ray/auth_token",
        SANDBOX_NAME_PREFIX="mym-partial-e2e-",
        PYTHONPATH="/efs_rl/m00881603/agenticrl/uni-agent",
    )
    if os.environ.get("UNIAGENT_CONTENT_AUDIT") == "1":
        config["env_vars"]["UNIAGENT_CONTENT_AUDIT"] = "1"
    for name in ("UNIAGENT_E2E_NO_INTERSTEP_WINDOW", "UNIAGENT_ABORT_PROBE_MODE"):
        if name in os.environ:
            config["env_vars"][name] = os.environ[name]
    path = root / "runtime.json"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(config, stream)
    print(json.dumps({"dataset": str(root / "tasks.parquet"), "count": len(rows), "runtime": str(path)}))


async def preflight():
    config = yaml.safe_load(Path(RUNTIME).read_text())
    for key, value in config.get("env_vars", {}).items():
        if key.startswith(("OPENYUANRONG_", "YR_")):
            os.environ[key] = str(value)
    async with sandbox_for() as sandbox:
        result = await sandbox.exec_shell("claude --version && python --version", timeout=90)
        print(
            json.dumps(
                {
                    "sandbox_id": getattr(sandbox._sandbox, "sandbox_id", None),
                    "exit_code": result.exit_code,
                    "stdout": result.stdout,
                    "stderr": result.stderr,
                }
            )
        )
        if result.exit_code:
            raise RuntimeError("sandbox preflight failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare)
    if args.preflight:
        asyncio.run(preflight())
