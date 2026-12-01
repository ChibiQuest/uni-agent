"""Summarize actual evidence; a missing observation is never counted as a pass."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("directory")
args = parser.parse_args()
root = Path(args.directory)
events = []
for path in root.glob("events-*.jsonl"):
    for line in path.read_text().splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # A currently appended final line can be incomplete.
events.sort(key=lambda item: item["time"])
by_checkpoint = defaultdict(list)
by_rollout = defaultdict(list)
for event in events:
    if "checkpoint_id" in event:
        by_checkpoint[event["checkpoint_id"]].append(event)
    if "rollout_id" in event:
        by_rollout[event["rollout_id"]].append(event)
continuations = []
for key, items in by_checkpoint.items():
    aborted = None
    for item in items:
        if item["event"] == "generation_fragment" and item["stop_reason"] in ("abort", "aborted"):
            aborted = item
        elif aborted and item["event"] == "generation_attempt" and item["retained_tokens"]:
            continuations.append(
                {
                    "checkpoint_id": key,
                    "rollout_id": item["rollout_id"],
                    "from_version": aborted["version"],
                    "to_version": item["version"],
                    "retained_tokens": item["retained_tokens"],
                    "count_matches": item["retained_tokens"] == aborted["cumulative_tokens"],
                }
            )
slow = []
for path in root.glob("slow-finished-*.json"):
    result = json.loads(path.read_text())
    observations = [e for e in by_rollout[result["rollout_id"]] if e["event"] == "sandbox_observation"]
    identities = set()
    observed_versions = set()
    tool_versions = set()
    for entry in observations:
        match = re.match(r"\s*(\d+)\s+\d+\s+claude\b", entry["process"])
        if match:
            identities.add(match.group(1))
            observed_versions.add(entry["version"])
            if "TOOL_STARTED" in entry["process"]:
                tool_versions.add(entry["version"])
    model_versions = sorted(
        {e["version"] for e in by_rollout[result["rollout_id"]] if e["event"] == "generation_attempt"}
    )
    slow.append(
        {
            "rollout_id": result["rollout_id"],
            "sandbox_id": result["sandbox_id"],
            "claude_pids": sorted(identities),
            "observed_versions": sorted(observed_versions),
            "tool_count": result["tool_count"],
            "finished_version": result["version"],
            "finished": result["finished"],
            "tool_observed_versions": sorted(tool_versions),
            "model_request_versions": model_versions,
            "stable_process_across_updates": len(identities) == 1 and len(observed_versions) >= 3,
        }
    )
versions = [e["version"] for e in events if e["event"] == "weights_ready"]
pauses = [
    {
        "step": e["step"],
        "active_rollouts": len(e["rollouts"]),
        "all_generations_drained": all(r["active_generations"] == 0 for r in e["rollouts"]),
        "partial_tokens": sum(r["confirmed_partial_tokens"] for r in e["rollouts"]),
    }
    for e in events
    if e["event"] == "pause_ack"
]
report = {
    "events": dict(Counter(e["event"] for e in events)),
    "published_versions": versions,
    "pauses": pauses,
    "partial_continuations": continuations,
    "slow_tool_results": slow,
}
log = (root / "console.log").read_text(errors="replace")
updates = []
for line in log.splitlines():
    step = re.search(r"\bstep:(\d+) -", line)
    grad = re.search(r"actor/grad_norm:([\d.eE+-]+)", line)
    if step and grad:
        updates.append({"step": int(step.group(1)), "grad_norm": float(grad.group(1))})
report["optimizer_updates"] = updates
report["job_succeeded"] = bool(re.search(r"Job 'raysubmit_[^']+' succeeded", log))
report["lifecycle_acceptance_passed"] = (
    all(v in versions for v in (0, 1, 2, 3))
    and len(pauses) >= 3
    and all(p["all_generations_drained"] for p in pauses)
    and any(c["count_matches"] and c["to_version"] > c["from_version"] for c in continuations)
    and len(slow) == 2
    and all(
        s["stable_process_across_updates"]
        and s["tool_count"] == "1"
        and s["finished"]
        and 0 in s["tool_observed_versions"]
        and 2 in s["model_request_versions"]
        for s in slow
    )
    and {u["step"] for u in updates if u["grad_norm"] > 0} >= {1, 2, 3}
    and report["job_succeeded"]
)
print(json.dumps(report, indent=2))
(root / "evidence-summary.json").write_text(json.dumps(report, indent=2))
