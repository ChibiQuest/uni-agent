"""Account for every observed aborted logical turn, not just successful examples."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def load_events(root):
    events = []
    for path in root.glob("probe-*.jsonl"):
        for line in path.read_text().splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return sorted(events, key=lambda e: e["time"])


def matching_span(trajectory, ids, probs):
    tokens, mask = trajectory["response_ids"], trajectory["response_mask"]
    values = trajectory["response_logprobs"]
    for offset in range(len(tokens) - len(ids) + 1):
        if tokens[offset : offset + len(ids)] == ids and all(mask[offset : offset + len(ids)]):
            return (
                values is not None
                and len(probs) == len(ids)
                and all(abs(a - b) < 1e-5 for a, b in zip(values[offset : offset + len(ids)], probs, strict=True))
            )
    return False


def summarize(root):
    events = load_events(root)
    turns, engine, finalized = defaultdict(list), defaultdict(list), {}
    tq = []
    for event in events:
        if "turn_id" in event:
            turns[event["turn_id"]].append(event)
        if event.get("engine_request_id"):
            engine[event["engine_request_id"]].append(event)
        if event["event"] == "gateway_final":
            finalized[event["session_id"]] = event["trajectories"]
        if event["event"] == "tq_commit":
            tq.extend(event["trajectories"])
    training_end = next((e["time"] for e in events if e["event"] == "training_finished"), None)
    results = []
    for turn_id, items in turns.items():
        returns = [e for e in items if e["event"] == "rpc_return"]
        aborted = [e for e in returns if e["stop_reason"] in ("abort", "aborted")]
        if not aborted:
            continue
        session_id = items[0]["session_id"]
        submits = [e for e in items if e["event"] == "rpc_submit"]
        subsequent = [e for e in submits if e["time"] > aborted[0]["time"]]
        first_tokens = [
            e for s in subsequent for e in engine[s["engine_request_id"]] if e["event"] == "vllm_first_token"
        ]
        server_entries = [
            e for s in subsequent for e in engine[s["engine_request_id"]] if e["event"] == "vllm_rpc_enter"
        ]
        completed = [e for e in returns if e["stop_reason"] not in ("abort", "aborted")]
        normal_completed = [e for e in completed if e["stop_reason"] in ("completed", "stop", "eos")]
        http_done = [e for e in items if e["event"] == "http_complete"]
        ids = sum((e["token_ids"] for e in returns), [])
        probs = sum((e["log_probs"] or [] for e in returns), [])
        gateway_ok = bool(ids) and any(matching_span(t, ids, probs) for t in finalized.get(session_id, []))
        tq_ok = bool(ids) and any(matching_span(t, ids, probs) for t in tq)
        if tq_ok and gateway_ok and http_done and normal_completed:
            phase = "completed_and_committed"
        elif completed and not normal_completed:
            phase = "non_abort_termination_needs_review"
        elif not subsequent:
            phase = "not_resubmitted"
        elif not server_entries:
            phase = "not_arrived_at_vllm"
        elif not first_tokens:
            phase = "arrived_but_no_token"
        elif not completed:
            phase = "tokens_resumed_but_no_normal_finish"
        elif not http_done:
            phase = "backend_finished_http_not_done"
        elif session_id not in finalized:
            phase = "http_done_agent_not_finalized"
        else:
            phase = "gateway_finalized_group_not_committed"
        results.append(
            {
                "turn_id": turn_id,
                "session_id": session_id,
                "abort_count": len(aborted),
                "nonempty_abort_count": sum(bool(e["token_ids"]) for e in aborted),
                "engine_request_ids": [e["engine_request_id"] for e in submits],
                "fragment_tokens": [len(e["token_ids"]) for e in returns],
                "fragment_versions": [e["version"] for e in returns],
                "resubmitted": bool(subsequent),
                "resubmissions_reached_vllm": len(server_entries),
                "resumed_first_token_observed": bool(first_tokens),
                "normal_finish": bool(normal_completed),
                "terminal_stop_reason": completed[-1]["stop_reason"] if completed else None,
                "http_complete": bool(http_done),
                "prefix_exact": all(e["prefix_exact"] for e in submits),
                "gateway_exact_span": gateway_ok,
                "tq_exact_span": tq_ok,
                "finished_during_training": bool(http_done and training_end and http_done[-1]["time"] <= training_end),
                "seconds_abort_to_finish": round(http_done[-1]["time"] - aborted[0]["time"], 3) if http_done else None,
                "phase": phase,
            }
        )
    snapshot_ids = {rid for e in events if e["event"] == "vllm_abort_done" for rid in e["request_ids"]}
    log_path = root / "console.log"
    log = log_path.read_text(errors="replace") if log_path.exists() else ""
    report = {
        "directory": str(root),
        "events": dict(Counter(e["event"] for e in events)),
        "rpc_stop_reasons": dict(Counter(e["stop_reason"] for e in events if e["event"] == "rpc_return")),
        "engine_requests_in_abort_snapshots": len(snapshot_ids),
        "logical_turns_with_abort": len(results),
        "logical_turns_with_nonempty_abort": sum(r["nonempty_abort_count"] > 0 for r in results),
        "completed_and_committed": sum(r["phase"] == "completed_and_committed" for r in results),
        "all_abort_turns_completed": bool(results) and all(r["phase"] == "completed_and_committed" for r in results),
        "job_succeeded": " succeeded" in log[-6000:],
        "final_drain_timed_out": any(e["event"] == "final_drain_timeout" for e in events),
        "turns": results,
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--brief", action="store_true")
    args = parser.parse_args()
    root = Path(args.directory)
    report = summarize(root)
    visible = report
    if args.brief:
        visible = {key: value for key, value in report.items() if key != "turns"}
        visible["turn_phases"] = dict(Counter(t["phase"] for t in report["turns"]))
    print(json.dumps(visible, indent=2))
    if args.write:
        (root / "abort-probe-summary.json").write_text(json.dumps(report, indent=2))
