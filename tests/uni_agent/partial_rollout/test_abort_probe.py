import json

import pytest

from abort_probe.analyze import summarize

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


@pytest.mark.parametrize("empty,stuck", [(False, False), (True, False), (False, True)])
def test_probe_counts_all_aborts_and_distinguishes_unfinished(tmp_path, empty, stuck):
    common = {"session_id": "session", "turn_id": "turn"}
    prefix = [] if empty else [1, 2]
    probabilities = [] if empty else [-0.1, -0.2]
    events = [
        {"event": "http_begin", "time": 0, **common},
        {"event": "rpc_submit", "time": 0.1, "engine_request_id": "old", "prefix_exact": True, **common},
        {
            "event": "rpc_return",
            "time": 1,
            "engine_request_id": "old",
            "stop_reason": "aborted",
            "token_ids": prefix,
            "log_probs": probabilities,
            "version": 0,
            **common,
        },
        {"event": "rpc_submit", "time": 2, "engine_request_id": "new", "prefix_exact": True, **common},
        {"event": "vllm_rpc_enter", "time": 2.1, "engine_request_id": "new"},
        {"event": "vllm_first_token", "time": 2.2, "engine_request_id": "new"},
        {"event": "training_finished", "time": 2.5},
    ]
    if not stuck:
        trajectory = {
            "response_ids": prefix + [3],
            "response_mask": [1] * (len(prefix) + 1),
            "response_logprobs": probabilities + [-0.3],
        }
        events.extend(
            [
                {
                    "event": "rpc_return",
                    "time": 3,
                    "engine_request_id": "new",
                    "stop_reason": "completed",
                    "token_ids": [3],
                    "log_probs": [-0.3],
                    "version": 1,
                    **common,
                },
                {"event": "http_complete", "time": 3.1, **common},
                {"event": "gateway_final", "time": 4, "session_id": "session", "trajectories": [trajectory]},
                {"event": "tq_commit", "time": 5, "trajectories": [trajectory]},
            ]
        )
    (tmp_path / "probe-1.jsonl").write_text("\n".join(json.dumps(e) for e in events))
    report = summarize(tmp_path)
    assert report["logical_turns_with_abort"] == 1
    assert report["logical_turns_with_nonempty_abort"] == int(not empty)
    assert report["all_abort_turns_completed"] is not stuck
    assert report["turns"][0]["resumed_first_token_observed"]
    expected = "tokens_resumed_but_no_normal_finish" if stuck else "completed_and_committed"
    assert report["turns"][0]["phase"] == expected
