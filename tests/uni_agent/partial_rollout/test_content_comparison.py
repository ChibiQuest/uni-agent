import pytest

from examples.partial_rollout_e2e.compare_content import gateway_synthetic, replay

pytestmark = [pytest.mark.cpu, pytest.mark.level0, pytest.mark.asyncio]


@pytest.mark.parametrize("mode", ["original_colocate_async", "modified", "explicitly_disabled"])
async def test_identical_fragments_http_and_training_trajectory(mode):
    evidence = await gateway_synthetic(mode)
    expected = mode != "explicitly_disabled"
    assert evidence["http_exact"] is expected
    assert evidence["trajectory_exact"] is expected
    assert evidence["attempts"] == (3 if expected else 1)


@pytest.mark.parametrize("mode", ["original_colocate_async", "modified", "explicitly_disabled"])
async def test_identical_fragments_token_and_logprob_integrity(mode):
    fragments = [
        {"token_ids": [11, 12], "log_probs": [-0.11, -0.12], "version": 0, "stop_reason": "aborted"},
        {"token_ids": [13, 14], "log_probs": [-0.21, -0.22], "version": 1, "stop_reason": "aborted"},
        {"token_ids": [15], "log_probs": [-0.31], "version": 2, "stop_reason": "stop"},
    ]
    evidence = await replay(fragments, [7, 8], {"max_tokens": 8, "logprobs": True}, mode)
    expected = mode != "explicitly_disabled"
    assert evidence["tokens_exact"] is expected
    assert evidence["logprobs_exact"] is expected
    assert evidence["resume_inputs_exact"]
    assert evidence["attempts"] == (3 if expected else 1)
