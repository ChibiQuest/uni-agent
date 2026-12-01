#!/usr/bin/env bash
set -euo pipefail
export UNIAGENT_ABORT_PROBE_MODE="${UNIAGENT_ABORT_PROBE_MODE:?set baseline or modified}"
export UNIAGENT_E2E_DIR="${UNIAGENT_E2E_DIR:?set a new evidence directory}"
export REPO_ROOT="${REPO_ROOT:?set the baseline or modified repository}"
export PYTHONPATH="${REPO_ROOT}"
export UNIAGENT_E2E_NO_INTERSTEP_WINDOW=1
export PPO_ENTRY_MODULE=abort_probe.main
export RAY_AUTH_MODE=token RAY_AUTH_TOKEN_PATH=/root/.ray/auth_token
export RAY_ADDRESS=7.150.8.255:28765 RAY_JOB_ADDRESS=http://127.0.0.1:28766
export GLOO_SOCKET_IFNAME=enp23s0f3 HCCL_SOCKET_IFNAME==enp23s0f3
export RUNTIME_ENV="${UNIAGENT_E2E_DIR}/runtime.json"
export TRAIN_FILE="${UNIAGENT_E2E_DIR}/tasks.parquet" TEST_FILE="${UNIAGENT_E2E_DIR}/tasks.parquet"
export EXP_NAME="abort-probe-${UNIAGENT_ABORT_PROBE_MODE}-$(basename "${UNIAGENT_E2E_DIR}")"
export OUTPUT_ROOT="${UNIAGENT_E2E_DIR}/training" CONSOLE_LOG_FILE="${UNIAGENT_E2E_DIR}/console.log"
export MODEL_PATH=/efs_rl/models/Qwen3.5-9B
export TRAIN_PROMPT_BSZ=2 N_RESP_PER_PROMPT=2 PPO_MINI_BATCH_SIZE=2
export NUM_WARMUP_BATCHES=2 CONCURRENCY=12 NUM_AGENT_WORKERS=12 GATEWAY_COUNT=2
export MAX_PROMPT_LENGTH=16000 MAX_RESPONSE_LENGTH=8192
export ROLLOUT_MAX_NUM_SEQS=8 ROLLOUT_GPU_MEMORY_UTILIZATION=0.5
export TOTAL_TRAINING_STEPS=3 SAVE_FREQ=-1 TEST_FREQ=-1 MAX_POLICY_LAG=8
cd "${REPO_ROOT}"
python3 -m uni_agent.partial_rollout.e2e --prepare "${UNIAGENT_E2E_DIR}"
enabled=True
if [[ "${UNIAGENT_ABORT_PROBE_MODE}" == baseline ]]; then enabled=False; fi
bash train_qwen3p5_dense_16card_partial.sh \
    data.shuffle=False trainer.resume_mode=disable \
    ++actor_rollout_ref.rollout.custom.agent_framework.partial_rollout.enabled="${enabled}" \
    ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_fqn=uni_agent.partial_rollout.e2e.run_task
