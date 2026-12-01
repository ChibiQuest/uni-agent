#!/usr/bin/env bash
set -euo pipefail
export REPO_ROOT=/efs_rl/m00881603/agenticrl/uni-agent
export UNIAGENT_E2E_DIR="${UNIAGENT_E2E_DIR:-/efs_rl/m00881603/agenticrl/e2e/20261102-real-b}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export RAY_AUTH_MODE=token
export RAY_AUTH_TOKEN_PATH=/root/.ray/auth_token
export RAY_ADDRESS=7.150.8.255:28765
export RAY_JOB_ADDRESS=http://127.0.0.1:28766
export GLOO_SOCKET_IFNAME=enp23s0f3
export HCCL_SOCKET_IFNAME==enp23s0f3
export RUNTIME_ENV="${UNIAGENT_E2E_DIR}/runtime.json"
export TRAIN_FILE="${UNIAGENT_E2E_DIR}/tasks.parquet"
export TEST_FILE="${TRAIN_FILE}"
export EXP_NAME="partial-e2e-$(basename "${UNIAGENT_E2E_DIR}")"
export OUTPUT_ROOT="${UNIAGENT_E2E_DIR}/training"
export CONSOLE_LOG_FILE="${UNIAGENT_E2E_DIR}/console.log"
export MODEL_PATH=/efs_rl/models/Qwen3.5-9B
export TRAIN_PROMPT_BSZ=2 N_RESP_PER_PROMPT=2 PPO_MINI_BATCH_SIZE=2
export NUM_WARMUP_BATCHES=2 CONCURRENCY=12 NUM_AGENT_WORKERS=12 GATEWAY_COUNT=2
export MAX_PROMPT_LENGTH=16000 MAX_RESPONSE_LENGTH=8192
export ROLLOUT_MAX_NUM_SEQS=8 ROLLOUT_GPU_MEMORY_UTILIZATION=0.5
export TOTAL_TRAINING_STEPS=3 SAVE_FREQ=-1 TEST_FREQ=-1
cd "${REPO_ROOT}"
python3 -m uni_agent.partial_rollout.e2e --prepare "${UNIAGENT_E2E_DIR}"
bash train_qwen3p5_dense_16card_partial.sh \
  data.shuffle=False trainer.resume_mode=disable \
  ++actor_rollout_ref.rollout.custom.agent_framework.agent_runners.task.runner_fqn=uni_agent.partial_rollout.e2e.run_task
