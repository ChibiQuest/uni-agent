# Partial rollout 沙箱暂停与恢复

## 目标与范围

在推理切换到训练时，先关闭模型入口并回收 partial 结果，再暂停停在模型等待位置、没有工具活动的沙箱。权重更新后，恢复同一沙箱内的原 Claude 进程，重连命令结果通道和回调，沿原 token 前缀继续生成。

当前实现支持 AgentENV E2B 的 full 内存暂停接口和顺序 Claude Code 调用。`pause_sandboxes` 默认关闭。模型 checkpoint、请求缓存和沙箱租约由持续存活的 Gateway actor 持有；actor 崩溃后的持久化恢复不在当前范围内。

## 整体结构

```mermaid
flowchart TB
    Trainer[PartialRolloutTrainer] -->|pause drain resume| Lifecycle[TrajectoryLifecycleManager]
    Trainer --> Engine[vLLM rollout]
    Lifecycle --- Coordinator[SandboxPauseCoordinator]
    Coordinator -->|full pause restore| Sandbox[原 AgentENV 沙箱]
    Runner[Task runner 与 Claude agent] --> Managed[E2BSandbox 受管理命令]
    Managed <-->|结果流握手| Coordinator
    Managed -->|启动一次 恢复时连接原 PID| Claude[沙箱内 Claude]
    Claude --> Relay[沙箱内 loopback 中继]
    Relay -->|同请求 ID 重连| Replay[Gateway RequestReplay]
    Replay --> Session[GatewaySession]
    Session --> Backend[PartialRolloutBackend]
    Backend --> Engine
    Session --> Queue[TransferQueue]
```

训练侧决定切换时序；Gateway 管理轨迹与沙箱生命周期；沙箱内中继隔离外部网络连接变化。回调隧道只负责连通，恢复后的同请求续接由中继和 Gateway 请求缓存完成。

## 模块职责

以下路径相对 `uni_agent/`。

| 模块 | 职责 |
| --- | --- |
| `partial_rollout/trainer.py` | 对接 VERL 切换钩子，关闭入口、abort、drain、训练后发布新版本 |
| `partial_rollout/backend.py` | 保存 partial token、logprob、累计预算与分段版本，沿原前缀继续 |
| `partial_rollout/lifecycle.py` | 模型门控、活跃请求、checkpoint、取消与 policy lag 管理 |
| `partial_rollout/sandbox_pause.py` | 沙箱登记、活动检查、暂停恢复状态机和命令通道握手 |
| `partial_rollout/sandbox_context.py` | 用 ContextVar 传递当前 session，标记 Claude 主命令执行范围 |
| `partial_rollout/sandbox_command.py` | 启动回调中继、建立进程基线、持久保存 stdout/stderr |
| `partial_rollout/callback_relay.py` | 保留 Claude 本机连接，对外重试保持同请求 ID 和请求体 |
| `partial_rollout/request_replay.py` | 校验请求体摘要，复用原生成任务和序列化响应 |
| `gateway/gateway.py` | 统一装配控制面、后端、请求缓存和沙箱协调器 |
| `gateway/manager.py` | 固定 session owner、传递内部句柄、计算控制超时 |
| `framework/task_runner.py` | 在任务范围绑定 session |
| `agents/claude_code/agent.py` | 标记受管理 Claude 主命令 |
| `sandbox/e2b.py` | 启动原命令，恢复时连接原 PID，回收完整文件输出并清理资源 |

## 首次启动

1. GatewayManager 分配 session，启用沙箱管理时注入其内部 lifecycle owner。
2. Task runner 绑定 session，Claude agent 标记主命令执行范围。
3. E2B provider 进入受管理路径，在沙箱 HOME 创建 `.uni-agent-command-*`。
4. 启动标准库 HTTP 中继，把 `ANTHROPIC_BASE_URL` 改为沙箱内 loopback 地址，健康检查后采集进程基线。
5. 启动一次原 Claude 命令，将 stdout/stderr 重定向到文件，登记 sandbox ID、PID、进程启动时间、基线与原 runtime timeout。

## 推理与训练切换

```mermaid
sequenceDiagram
    participant T as Trainer
    participant G as Gateway
    participant V as vLLM
    participant P as 沙箱协调器
    participant R as 原命令 owner
    participant S as 沙箱
    T->>G: pause 关闭生成入口
    T->>V: abort reject_request=True
    V-->>G: partial token 与 logprob
    T->>G: drain 等待 active 为 0
    G->>P: 检查可暂停沙箱
    P->>S: 进程 census 与身份核验
    alt 工具忙碌
        P-->>G: 保持运行 watcher 后续复查
    else 已在安全等待位置
        P->>R: PAUSING sequence
        R->>S: disconnect 旧结果流
        R-->>P: stream_quiet sequence
        P->>S: pause mode=full
        S-->>P: state=paused
    end
    G-->>T: 当前 drain 与暂停检查完成
    Note over T,V: sleep rollout actor 更新 权重传输 引擎唤醒
    T->>G: resume 新策略版本
    G->>P: 恢复已暂停沙箱
    P->>S: connect on_resume=restore 原 timeout
    P->>S: 核验原 PID 与启动时间 通知中继重连
    P->>R: RECONNECTING sequence
    R->>S: commands.connect 原 PID
    R-->>P: stream_ready sequence
    P-->>G: 所需沙箱恢复完成
    G->>G: 发布新版本并开放生成入口
    G->>V: 原 checkpoint 继续生成
```

`drain` 不要求正在执行工具的沙箱全部暂停。工具仍忙时允许继续执行，训练期间 watcher 每秒复查，工具结束并进入模型等待后才暂停。

恢复时先停止 watcher，等待结果不明确的暂停调用结束，再并发恢复各沙箱。每个沙箱用独立锁串行化暂停、恢复和注销。所有所需恢复和握手完成后才开放模型入口。

## 暂停条件与状态

暂停必须同时满足：rollout 有效、模型入口已关闭、`active == 0`、活跃 checkpoint 非空、原 PID 与启动时间一致，以及当前进程集合没有基线之外的活动工具。

进程探针排除自身、僵尸和已识别内核线程；AgentENV 平台转发进程需要匹配完整参数与父进程身份。出现额外进程时保持运行；无法读取活动状态时取消对应 rollout。

状态顺序为：

```text
RUNNING -> PAUSING -> PAUSED -> RESUMING -> RECONNECTING -> RUNNING
                         失败 -> FAILED
                         注销 -> DETACHED
```

每次状态变化递增 `sequence`，quiet/ready 握手必须匹配当前状态和 sequence。`GENERATION_PAUSED` 只表示模型门控；`environment_quiescent` 仅在 API 已确认 `PAUSED` 时为真。

## 回调重连与去重

Claude 连接沙箱内 loopback 中继，本机连接随内存保留。恢复后协调器写入标记，中继关闭失效的旧外部 socket，并以相同请求 ID、相同请求体重连。

Gateway 按 `(session_id, request_id)` 缓存请求体摘要和原生成任务。同 ID 不同请求体返回 409；同 ID 相同请求等待原任务或返回缓存响应。原任务通过 `asyncio.shield` 保留，单条 HTTP 连接断开不会重新生成。新请求到达时清理旧的已完成缓存，最多允许两个未完成请求。

响应包括 SSE 会被完整缓冲，再按正确 Content-Length 返回；当前没有逐 token 实时转发，也不提供无限历史重放。

暂停前必须断开 SDK 命令结果流并确认 quiet。恢复时 `commands.connect(original_pid)`，确认 ready。SDK 不回放完整历史输出，因此最终 stdout/stderr 从沙箱 HOME 文件回收。

## 轨迹一致性

设原 prompt 为 `P`，累计已生成 token 为 `T`，原预算为 `B`：

```text
continuation_prompt = P + T
remaining_budget = B - len(T)
```

续接保留原 token ID，不重新 tokenize 旧文本。片段 token 与 logprob 严格对齐；旧片段保留原采样版本的 logprob，新片段追加新版本数据。未知 abort 按失败处理，只有训练暂停授权 partial 续接。

每个非空片段记录 `[start, end)` 和实际策略版本，形成 `behavior_segments`，派生最小、最大版本。不能把跨版本轨迹统一标成最终版本。模型输出 mask 为 1，工具和轮间上下文为 0，对应 logprob 为 0；TQ 使用 float32 保存 logprob。

模型自然完成但门控尚未开放时，也暂不交付响应，避免 Claude 在训练期间收到工具调用并启动新工具。原进程继续运行与请求去重共同避免重连导致工具重执行；这不构成任意外部工具的持久化事务式 exactly-once 协议。

## Full 快照与内存释放

真实 AgentENV 测量观察到 full 暂停生成 VM state 和 memory overlay 快照，原宿主机 Firecracker 进程退出，驻留映射解除，快照保存到 ext4。恢复使用新的宿主机 Firecracker 进程，沙箱内原进程身份与内存保持不变。

同模板独立探针写满 256 MiB 随机内存后完成两轮暂停恢复。暂停前虚拟机 RSS 为 471.31 / 393.26 MiB；暂停后原进程均连续五次采样确认不存在；恢复后原 guest PID、启动时间、内存随机标记和整块 SHA256 一致。Linux 可能保留可回收文件缓存，不能把 RSS 下降等同于全机 MemFree 同量增加。

## 配置与超时

在现有 partial rollout 已启用的 E2B + Claude 配置上增加：

```bash
++actor_rollout_ref.rollout.custom.agent_framework.partial_rollout.pause_sandboxes=True
++actor_rollout_ref.rollout.custom.agent_framework.partial_rollout.sandbox_timeout_s=90
```

需要平台 SDK 支持 `pause(mode='full')` 和 `connect(on_resume='restore')`。中继兼容沙箱 Python 3.6；训练协调器使用支持 `asyncio.timeout` 的训练侧 Python。

| 参数 | 默认或规则 |
| --- | --- |
| drain timeout | 60 秒 |
| sandbox timeout | 90 秒，包含恢复与握手 |
| 控制 RPC timeout | `max(120, drain + 2 * sandbox + 30)`，默认 270 秒 |
| rollout pause timeout | 900 秒 |
| policy lag | 最多 2 个版本 |
| 中继单次连接 / 总重试 | 60 / 7200 秒 |
| 沙箱恢复运行时限 | 显式传回原 `runtime_timeout` |

真实对照中，创建时 7200 秒的沙箱如果恢复时不传 timeout，会得到约 299 秒剩余时限；显式恢复 timeout 后约 7199 秒。因此每次恢复都必须传原运行时限。

## 验证与边界

相关 partial rollout、Claude、Gateway 和 Framework 回归共 389 项通过。真实 AgentENV、固定版本 Claude、两轮连续暂停、长响应及 330 秒等待验证通过。

单机 16 NPU / Qwen3.5-9B 诊断训练完成 3 step，三个梯度范数分别为 19.89034、17.79130、18.08456，driver 与启动器退出码均为 0。记录 12 次暂停与 12 次恢复，两条 6434 / 6441 token 长轨迹跨版本 0→1→2，并在第三步用于训练。16 条完成轨迹的 Gateway 与 TQ token/mask/logprob 对齐，两个忙碌工具各执行一次，所有测试沙箱清理完成。训练使用合成差异奖励，验证链路与非零更新，不评估模型质量。

当前活动检查面向已知进程结构和顺序 runner；线程内工具、并发分支、Gateway 故障接管和实时可续接 SSE 需要额外协议。暂停失败、恢复身份丢失或握手超时会进入取消清理路径；远端 API 持续不可用时记录清理失败，不能保证无条件回收。
