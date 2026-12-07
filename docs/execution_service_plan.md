# Harness 统一执行服务改造规划

> 2026-12-07 补充：[运行时与执行可靠性改进规划书](harness_improvement_proposal.md) 根据 Mibot 源码进一步细化调用持久化、三层时限、进程边界和验收顺序。本文保留初版阶段安排，后续实施采用补充规划中的 M0–M6 顺序。

日期：2026-12-07。状态：规划，尚未实施。依据：本地云端导出源码；实施前必须核对云端当前 commit、未提交修改及入口。参考 Mibot-RUA 的 SDK/执行服务边界，不复制其控制算法。

## 目标与边界

将策略与机器人执行解耦：策略通过稳定 SDK 提交完整原语；执行端统一持有环境、控制步进、动作状态、预算和取消处理。保留现有目标引用、几何检查、短段伺服、接触控制和恢复重验语义。

第一轮不改模型、不调整控制阈值、不增加运动预算、不建设跨任务知识库、不向远程网络开放服务。真实任务成功单独验收。

## 目标结构

```text
EpisodeRunner：任务图、模型请求、单局预算、独立任务评分
  └─ HarnessApi / SDK：同步便利接口 + submit/status/cancel
       └─ 本地 RPC 客户端
            └─ ExecutionService（单局子进程）
                 ├─ CommandExecutor：队列、状态、幂等、取消、日志
                 ├─ Motion 原语：现有短段闭环与恢复检查
                 ├─ WorldService：世界与证据的唯一提交入口
                 ├─ Perception 接口 → 现有 GPU workers
                 └─ RoboCasaBackend：唯一持有 live env、控制器和仿真步进
```

首版把世界服务与闭环原语放在同一执行进程，避免每个控制步跨进程查询几何；父进程读取序列化快照和证据引用。任务图只由 EpisodeRunner 推进，底层不修改任务节点。后续策略 worker 隔离单独实施。

## 必须先固定的执行契约

- CommandRequest：protocol_version、episode_id、command_id、operation、parameters、相关目标/证据依赖、执行时限。客户端提供稳定 command_id。
- CommandStatus：queued、running、succeeded、failed、cancelled、interrupted。cancel_requested 为请求标记，不作为已取消终态。传输异常在客户端显示 outcome_unknown，不能伪造服务端失败。
- CommandResult：实际执行步数、partial_execution、reason_code、PrimitiveResult、世界版本、观测引用、开始/结束时间。命令成功不等于任务成功。
- 同 ID 同规范化参数返回已有状态；同 ID 不同参数拒绝。同 episode 只允许一个物理动作执行；首版拒绝 busy 时新增物理命令，不累计过期动作。
- 提交时校验输入；执行前重新解析 TargetRef 和相关依赖。恢复后重新检查目标与剩余路径，不继续未经重验的旧轨迹。
- status/cancel 不依赖执行线程释放才能响应。取消在控制步或有界计算检查点协作处理，由后端执行已验证的保持/停止策略，再记录终态。超时也是请求停止，不能只抛异常。
- 观测、查询不主动调用 env.step；hold 才显式推进仿真。运行中观测由环境所有者在检查点捕获，或返回带时间戳的最近快照，不能并发读取 live env。
- 原语内部重规划、控制步、单局总步数分别计数；保持动作消耗也计入预算。RPC 重试不重置预算。
- 大图像和数组通过受限证据目录中的文件引用传输，带 observation_id、校验值和版本；不把可变 Python 对象跨进程共享。

## 分阶段实施

### P0：冻结基线和读写清单

核对云端源码与本地副本；记录版本、依赖、模型/提示词、参数及现有测试结果。检索所有 env.step、qpos/controller 访问、世界写入和模型代码执行入口，建立迁移清单。

记录现有 CloseDrawer 的定位、接近、接触、物体位移及任务终态；失败也保留。真实实验使用独立目录，避免覆盖历史证据。

验收：每个 live env 写入和任务图推进点有明确所有者；基线可复现。没有任务成功记录时明确标注，不补写成功。

### P1：封装 RoboCasaBackend，保持进程内运行

新增 backends/protocol.py、backends/robocasa.py；抽取状态读取、动作构造、step、控制模式、scratch FK 与路径检查所需后端能力。只暴露语义化结果，不把 env 作为接口返回。

迁移 motion/primitives.py、motion/motion_loop.py、motion/reachability.py、motion/servo_state.py 的后端访问；核查其他访问者逐个迁移。PrimitiveContext 通过构造参数接收后端。

验收：原语层不再直接操作 live env；现有契约检查通过；真实底盘旋转及短距离手臂动作保持既有容差、预算、控制模式和计步语义。检查目标过期仍被拒绝。

### P2：建立进程内 CommandExecutor 和 SDK

新增 contracts/commands.py、runtime/command_executor.py、runtime/robot_client.py。HarnessApi 的动作入口统一委托执行器；保留同步调用外观，内部采用 submit + wait。

使用显式操作注册表、参数校验和返回值序列化；不接受任意对象方法名。将 PrimitiveResult 包装成命令结果，不改变现有几何与执行验收含义。

验收：重复提交不重复运动；同 ID 参数冲突被拒绝；busy 拒绝；部分执行和取消计步正确；执行前证据过期被拒绝；命令失败不会推进任务为成功。

### P3：拆分本地 ExecutionService 进程

新增 runtime/execution_service.py、runtime/transports/local_http.py、runtime/service_entry.py。采用仅监听 127.0.0.1 的 HTTP/JSON 接口，提供 /submit、/status、/cancel、/health；每局独立令牌，端口由服务绑定后报告。

控制请求处理与单一环境所有者分离；请求线程只处理消息/状态，禁止操作 live env。执行进程持有 world、motion、backend；GPU worker 调用保持现有方式。父进程启动时只配置服务，不创建第二套环境。

日志先记录 accepted/running，再执行并记录终态。进程崩溃时运行中命令保留为 interrupted/结果不确定，禁止自动重放动作；新环境使用新 episode_id。日志不能提供跨崩溃的物理动作 exactly-once 保证。

验收：断开客户端再查询同 ID 得到已有结果；错误令牌、非法参数和非有限数被拒绝；关闭服务不遗留子进程；执行器崩溃不会被报告为动作成功；真实单局启动和原语闭环通过。

### P4：明确 EpisodeRunner 与策略生命周期

从 runtime/harness.py 提取 runtime/episode_runner.py，负责启动/清理、任务图推进、模型上下文、单局预算和独立评分。HarnessApi 保留兼容门面，逐步迁移调用方。

策略执行进一步迁到 runtime/policy_worker.py，仅传入 SDK 与公开快照，不传 env、WorldService 或 PrimitiveContext。保留现有 AST/API 校验；新增进程边界不宣称已构成完整安全沙箱。

策略退出后先查询活动命令，再请求取消并确认停止；无法确认则终止本局，不继续发新动作。独立评测信息仅进入指定评测路径。

验收：策略超时/异常/退出均能被父进程观察；服务仍可查询；活动动作不重复执行；locate/act/recover/terminate 节点保持现有语义。

### P5：端到端验收与默认切换

固定少量开发布局与留出布局，比较基线、进程内执行器、独立服务版本。复用同一组任务参数；分别报告任务成功、目标身份正确性、物体位移、控制步、模型/GPU/几何/仿真/通信耗时及退出原因。

先完成单个 CloseDrawer 的定位→接近→接触→位移→独立任务验收，再扩大任务集。性能门槛在基线测量后预先写定，不能看到结果后调整标准。单元/mock 通过不代替真实验收。

## 文件变更归属

| 现有位置 | 处理方式 |
| --- | --- |
| runtime/harness.py | 保留兼容入口，提取生命周期与远端 SDK 调用 |
| runtime/python_policy.py | 保留校验与公共返回包装，执行迁入策略 worker |
| motion/primitives.py、motion_loop.py | 保留控制语义，改用后端与取消检查点 |
| motion/reachability.py、servo_state.py | 隔离仿真依赖及状态读取 |
| world/world_model.py | 保留状态所有权，通过查询/提交接口访问内部记录 |
| runtime/target_requests.py、search_session.py | 保留感知请求/搜索状态，明确依赖版本和晚到结果处理 |
| examples/close_drawer.py | 对接兼容 Harness 入口及服务模式配置 |
| tests/ | 加入命令生命周期、故障注入、传输集成检查 |
| docs/architecture.md | 各阶段完成后更新真实边界与限制 |

## 回退与停止条件

提供 local 与 service 两种互斥运行模式，共用同一执行契约和原语实现；一个 episode 内禁止故障后切回直连。出现计步差异、取消后仍发动作、目标过期检查丢失或真实运动退化时，停止默认切换，保留记录并回到上一已验收阶段。

每阶段以独立提交和验收报告收尾，写明修改、证据、未完成项。首个实施批次限定 P0–P2；P3 依赖其验收，P4/P5 不与底层控制改动同时推进。
