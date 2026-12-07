# 执行边界改造实施记录

2026-12-07。对应 execution_service_plan.md。当前为 P0–P2 的首个可运行增量，尚未完成阶段全部验收，不启用独立服务。

## 已实施

- 在 pankj-24c1 的 /root/embodied-cap-harness-execution 建立独立 Git checkout，源提交 b2cfdc5；与 /root/embodied-cap-harness-structured 的 harness.py 哈希一致。原运行目录保留。
- 原云端 Python 3.11 robocasa 环境基线：150 项契约检查通过。
- 新增 RoboCasaBackend，接管 PrimitiveContext 的动作构造、observe_now 和逐步执行入口。保持 base_mode、计步、世界回灌和控制参数。
- 新增进程内 CommandExecutor、RobotClient；HarnessApi.invoke 通过统一执行器调用原日志/校验路径。命令在仿真所属线程执行，不新增仿真工作线程。
- 实现命令排他、稳定 ID 去重、参数冲突拒绝、JSON/非有限值检查、状态查询、排队取消、控制步前协作取消和执行时限检查。日志包含 episode_id / command_id。
- 保留 PrimitiveResult；原语失败作为命令失败，命令完成不作为任务成功。异常继续向原调用方传播。

## 验证

- 新增 8 项生命周期测试：重复提交、参数冲突、busy、排队取消、运行取消及部分计步、错误复查不重复执行、原语失败、非有限输入、线程归属、超时检查；部分测试包含多个断言。
- 首轮云端完整检查：158 项通过（0.292 秒）。最终改动后的复查结果以云端 verification 日志为准。
- 以上是单元/契约验证，不是完整 RoboCasa 任务成功或真实控制时延验收。

## 当前边界与未完成项

- Backend 仅迁移观测、动作构造和步进主入口；primitives、reachability、servo_state 与 Harness 中仍有 FK、控制器及仿真状态直读。P1 尚未完成依赖清理。
- 当前 SDK 的 action 是可信 Harness 内部回调，不是模型可提交的远端参数；RPC 操作白名单/注册表在 P3 前必须完成。
- 执行状态只在内存中；没有持久命令日志、崩溃恢复或跨进程幂等保证。传输断连与 outcome_unknown 待 P3。
- 取消只在提交前、动作返回及 PrimitiveContext.step 前生效；长时间几何计算、GPU 请求尚未加入有界检查点。超时不会抢占阻塞调用。
- 当前仿真停止推进即不再产生新物理步；真实机器人保持/停止策略尚未实现，不能直接用于真实硬件。
- 未迁移 EpisodeRunner、策略 worker 或 HTTP 服务；未替换原云端入口、未启动收费模型调用。
- P1 的真实底盘/手臂行为验收与完整 CloseDrawer 验收尚待执行；不因契约通过就切换默认运行目录。

## 下一批

完成后端读写清单与依赖迁移 → 真实原语对比 → 固定操作注册表 → 本地 HTTP 服务及故障注入 → 策略进程隔离 → 端到端任务评测。每阶段单独验收，禁止通过放宽阈值或增加预算掩盖回归。
