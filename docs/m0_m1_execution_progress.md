# M0–M1 执行日志与恢复协议实施记录

日期：2026-12-07。对应 [改进规划书](harness_improvement_proposal.md)。本批开始实施 M0–M1；不是 M0–M6 全部完成。

## 基线

- 云端：pankj-24c1，独立目录 /root/embodied-cap-harness-execution。
- Git 基线：9538461ce18a0a5925727b4275b784c3ebaa8c31；开始时工作区干净。
- 本次修改前云端 158 项契约检查通过（0.308 秒）。使用 /root/miniconda3/envs/robocasa/bin/python。
- 新增 scripts/audit_execution_boundary.py，输出源码 SHA256、依赖版本及环境步进/状态、世界更新、任务图和生成代码入口的文本清单。它是迁移清单，不是隔离完成证明。

## 已实现

1. 新增 ExecutionJournal：每 episode 一个 SQLite 数据库，DELETE journal + synchronous=FULL，命令状态和事件在同一事务提交。用 OS 非阻塞文件锁阻止第二个所有者接管活跃日志。
2. SDK 在提交前写 request_prepared；执行器分别持久化 accepted、running、取消请求及 terminal。动作在 running 提交成功之后执行，终态落盘失败会阻止后续执行。
3. 关联 model_request_id、policy_request_id、task_node_id、command_id。当前模型接口生成整段 policy，并无原生工具调用 ID，tool_call_id 保持 null，不伪造。planner_attempts.jsonl 与执行事件使用同一模型尝试 ID；目前这是尝试记录完成点的关联，尚非完整的模型请求发送前日志。
4. 重启后 queued → not_started，running → interrupted/outcome_unknown。旧命令只供查询，绝不恢复 Python 回调或自动重放。发现未知结果时拒绝所有新动作；必须核对并开启新 episode，当前没有自动解除流程。
5. policy 计算预算和运动时限分离。计算预算在模型代码行与 SDK 提交边界检查；已运行原语不因计算预算自动取消，动作结果先记录，再返回 policy_budget_exhausted，阻止后续提交。预算异常继承 BaseException，避免被生成代码的 except Exception 吞掉。
6. 修复模块顶层生成代码在安装 trace 之前执行的预算缺口；policy 顶层和 run 函数均受计算检查。
7. Harness 单局创建 execution.sqlite3，执行事件携带关联 ID，结束时释放日志。新增只读查询脚本，不通过打开所有者日志来查看结果，避免误触恢复。

## 验证

云端完整回归：176 项通过（3.399 秒）；源码编译及 git diff --check 通过。新增 18 项测试，旧预算测试按新的结构化退出契约调整。

覆盖：真实子进程在 accepted 后、动作产生效果后、terminal 后退出；重启禁止重放；未知结果阻止新命令；重复所有者与 episode 冲突；接受/运行/终态写入失败；policy 时限后动作结果保留与新动作拒绝；生成代码死循环、顶层死循环和 except Exception；只读查询不修改活跃记录。

子进程测试中的文件标记代表一个不可回滚副作用，用于验证故障协议，不代表真实机器人动作。没有调用收费模型，没有运行完整 RoboCasa CloseDrawer；没有宣称任务成功或真实性能达标。

## 使用

```bash
PYTHONPATH=src python -m tests.run_contract_tests
python scripts/audit_execution_boundary.py > /tmp/harness_boundary_inventory.json
python scripts/inspect_execution_journal.py outputs/<run>/execution.sqlite3
python scripts/inspect_execution_journal.py outputs/<run>/execution.sqlite3 --command-id <id>
```

数据库及锁文件不提交 Git。只读查询不负责恢复环境；恢复所有权时才进行日志状态转换。

## 限制与后续

- 当前是进程内执行；没有 RPC、独立策略 worker、环境恢复或物理 exactly-once 保证。API 网络时限仍由现有模型客户端管理，没有将其变成运动取消。
- trace 无法抢占阻塞的原生/GPU调用；policy 预算到期也不会立即截断运行中的原语。已有运动 timeout_s 仍只在执行检查点生效，Harness 尚未为每种操作建立统一默认运动时限、进展 heartbeat 与有上限的等待升级策略。相关配置需结合真实基线在 M2–M4 完成，不能称为完全有界的执行沙箱。
- 持久日志不等于物理状态可恢复；未知执行一律停止继续动作。当前没有自动恢复任务图和 Python 命名空间。
- SQLite FULL 的刷盘延迟尚未在真实伺服任务测量，日志只写命令/策略边界，不逐控制步刷盘；控制细节仍由原运动记录承担。
- M0 已完成软件回归基线与清单工具；固定真实布局的阶段效果/时延基线尚未采集。参考源码 commit/hash 还需在后续基线清单中固定。
- 下一批：审查清单、完成 Backend 读写迁移与操作注册表，补真实原语对比，再进入 M3 本地执行服务。保持原控制阈值和步数预算。
