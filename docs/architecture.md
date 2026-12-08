# 模块边界与运行方式

当前搜索主路径：节点规划器用全部当前图像决定目标与三种状态 → 定位或一次观察 → SAM 实际掩码/动作回执反馈 → 上下文复核 → 独立几何验收。目标版本、观测集合及定位提案共同约束请求；实现见 [三状态搜索](contextual_search.md)。旧单视图自动补识别路径已被替换。

2026-12-08 搜索增量：SearchProgress 按节点保存查询、当前证据义务、尝试、预算及缺失证据；policy 交接后由父进程补全必要识别。只有现有身份与几何验收通过才能发布目标。见 [实施与真实任务结果](search_progress_implementation.md)。

HTTP/策略隔离增量：生成代码在独立子进程运行，通过受鉴权的 loopback HTTP 调用父进程的 PolicyAPI。
HTTP 线程只入队与查询，环境所有者主线程 pump 执行原语。当前模型编排与执行仍同进程。
详细边界、配置、真实旋转对照和限制见 [实施记录](http_policy_isolation.md)。

M0–M1 增量：单局执行日志持久化为 SQLite；SDK 提交前、执行前和终态都有事务记录。
policy 计算预算与运动执行时限分开；恢复旧日志只查询、不重放，未知结果阻止后续动作。
具体行为、云端 176 项回归及未完成项见 [实施记录](m0_m1_execution_progress.md)。

2026-12-07 执行边界增量：`HarnessApi.invoke → RobotClient → CommandExecutor → 原语`。
`RoboCasaBackend` 已接管原语主路径的动作构造、观测和步进；FK 与部分状态直读尚未迁移。
当前仍为进程内执行，不是 HTTP 服务。规划与验证限制见 [改造规划](execution_service_plan.md) 和 [实施记录](execution_service_progress.md)。

- perception：提取观测与目标测量，不制定任务阶段。
- world：持有扁平节点、ID 关系、空间表面和精简记忆；为运动与规划提供统一查询。
- motion：依据世界证据执行短时伺服，返回实际进展、退出原因和恢复条件。
- planning：维护任务图并生成节点级 code policy。
- runtime：编排观测、规划、policy、原语与回灌；服务客户端连接独立 GPU 解释器。
- contracts：共用类型、API 描述、依赖捕获与证据失效约束。
- workers：GPU 计算实现；按文件路径启动，随安装包分发，不依赖当前工作目录寻找脚本。

本次按职责归属迁移现有模块，保留算法与控制语义；这不是依赖倒置重写。
现有 world、motion 与 runtime 之间仍有运行时交叉依赖，后续应通过协议接口逐步解耦。
跨层调用使用明确的包导入，不保留原顶层 perception 别名。

从仓库根目录先执行 `pip install -e .`，再运行 `python -m tests.run_contract_tests`。
真实任务入口：`python examples/close_drawer.py`。
底盘专项验收：`python scripts/validate_base_rotation_axis.py`。
实验导出：`python scripts/export_search_run.py --help`。
