# 发布副本验证（2026-12-06）

在云端独立目录 `/root/embodied-cap-harness/`，使用现有 RoboCasa Python 3.11 环境执行：

- `compileall.compile_dir(root, quiet=1)`：通过，全部 Python 文件可编译。
- `python run_contract_tests.py`：150 tests，0.323 秒，全部通过。
- 本地检查：未包含真实 API 密钥、私钥、模型权重、环境配置或原始实验数据；API 鉴权从环境读取。
- 发布适配：GPU 解释器、SAM3 源码和权重通过环境变量配置；服务脚本使用仓库内相对位置；输出写入 outputs。

此套件检查数据契约、证据失效、搜索交接、传输错误分类、原语约束与缓存等，包含 mock，未执行真实 VLM 调用、SAM3 GPU 推理或完整 RoboCasa 任务。发布副本的跨主机安装和 GPU 实跑仍需目标机器上的资产、驱动及权重验证。
## 分层项目结构验收

2026-12-06，在独立云端目录 /root/embodied-cap-harness-structured 验证：

- 基于 pyproject.toml 成功构建 wheel，并用 pip --no-deps --no-build-isolation 安装到临时目录。
- 从 /tmp 导入安装副本的 48 个非工作进程模块/包，全部成功，未靠源码当前目录掩盖导入错误。
- 安装副本含全部三个 GPU 服务脚本，客户端路径指向安装包内 workers 目录。
- 使用安装副本运行 python -m tests.run_contract_tests：150 项检查全部通过，0.310 秒。
- 当前检查与历史脚本分别放 tests/ 和 tests/legacy/；测试跨模块导入与 mock 地址已同步迁移。
- 此次没有新增真实 GPU 推理或端到端任务验收；跨层循环依赖的进一步解耦仍见 architecture.md。
