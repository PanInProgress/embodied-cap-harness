# HTTP 执行接口与策略子进程实施记录

日期：2026-12-07。接续 [M0–M1 记录](m0_m1_execution_progress.md)。

## 实际部署边界

```text
Harness 进程：模型调用、任务图、WorldService、环境所有者主线程
  ├─ 本地 HTTP 请求线程：校验、入队、状态与取消，不操作 env
  ├─ 主线程 pump：PolicyAPI → CommandExecutor → 闭环原语 → Backend
  └─ 独立 policy worker：生成的 Python → RemoteAPI → loopback HTTP
```

本批隔离生成代码，不额外启动第二套仿真环境。模型编排与执行端目前仍同属 Harness 进程；不是规划中最终的三进程完全分离。每段节点 policy 使用新 worker，不承诺跨 policy 保留 Python 变量；任务图、世界和持久命令记录仍保存在父进程。

## 新增能力

- `http_service.py`：仅监听 127.0.0.1，动态端口，每次服务随机 Bearer token；/submit、/status、/cancel、/health。操作白名单，参数必须为 JSON，拒绝非有限数、非法请求和超大请求。
- HTTP 线程只维护队列与状态；`pump()` 强制在创建服务的线程执行。一次只接受一个活动请求；同 ID 同参数返回原记录，不同参数拒绝。busy 不排队累积旧动作。
- 服务重建时从 SQLite transport 事件恢复请求结果；已完成请求不重放，未完成请求标为 unknown 并阻止新请求。该机制不能恢复环境或提供物理 exactly-once。
- `policy_worker.py`：只得到源码、服务地址、临时令牌与计算预算；没有 env、WorldService、控制器或模型 API 凭据。调用经过父进程原有 PolicyAPI 能力检查。
- `isolated_policy.py`：父进程启动、监督并回收 worker；标准输出与错误输出独立，结果为 JSON。提交回复丢失时重试相同请求 ID，不能生成新 ID 重发运动。
- worker 退出或达到监督期限时，执行端在检查点拒绝后续控制步；排队请求也检查 worker 存活。取消是请求标记，由环境所有者在检查点处理，不能把 HTTP 接受取消等同于物理停止完成。
- Linux worker 设置父进程死亡信号、CPU/内存/文件大小/文件描述符资源上限。仍保留 AST 与公开 API 校验；本批没有 Landlock/seccomp/容器文件系统隔离，不能称为完整 OS 沙箱。
- 物理命令仍通过 SQLite 日志记录；HTTP 请求 ID 通过 transport_request_id 关联命令。PrimitiveResult 新增 command_id / episode_id，便于按回执查询。

## 配置与运行

Harness 的直接 Python policy 默认使用 process；`HARNESS_POLICY_ISOLATION=local` 可按整局显式选择进程内基线，非法值报错。运行中不自动降级为直连。历史 flat CFG 路径仍属于兼容入口，没有伪称已隔离。

```bash
export HARNESS_POLICY_ISOLATION=process
export HARNESS_POLICY_MAX_SECONDS=300
export HARNESS_POLICY_MOTION_GRACE_SECONDS=180
PYTHONPATH=src python examples/close_drawer.py
```

300/180 为当前默认计算预算和监督宽限配置，不是经过全面时延标定的安全参数。原语已有约束与控制步预算保持不变。阻塞的 native/GPU 调用不能被 Python 检查点立即抢占；本批不提供真实硬件急停保证。

可用 `scripts/run_isolated_task.py` 通过标准输入接收现有模型凭据，避免将其写入命令参数和源码。用户凭据不提交 Git。

## 验证结果

独立云端 checkout 回归：187 项通过（9.689 秒）；补齐跨服务重建去重后，最终主 checkout 完整回归：189 项通过（12.459 秒），编译及差异格式检查通过。

新增测试覆盖真实 loopback HTTP 鉴权、ID 冲突与重复提交、busy、运行中查询/取消、已死 worker 拒绝排队运动、真实子进程往返、模型凭据不继承、计算预算、主线程执行、子进程回收及跨服务重建的去重/未知结果阻断。

真实 RoboCasa CloseDrawer seed3 场景中的旋转原语对照：

| 模式 | 控制步 | 实际 yaw 增量 | 轴平移 | 报告总耗时 | 结果 |
| --- | --- | --- | --- | --- | --- |
| 进程内 | 44 | 1.0143883 rad | 0.814143 mm | 101.750 s | 原有角度容差内通过 |
| HTTP + policy 子进程 | 44 | 1.0143883 rad | 0.814143 mm | 85.859 s | 原有角度容差内通过 |

报告：[进程内](validation/http_execution/rotation_local.json)、[HTTP/子进程](validation/http_execution/rotation_process.json)。两次单样本总耗时包含观测/几何等开销，不能据此声称 HTTP 提速。目标为 60°，实际约 58.1°，使用既有 0.035 rad 容差。

最终补丁真实复验再次通过：44 步，yaw 增量 1.0143883 rad，轴平移 0.814143 mm，总耗时 88.905 秒；见 [最终复验报告](validation/http_execution/rotation_process_final.json)。命令回执携带 command_id/episode_id，持久记录关联 policy_request_id 与 transport_request_id。

## 完整 CloseDrawer 任务验收

任务：CloseDrawer，seed3，沿用既有四阶段任务图、模型与 8 轮上限。实际运行目录为 `outputs/http_close_drawer_validation/CloseDrawer_seed3_20261207T130818Z_80303b`。

终态：运行完成，但 `success=false`，未通过关闭抽屉的任务验收。见 [完整运行摘要](validation/http_execution/close_drawer_run.json)。不能称为完整任务跑通。

- 所有 8 轮都停留在 locate_drawer；没有进入接近、接触及抽屉位移验收。
- 第 1 轮识别歧义；第 2–4 轮重复提交已呈现的搜索图像，被既有契约拒绝。
- 第 5–8 轮分别通过 HTTP 执行了真实换视角旋转；四次动作累计 104 控制步，单局记录从初期 9 步到最终 113 步。见 [命令记录](validation/http_execution/close_drawer_commands.json)。
- 记录中没有 worker 崩溃或通信终止。上述证据支持执行链路可用，不支持任务搜索策略有效，也不足以推断整体成功率与基线相同。
- 本次任务执行的是本批控制路径版本；任务运行期间未覆盖源码。随后补充的回执字段、模式校验与诊断关联在独立目录通过真实旋转复验；该最终版本没有另跑第二次收费完整任务。

后续任务算法重点是搜索进展约束：识别歧义后的具体证据需求、避免同一批图像重复交接、换视角后重新提交有效识别，而非只连续旋转。此项尚未作为本批基础设施改造的成功项。

主云端 checkout 的 187 项复查之后，又补充了服务重建的持久去重与两项测试，最终为 189 项通过。该收尾补丁经过真实 HTTP/子进程回归，没有再次运行收费完整任务或旋转轨迹；原语通过不代表抽屉关闭。

## 环境问题与处理

- 首次真实启动因 EGL 初始化失败，没有执行机器人动作。随后使用该主机已有的 NVIDIA EGL vendor JSON 与 extracted 运行库恢复；未把主机专用驱动打包入项目。
- 曾在启用 GPU 感知的环境变量下运行 CPU 故障注入契约，导致其注入点不被调用；按原有契约环境运行后通过。没有删除或放宽该测试。
- 完整任务沿用既有模型、任务图与控制条件，不将搜索策略失败归类为 HTTP 服务成功率，也不将基础设施中断隐去。
