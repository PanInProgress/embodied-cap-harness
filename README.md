# Embodied CaP Harness

用于 RoboCasa 的具身 Code as Policies 研究原型。VLM 维护可修改的任务图，并针对当前阶段编写完整 code policy；运动原语依据世界记录执行短时闭环控制。

**当前状态：研究原型，尚未验收关抽屉端到端成功。契约回归检查通过不代表真实任务成功，也不代表实时性能达标。**

2026-12-07：新增 loopback HTTP 执行接口与独立 policy 子进程，保留父进程的世界与环境所有权。
189 项云端回归通过；真实底盘旋转的进程内/HTTP 对照均为 44 步，实测转角一致。完整 CloseDrawer 验收已执行，结果为失败，尚未进入接触阶段。完整边界与证据见 [HTTP 与策略隔离](docs/http_policy_isolation.md)。

2026-12-08：新增持久搜索状态、换视角后的当前证据识别义务、跨轮预算与停滞退出。200 项回归通过；CloseDrawer seed3 第 2 轮曾通过旧定位检查，但后续看图发现目标误认，撤回定位成功结论；完整任务失败。见 [搜索闭环实施与验收](docs/search_progress_implementation.md)。

2026-12-08 后续改造：上下文规划器维护当前目标及 visible/inferred_direction/unknown 三种状态；SAM 只返回候选，实际掩码必须回到规划器复核，再独立检查当前几何。新增定位专用运行范围。见 [三状态搜索实施](docs/contextual_search.md)。

## 三层链路

1. **感知与世界记录**：RGB-D + 标定 + 机器人状态 → 空间采样表面 → 扁平地点、实体、部位表，以及仅用 ID 关联的关系和精简观测记忆。VLM 提议目标框，SAM3 分割，深度反投影与关联产生持久部位引用。当前识别链路使用 VLM + SAM3。
2. **运动交互原语**：手臂、末端姿态、底盘、躯干、夹爪、柔顺接触；输入检查 → 当前证据/几何/控制约束 → 短动作执行 → 感知回灌 → 成功、继续或明确退出。局部恢复后必须重新验收当前几何与剩余运动。
3. **VLM 规划**：定位、动作、异常恢复、终止四类节点；节点内 policy 可查询、移动、收集视图、识别及分支循环，阶段无法继续时再返回高层。历史视图用于方向选择，不直接授权当前运动。

全局持久三维占据地图不是必需结构。局部规划几何从表面记录生成。几何工作进程常驻；SAM3 处理器在语义工作进程中复用。

## 项目结构

```text
embodied-cap-harness/
├── pyproject.toml              # 可安装的 Python 项目与依赖
├── src/embodied_cap_harness/
│   ├── perception/             # RGB-D、分割、VLM 定位及三维测量
│   ├── world/                  # 世界记录、几何、关联、查询与证据存储
│   ├── motion/                 # 原语、伺服、可达性与局部路径
│   ├── planning/               # 任务图、提示词和节点策略生成
│   ├── runtime/                # Harness 编排、policy 执行与服务客户端
│   ├── contracts/              # 数据类型、执行证据和 API 契约
│   └── workers/                # 常驻 GPU 服务、深度处理和 SAM3
├── examples/close_drawer.py    # 真实任务示例，会调用 VLM
├── scripts/                    # 几何专项验收与结果导出工具
├── tests/                      # 契约回归与历史检查
└── docs/                       # 架构、验证和源码迁移记录
```

运行代码统一从 `embodied_cap_harness` 导入，测试和实验入口不进入发行包。
`docs/source_manifest.json` 保留整理前云端导出文件哈希；`docs/layout_migration.json` 记录路径迁移。
当前验收集合由 `tests/run_contract_tests.py` 明确列出；其他历史检查不自动计为当前验收。

## 环境与上游版本

目标运行平台为 Linux + NVIDIA GPU。原云端使用 Ubuntu 20.04、驱动 550.40.07、Python 3.11。主环境为 robosuite 1.5.2、MuJoCo 3.3.1、NumPy 2.2.5；工作环境为 PyTorch 2.7.1+cu126，并安装 SAM3 的依赖。GPU RPC 使用 POSIX 管道，Windows 仅用于整理源码。

上游固定 commit：

| 依赖 | Commit |
| --- | --- |
| RoboCasa | `7bfc60c9d26c02506d4265cbe0e86b35e6e25d42` |
| robosuite | `5ce6643f3092639d08f7b0f90ed1c6a84f50552c` |
| SAM3 | `31cb7e624e4fe95301b1be1d4e809111593d2e45` |
| HexaShell（参考来源，非启动依赖） | `914d482e1d9fcf9a6b55c5e3b9334eafb534658f` |

在主环境安装 RoboCasa、robosuite 对应源代码及资产，再 `pip install -e .`。另建 GPU 工作环境，安装对应 PyTorch 与 SAM3 源码依赖，准备有权使用的 SAM3 权重。该仓库不包含仿真资产、上游源码或模型权重；分别遵循各自许可与安装说明。

```bash
# 在主环境，仓库根目录执行；路径替换为实际路径。
export DASHSCOPE_API_KEY='your-key'
export HARNESS_WORKER_PYTHON=/path/to/hexa/bin/python
export SAM3_REPO=/path/to/sam3
export SAM3_CHECKPOINT=/path/to/sam3.pt
export HARNESS_GEOMETRY_GPU=0
export HARNESS_SEMANTIC_GPU=0
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
python -m tests.run_contract_tests
python examples/close_drawer.py
```

`.env.example` 只提供变量清单，不会自动加载。主环境也需能使用 RoboCasa 资产。EGL 必须先在目标主机上独立验收；若需指定 NVIDIA vendor JSON，外部设置 `__EGL_VENDOR_LIBRARY_FILENAMES`。没有把原主机的驱动库打包进来。`HARNESS_WORKER_PYTHON` 未设时使用当前解释器，因而该解释器必须同时具备 GPU 工作依赖。

模型与端点目前在 `src/embodied_cap_harness/planning/llm_planner.py` 中配置为 `qwen3.8-flash` 和 DashScope compatible chat completions；使用前确认账户可调用该模型。API 密钥仅从环境读取。

## 实验记录和限制

运行结果默认写入 `outputs/`，包括轮次观测、policy、模型返回、任务图与执行反馈；这类输出可能很大，默认不上传 Git。模型返回的文字分析属于模型输出，不等同于可验证的内部思维过程。

此前真实专项验收：一次约 60° 底盘旋转执行 44 步、72.05 秒，实际约 58.1°，轴位置变化约 0.814 mm。多视角搜索实验执行 200 步、930.92 秒；这些数据不构成完整六视图扫描或任务成功。最近端到端仍受目标身份/几何质量及模型服务网络错误影响，不能宣称已经跑通。需要继续分别验收定位、持续引用、接近、接触及真实抽屉位移。

首次整理发布仅调整项目布局、启动路径和复现说明，历史验证见 `docs/validation.md`；后续执行协议与真实验收结果按日期记录于 `docs/` 的实施记录中。

仓库名称和介绍可以之后在 GitHub Settings 修改。当前未附加新的开源许可证；公开可见不自动授予额外的使用许可。
