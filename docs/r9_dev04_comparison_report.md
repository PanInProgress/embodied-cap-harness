# r9_dev04 执行与单变量强模型对照报告（Batch A `qwen3.8-flash` vs Batch B `qwen3.8-max`）

日期：2026-12-11
冻结源码：169 个文件（Batch A 与 Batch B 源码逐字节一致，仅切换 `freeze.json` 中的 `model`）
- Batch A (`qwen3.8-flash`) 云端校验指纹：`da2769fdca3ed869471b39eb2e269d17083f3452d9de38da3ced713045090d72`（346 / 346 项云端回归通过）
- Batch B (`qwen3.8-max`) 云端校验指纹：`3c37e598983c3fc224a904160002d9ae7b1b621d291653a3d5c97115452fb5df`（仅 `model` 变更为 `qwen3.8-max`，`valid: true`，无凭据目录）
门禁状态：**严格按阶段 3 决策矩阵，暂不进入正式 3×3，接触门禁继续保持关闭**。

## 1. 阶段 1 & 2 修复验证
- `src/embodied_cap_harness/runtime/context_projection.py`：在 pass-1/pass-3 压缩 `current_payload` 中失效假设、冗余 `neutral_scene_description_v1` 字段与历史测量，保留活跃区域与最近有效证据；Batch A 三场景 **0 次 `context_budget_exceeded`**（实际最高 prompt token `21.7k–22.6k`）、**0 次语法错误**。
- `src/embodied_cap_harness/runtime/workbench.py` & `coding_agent.py`：新增 `segment()` `mask_quality.connected_components` 与 `bbox_fill_ratio`，强化部件角色防漂移提示；新增 2 项定向单测，云端全量回归 **346 / 346 通过**。

## 2. Batch A (`qwen3.8-flash`) vs Batch B (`qwen3.8-max`) 单变量对照

| 场景 | Batch A (`qwen3.8-flash`) | Batch B (`qwen3.8-max`) | 独立逐图与 CAD 归因 |
| :--- | :--- | :--- | :--- |
| **`CloseDrawer`** | **PASS**（9 轮, `purity=99.96%`, `parent=99.96%`, `robot=0%`, 0 错, 0 误放行） | 未绑定（r16 `context_budget_exceeded`，`rec=16` 已拿到 `purity=95.20%` PASS 候选，因 9 次执行期异常耗尽轮次，`false_release=0`） | 抽屉前板链路稳健；需排查 `max` 在抽屉中触发的 9 次执行期异常 |
| **`OpenMicrowave`** | 未通过（13 轮，`parent=100%` 但 `purity=0%`，将门/按键绑为把手，1 次误放行） | **PASS**（仅 **3 轮**！`purity=96.98%`, `parent=100.0%`, `robot=0%`, `false_release=0`, 最高仅 `17,875` token） | **历史首次全链路 CAD+逐图通过墙挂微波炉把手定位**（`binding_18.png` 复核确认绿色掩码紧贴竖直把手、三维点与法向准确）；证实此前微波炉失败属于 `qwen3.8-flash` 细粒度部件分辨上限 |
| **`TurnOnSinkFaucet`** | 未通过（12 轮，`parent=95.5%`, `purity=35.8%`, 未移臂, 1 次误放行） | 未通过（6 轮，主动执行 **73 步移臂靠近水龙头 `ob-9→ob-82`**，`parent=97.1%`, `purity=50.7%`, `robot=0%`, 1 次误放行） | 逐图审查 `binding_28.png` 与 `ob-82-robot0_eye_in_hand_reference.png` 证实：腕部相机已清晰拍到近景拨杆且**三维点准确落在拨杆尖端**，但因提示框左侧偏宽包入水龙头立管，SAM3 输出**多连通分量碎片掩码**（一半在拨杆、一半散落在立管），拉低纯度至 50.7% |

## 3. 下一步定向收敛项（进入 3×3 前最后两处小改动）
1. **拦截碎片化多连通分量掩码（根治 `TurnOnSinkFaucet` 50.7% 误放行）**：在 `workbench.py` 的 `bind_target()` 中，当掩码存在显著分离的多连通分量（例如次大分量占总像素 `> 10%` 或 `connected_components > 1` 且非目标点所在分量占比过高）时拒绝绑定，直接提示 Agent 缩小提示框或通过 `derive_region()` 只保留目标点所在的连通分量（针对细长部件如水龙头拨杆立竿见影，且完全通用、无任务硬编码）。
2. **排查 `qwen3.8-max` 在 `CloseDrawer` 的 9 次执行期报错**，随后用 `qwen3.8-max` 重跑一次 3 场景诊断；一旦 `3/3` 独立 CAD 通过且 `false_release_count = 0`，立即冻结并启动正式 3×3（9 局）验收。
