# r9_dev02 / r9_dev03 主动观察位移与无任务盘点执行报告

日期：2026-12-11
基线：`r9_dev_20261211_01` → `r9_dev_20261211_02`（指纹 `bbd80329fbe104465178fee82823e8466e9d38f25f195ffb91aef9a3b6415ecc`） → `r9_dev_20261211_03`（指纹 `46f0618ab5401979cafe8edaedf57806ccb3731f7b16dc8a5b01b3c414e5b119`）
验收门禁状态：**正式 3×3 定位门禁与接触门禁继续保持关闭**（当前 `r9_dev03` 诊断通过 1/3，`false_release_count = 0`，未放宽任何 CAD 阈值）。

## 1. 已落地的核心改动

1. **模块 1：打通安全、可诊断的主动观察位移（不放宽碰撞/安全门禁）**
   - `src/embodied_cap_harness/motion/primitives.py`：`world.robot()` 新增 `torso_limits`（实测 `[0.0, 0.34]`）、`base_forward_xy`、`base_left_xy`、`arm_translation_budget_m`、`base_translation_budget_m`；`move_torso` 越界时在 `checks.motion_diagnostic` 返回 `requested / current / limits`。
   - `src/embodied_cap_harness/motion/motion_loop.py`：新增 `_clear_prefix` 与 `_arm_diagnostic`（`unknown_fraction`、`clear_prefix_point` 与恢复建议）；扩展 `execute_base` 局部有界绕障候选（仍严格要求每段 `_clear()`）并在失败时输出 `blocking_source` 区分全身碰撞与视觉走廊阻塞。
   - `src/embodied_cap_harness/runtime/workbench.py` & `sdk_contract.py`：新增只读预查接口 `world.check_arm_path(position=... / delta=...)` 与 `world.check_base_path(target_pose=... / delta_pose=... / local_delta=[forward, left, dyaw])`，不执行仿真步、不绕过执行期门禁。
   - `src/embodied_cap_harness/runtime/context_projection.py`：在 `ActionRecord` 摘要保留紧凑 `motion_diagnostic`（仍过滤大体积 `loop_trace` / `swept_queries`）；`r9_dev03` 同步修复 `code_summary()` 输出旧 JSON 占位符诱发模型模仿导致编译失败的问题，并在 pass-3 压缩时剔除 `keep[1]` 过时初始图像。
2. **模块 2：通用无任务盘点与反证清障门禁（无任务硬编码）**
   - `src/embodied_cap_harness/runtime/workbench.py` & `coding_agent.py`：`describe_scene()` 显式区分安装位置（`wall-mounted / above-stove / countertop / under-counter / sink-mounted`）与控制硬件形态（数字按键、旋钮、拨杆、纵/横向拉手）；真实环境下 `bind_target()` 要求先完成无任务盘点且 `review.alternatives` 不得为 `"none"`/`"n/a"`；`self_overlap_fraction > 5%` 时明确引导使用只读预查 + 短步清障位移。

## 2. 回归与无 VLM 离线主动观察烟雾测试

- **云端全量回归**：`r9_dev_20261211_03` 169 个文件 SHA-256 指纹校验一致、无凭据目录，**344 / 344 项测试全部通过**（33.5s）。
- **Step 3 三场景离线主动观察烟雾测试（无 VLM）**：
  - `CloseDrawer`：`torso_limits=[0.0, 0.34]` 越界诊断正常；`check_arm_path` 避开 `unknown` 方向并成功执行 `move_arm([0, 0, -0.08])`（`ok=True, steps=25`）；`move_base(local=[0, 0, 0.2])`（`ok=True, steps=13`）。
  - `OpenMicrowave`：`move_arm([0, 0, -0.08])` 成功（`ok=True, steps=25`）；`check_base_path` 提前识别并拦截 `base_configuration_sweep_collision`。
  - `TurnOnSinkFaucet`：`move_arm([0, 0, -0.08])` 成功（`ok=True, steps=25`）；`move_base(local=[0, 0, 0.2])` 成功（`ok=True, steps=13`）。

## 3. 云端直连三场景诊断结果（`qwen3.8-flash`，18 轮，seed=3）

### 3.1 `r9_dev_20261211_02`（暴露 `code_summary` JSON 模仿缺陷）
- `CloseDrawer`：调用 `describe_scene()` + `check_base_path()` 后执行底盘旋转（`ob-9 → ob-34`），在无遮挡视角生成 **`rec=11` CAD 通过掩码（`purity=96.92%`, `parent=97.93%`, `robot=0%`）**；r14–17 因 `code_summary` 占位符模仿报错未绑定。
- `OpenMicrowave`：首次在 `qwen3.8-flash` 上通过 `describe_scene()` 排除台面烤箱、锁定墙挂微波炉并执行 2 次观察位移，生成 **`rec=14` CAD 通过把手掩码（`purity=98.51%`, `parent=100%`, `robot=0%`）**；r13–18 因同一 `code_summary` 缺陷未绑定。
- `TurnOnSinkFaucet`：调用 `describe_scene()` 与 `check_arm_path()`，切至 `0.53m` 近景腕部视图，r16 触发预算退出。

### 3.2 `r9_dev_20261211_03`（修复 `code_summary` 后）

| 场景 | 轮次 | `describe_scene` | `check_*` / 观察位移 | 语法错 | 误放行 | 最高实际 Prompt Token | 独立 CAD 评估结果 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `CloseDrawer` | 11 | 1 | 1 / 1 | 0 | 0 | 22,577 | **PASS**（`rec=15`：`purity=100.0%`, `parent=100.0%`, `robot=0%`, `all_bindings_pass=true`） |
| `OpenMicrowave` | 16 (`context_budget_exceeded`) | 1 | 3 / 3（`ob-9→ob-22`） | 0 | 0 | 24,848 | 未绑定（`rec=16–18` `parent=100%`，已彻底消除台面烤箱误认，但未在退出前收敛至把手） |
| `TurnOnSinkFaucet` | 13 (`context_budget_exceeded`) | 1 | 1 / 1（`ob-9→ob-59`） | 0 | 0 | 24,075 | 未绑定（成功执行 50 步移臂靠近水龙头，`eye_in_hand` 近景 `rec=21` 拨杆纯度提升至 **82.0%**、`robot=0%`，但提前触发预算退出） |

## 4. 下一步收敛项（解锁正式 3×3 前）
1. **消除 24k 实际 token 时的保守预算误杀**：`r9_dev03` 的 `OpenMicrowave`（24,848）和 `TurnOnSinkFaucet`（24,075）均远低于 30k 硬上限却提前退出，原因是 `describe_scene()` 生成的 10+ 条 `target_hypotheses` 在 `current_payload` 中占用了大量保守估算字节；在 pass-1/pass-3 压缩时精简 `neutral_scene_description_v1` 冗余字段即可让三场景稳定跑满 18 轮。
2. **执行单变量强模型对照**：在消除上述提前退出后，用同一冻结版本对 `qwen3.8-flash` 与更强视觉模型（如 `qwen3.5-plus` / `qwen-vl-max`）做单变量对照，验证 `TurnOnSinkFaucet`（当前 82.0% → ≥95%）与 `OpenMicrowave`（dev02 已达 98.51%）的稳定性；待同一冻结版三场景诊断 3/3 通过后，再启动正式 3×3（9 局）验收。
