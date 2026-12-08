# 上下文驱动的三状态目标搜索

日期：2026-12-08。此改造替换此前“查询字符串→选择单张图→多次 VLM 审查→自动 localized”的主路径。

## 当前链路

任务指令、当前全部相机图像、历史观测、动作回执、上轮定位反馈共同进入节点规划器。它是当前目标的唯一决策者，输出 `search_decision`，并编写这一轮策略。

| situation | 必须提供的证据 | 执行 |
|---|---|---|
| visible | 当前对象和所需部位框、观测 ID、辨认依据 | 对支持视图分别运行 SAM，返回候选图与测量，下一轮回看实际掩码 |
| inferred_direction | 目标不可见、方位假设及支持观测、希望获得的新证据 | 执行一次声明的观察动作，返回全部当前图像和实际回执 |
| unknown | 无可靠方位、探索理由和希望获得的信息 | 执行一次声明的探索观察动作，再进行上下文判断 |

目标可见但实际掩码或深度证据不足时，可以保留 visible，通过对已展示候选的 insufficient 反馈提出一次观察需求。不能为了移动而谎称目标消失。

## 决策与证据协议

`current_goal` 包含稳定的 id、正整数 revision、object、part、purpose，以及任务语义类别 object_category/part_category。查询措辞不再由定位模块自行选择；改变目标语义必须 revision+1 并说明 goal_change_reason。预算不随版本变化重置。

`evaluated_observation_ids` 必须完整对应当前观测集合。历史图像能支持方位假设，不能充当当前几何。`groundings` 的每项明确绑定当前观测 ID，包含对象框、部位框和观察依据；坐标统一为两轴 0–1000。没有中心框回退。

SDK 的主接口为：

```python
s = api.search_state().progress
d = s.decision
g = s.current_goal
result = api.resolve_target(g.id, g.revision, d.evaluated_observation_ids)
```

`request_target` 使用相同参数；`wait_target`/`target_result` 等待原请求。HTTP 白名单沿用这些公开方法，父进程执行同一协议校验。

去重包含目标版本、完整观测集合和定位框摘要。同一目标在同一图像上修正错误框允许重新分割，不需要伪造目标版本；相同框不会重复推理。异步请求固定其决策和图像，旧目标版本、旧观测或旧提案的结果不会用于当前目标。

## 分割不等于定位验收

`task_grounding.py` 不再请求 VLM 推断目标或选择相机。它只处理已经由上下文规划器给出的逐视图框，保留原图、VLM 框、SAM 掩码、局部放大图、掩码索引和三维测量。

SAM 返回 `candidate`，不直接发布可用 target_ref。下一次规划请求同时带上全部当前原图、候选框/掩码/放大图，以及候选测量摘要。规划器用 `mask_review` 对实际展示的候选及具体掩码索引给出 accepted/rejected/insufficient。

只有对象身份、部位归属、实际掩码的语义支持和当前几何共同成立，记录才成为 `interaction_ready`。对跨视图可检查的测量点，核对其深度支持及其他视图的部位掩码；遮挡或出框如实记为未确认，不伪装成多视图一致。几何有效和 VLM 自报一致仍不是仿真真值。

目标语义改写会撤销旧版本的语义授权。恢复验收也要求交互目标语义有支持；纯几何测量不能单独完成恢复或授权机械臂动作。

## 观察执行与预算

观察动作必须与决策中的 operation/arguments 一致，通过现有命令执行器、碰撞和可达性检查执行；同一决策只允许尝试一次。失败也记录回执，不直接重试。执行后捕获当前各相机视图，并回到上下文决策。

不再在 policy 结束后用旧查询自动识别某一张图。下一轮可以保持原目标但改变三状态分类，或有理由地修正目标。

默认同节点累计最多 18 次识别管线、6 次观察尝试、24 次规划模型请求；停滞预算继续保留。计数分别记录，节点改名的全局预算管理尚未扩展。后端故障与目标不可见分开报告。

## 定位专用验证

`scripts/validate_localization_only.py` 选择 CloseDrawer、OpenMicrowave、TurnOnSinkFaucet 三个仿真场景。任务名仅用于构建环境，当前对象和部位由规划器依据 episode instruction 与图像决定，不再按任务名指定面板/把手。

该入口仅含 locate/recover 图节点，禁止全局操作节点、接触、夹爪控制和完整任务成功检查。允许经检查的观察运动，到定位验收即停止。`localization_passed` 与完整任务 `success` 分开；后者不在该范围内。

```powershell
# 在已配置 RoboCasa、GPU/SAM 与模型凭据的云端环境中运行
python scripts/validate_localization_only.py --rounds 6
python scripts/render_localization_review.py <run_dir>
```

渲染脚本为每个实际候选导出原图/VLM 框/SAM 掩码并标注规划器的反馈。此前小烤箱、出水嘴的错误放行图是旧管线失败证据，不能作为本次改造的通过结果。

## 验证记录

最终完整云端回归 230 项通过（13.355 秒），包括三种状态、完整观测校验、目标版本、预算保持、错误/未展示掩码拒绝、跨视图冲突、异步去重与过期、同图修正框、可见但证据不足、定位范围限制，以及真实 HTTP 策略子进程不能从 SAM 候选直接完成。

这些是协议与运行时测试，未证明 VLM 的语义识别准确率；真实场景结果另行记录，不用测试数量代替定位图人工核验。

## 真实定位验收（新闭环首轮）

| 场景 | 程序结果 | 图像复核 |
|---|---|---|
| CloseDrawer seed3 | 3 轮，未通过定位，重复未复核候选后退出 | 候选含抽屉内部和包装物，不能计为正确面板；未发布可用目标 |
| OpenMicrowave seed3 | 2 轮，程序接受掩码并通过几何 | 仍框到台面小烤箱，属于语义误放行，不计正确定位 |
| TurnOnSinkFaucet seed3 | 2 轮，程序接受掩码并通过几何 | 腕部视图中的候选靠近画面边界，证据不足以确认控制柄，不计正确定位 |

三个运行均使用定位专用范围，完整任务 success 不参与判定。原始运行目录位于云端 outputs/contextual_localization；框/掩码图已取回 docs/validation/contextual_search。

据首轮结果进一步收紧：当前 SAM 候选图已展示时，下一次同目标决策必须明确填写 mask_review；旧观测候选仅作为历史图像，不能接受。SAM 各掩码增加编号和逐掩码放大图。最终 230 项回归包含这些变化。抽屉复测已完成：第 2、3 轮明确 rejected 铝箔候选，3 轮后以 repeated_blocker_without_new_action 退出，未找到正确部位。最后的跨节点请求隔离修复另经回归验证，不改变这些图像的语义结论。

这些结果证明了运行路径和失败记录，未证明识别准确率提高。上下文 VLM 仍可能把错误类别或部位解释成任务目标；几何一致也无法排除这种语义错误。

复测目录：outputs/contextual_localization_review_required/CloseDrawer_seed3_20261208T085448Z_b4dbba。运行报告见 [抽屉复测](validation/contextual_search/drawer_review_required_run.json)、[微波炉](validation/contextual_search/microwave_run.json)、[水龙头](validation/contextual_search/faucet_run.json)，以及 [最终回归日志](validation/contextual_search/contract_tests.log)。本批真实运行在初始化后控制步保持 step9，未实际覆盖定向观察/未知探索的物理运动；这两条分支当前由运行时和 HTTP 回归覆盖，仍需真实搜索验收。
