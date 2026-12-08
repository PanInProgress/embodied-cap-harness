# 目标搜索闭环改造与 RoboCasa 验证

日期：2026-12-08。基线提交：900e09f8139185266152a3dc75d7753ba7ef2b44。

人工复核更正：第 2 轮旧管线虽然返回 localized，但身份审查把铝箔包装解释成了抽屉面板，不能计作正确定位。本文保留历史运行与测试记录；后续主路径见 [上下文三状态搜索](contextual_search.md)，不再自动用旧查询补识别。

## 问题与范围

先前 CloseDrawer seed3 运行 8 轮仍停留在 locate_drawer：重复交接已展示图像，随后四次换视角却没有完成新视图识别。本批将“换视角后必须评估当前视图”和跨轮搜索预算从提示词建议提升为运行时约束。

保留既有 WorldService、TargetRef、独立父物体身份审查、SAM3 分割、三维测量、接近约束和运动控制参数。没有引入固定方向扫描，也不放宽目标不确定性或接触验收阈值。

## 实现

- 新增 runtime/search_progress.py：同一节点维护 inspect_current、ground_current、choose_viewpoint、verify_target、ready、blocked 阶段，保存精确查询、识别尝试与缺失证据。
- 搜索节点的观察动作产生实际控制步后，记录 required_after_step；当前证据未评估前，下一次观察运动通过统一命令执行器返回明确拒绝，不执行物理动作。部分执行也需要重验。
- 若 policy 在换视角后直接交接，advance_search 使用记住的查询，选择当前仍有效的捕获帧，或当前主观察帧，调用原 resolve_target 完成识别。历史图像不用于授权当前几何。
- 只有 target_state 再次返回 localized 才由该自动路径发布 ready/TargetRef；stale、pending、预算不足不解除识别义务。原语/任务图仍执行原有后续验收。
- 默认每节点最多 18 次识别管线尝试、6 次产生控制步的观察动作；连续 3 个没有新增识别或运动的 policy 轮次耗尽停滞预算。这些是搜索资源上限，不是固定观察配方，也不是经过统计优化的参数。
- 预算跨 planner 轮次累计。查询措辞或节点目标修改不会重置预算；目标修改会丢弃旧查询/结果。不同节点拥有独立预算，目前未增加跨节点改名的全局预算管理。
- 同步缓存命中与异步去重请求不重复计费；新推理尝试消耗预算。每轮原有 6 次识别上限仍保留。预算耗尽与后端故障分开报告。
- 搜索记录包括 query、observation_id、camera_id、step、status、reason、view_need、visual_reason 和 target_ref；每轮 summary.json 保存 search_progress。
- 恢复节点可从既有目标记录复用查询；原目标身份与当前几何仍由已有管线核验。本批没有新增独立的层级实例跟踪器。
- 提示词版本为 11-search-state：优先评估有用当前视图；换视角后识别；按歧义/遮挡/几何失败原因选择下一步，不连续盲转。

## 回归

云端完整回归 200 项通过（11.584 秒）。新增 11 项测试，覆盖当前证据义务、旧帧/pending/预算不能解除义务、跨轮与查询变更的预算、停滞退出、新视图负结果、身份/几何未确认不能结束搜索、拒绝第二次运动、旧“移动后直接交接”policy 的回归及未完成异步请求的复用。

旧提示词测试中要求“six turns”的断言改为识别义务和持久预算；身份、几何、执行与服务测试保留。相关文件编译与差异格式检查通过。

## 真实验收与证据

沿用 CloseDrawer seed3、既有四阶段任务图、qwen3.8-flash、8 轮上限及控制约束，运行于原 HTTP/策略子进程路径。

首次运行 `CloseDrawer_seed3_20261208T072811Z_0b4f10` 在真实 SAM3 路径因缺少 SAM3_CHECKPOINT 停止，不计为搜索算法成败。见 [失败记录](validation/search_progress/sam_configuration_failure.json)。随后显式配置主机已有的 SAM3_REPO 和 SAM3_CHECKPOINT，未下载或替换模型权重。

重试目录：`outputs/search_progress_validation/CloseDrawer_seed3_20261208T073234Z_0d47c3`。

- 第 1 轮：左侧相机识别返回 parent_front_segmentation_unresolved，未发布无效目标。
- 第 2 轮：利用当前腕部相机完成定位，搜索阶段 ready，TargetRef 为 target-1。共两次识别尝试、零次搜索观察运动；两轮控制步均停留在初始化后的 step9。
- 第 2 轮成功来自生成 policy 主动在当前视图调用 resolve_target；不能将其全归因于自动补识别。运行时补识别机制另有契约回归覆盖。
- 第 3 轮：进入真实 preapproach，因 visibility_not_recovered 退出并转入证据恢复。
- 第 4 轮：恢复的当前视图已被评估，因 target_measurement_uncertainty_exceeded 未放行目标。

定位证据：[第 2 轮摘要](validation/search_progress/round_002_localized.json)、[识别记录](validation/search_progress/round_002_target_resolution.jsonl)。完整任务 8 轮结束，success=false，抽屉未关闭。第 5 轮因 task_entity_identity_unconfirmed 拒绝目标并保留明确的 view_need；第 6、7 轮因 base_route_not_found 拒绝底盘运动；第 8 轮恢复图依赖校验连续失败，终态为 planner_error。见 [逐轮终态摘要](validation/search_progress/close_drawer_summary.json)。最终异步复用补丁在任务结束后通过契约测试，本次模型任务使用同步 resolve_target，不作为异步路径的真实任务验收。

## 解释边界

本次是一次真实任务样本，模型输出存在变化；修复了 SAM3 启动配置。不能依据“上次 8 轮未定位、本次第 2 轮定位”宣称成功率提升或单一机制的因果效果。

本批解决的是搜索阶段的执行顺序、可观测性和资源边界；尚未实现学习型视角评分、完整几何信息增益、相邻视角的严格去重或新的动态实例跟踪。接近时的可见性恢复和测量质量仍需独立验收。

执行证据：[命令摘要](validation/search_progress/command_summary.json)、[最终回归日志](validation/search_progress/contract_tests.log)、[最终补丁源码清单](validation/search_progress/source_inventory.json)。完整原始 run.json 和 SQLite 保留在上述云端运行目录；源码清单记录任务结束后含异步补丁的版本。
