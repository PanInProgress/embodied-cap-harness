# r7 方案执行与验收对照

基准：[r7_reliability_plan.md](r7_reliability_plan.md)。本文区分代码实现、开发诊断、正式验收；当前正式验收尚未完成，不授权接触。

| 方案项 | 实现位置 | 已有证据 | 当前状态 |
|---|---|---|---|
| r6历史资料补齐 | r6批次的audit目录 | 完整归档SHA校验、23候选、9次历史发布；1次台面误放行，8次unknown | 已审计，历史数值真值不可追溯部分保留unknown |
| 真实动作摘要、可回查历史 | runtime/context_projection.py、workbench.py | ActionRecord真实字段/部分执行/递归限制测试 | 已实现 |
| 当前全相机与活动掩码上下文 | runtime/context_projection.py、coding_agent.py | 原图/掩码保留、可选图册省略、代码先于对应回执测试 | 已实现，真实诊断中 |
| 子目标—角色—绑定一致性 | planning/episode_plan.py、runtime/stage_contract.py | 角色修订撤销旧授权；无关目标不能完成阶段 | 已实现 |
| 对象—部件语义证据 | runtime/workbench.py、coding_agent.py | 父对象展示、归属与替代解释、实际模型请求包含新契约 | 已实现；语义正确性仍需独立验收 |
| 可编程几何诊断 | perception/diagnostics.py、geometry_workbench.py | 四类投影故障、孔洞点恢复、源像素、遮挡三角化、HTTP跨进程诊断 | 已实现 |
| 无效重试与传输重试 | runtime/workbench.py、model_client.py | 相同拒绝缓存、新点恢复、取消/重试耗尽、DNS/连接/超时分类 | 已实现 |
| 独立评估与历史发布审查 | scripts/offline_acceptance.py、export_acceptance_review.py | Agent关闭后生成CAD参考；相同状态RGB精确匹配；全部历史发布纳入 | 已实现，参考映射已视觉校准 |
| 预检、冻结、云端直连 | scripts/freeze_acceptance.py、run_cloud_direct.py | 哈希核验、EGL预检、stdin内存凭据、启动owner | 已实现 |
| 接触门禁 | scripts/evaluate_acceptance_gate.py | 撤销后的错误发布仍阻断；图像SHA与人工裁决对应测试 | 关闭；未满足九局独立通过 |
| 正式九局与最终统计 | 独立正式批次 | 尚未运行 | 待开发诊断结束后冻结执行 |

本地311项回归通过（23.062秒）；开发11云端311项通过（20.049秒）。开发11指纹445a7f66c096b5a8c2b59051db20c573d082a424e48256a6cd6aa824174bdff1。当前代码已同步草稿分支提交eed9d1d0b6e3ffcde090847e676b6189443b8233，未合并主分支。

已发现并修复的实际缺陷：传感器缓存与状态不同步；新角色契约未装入模型请求；视觉固定反馈夹带大量stdout；系统SDK说明重复；上下文投影将执行回执排到代码之前。此前失败批次保留，不能混入正式通过率。
