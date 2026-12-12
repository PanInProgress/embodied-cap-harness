# Episode trace格式与验收

实现入口：runtime/episode_trace.py，接入coding_agent、model_client和Workbench。它是主机侧证据记录器，不是Agent工具，不读取或改变任务真值。

## 目录

现有episode目录、round_001/cell.py、cell_result.json和conversation.json继续保留。新增episode/trace：

- episode.json：任务、scope、轮次预算及显式说明含义。
- requests/<request_id>/request.json：实际投影后的请求payload；图片可逆替换为资产引用。
- input_manifest.json：主/辅助调用purpose、parent_round、canonical payload SHA、投影和是否发送。预算拒绝为send_permitted=false、transmission=not_sent。允许发送仅表示已准备，实际传输结果以attempt和provider响应为准。
- response.json/response.txt：完整provider响应及原始content。注入测试client明确标为injected_client，不冒充云端请求。
- attempts.jsonl：尝试开始/结束及usage/未知成本，失败尝试不覆盖；HTTP错误响应独立保存。
- rounds/0001/round.json：该轮主请求及嵌套请求关联。
- decision.md/code.py/parsed.json：完整代码外显式说明、原样代码及解析结果；不补写模型未输出的隐藏思维。
- execution.json/feedback.json/record_delta.json/tool_calls.jsonl：真实执行、反馈、提交/拒绝和工具时间线。
- observations.jsonl：全部来源帧的时间、相机、机器人状态和不可变NPZ资产；RGB/深度/标定/自体掩码随帧保留。
- actions.jsonl：实际动作记录，与工具开始/结束分别可查。
- assets/<sha256>：发送图片字节、NumPy数组、来源NPZ按内容寻址；同一字节去重。
- events.jsonl：总时间线，未结束的工具/模型尝试可识别。
- result.json/integrity.json/review.html：最终结果、资产完整性及只读浏览报告。

batch源码/配置/依赖/权重清单仍由现有freeze和环境记录入口负责，不在每轮重复复制；原始world checkpoint与trace均保留。独立CAD评估只在Agent关闭后生成，不写入Agent的世界记录。

## 一致性约定

request的SHA为可重建JSON payload的规范化哈希，不声称HTTP序列化实体逐字节相同。图片引用恢复实际发送的PNG/data URL，而非重新缩放原图。原始相机RGB、局部图和叠加图各自保留来源，不能混用。

world.archive_all在Harness创建世界时开启，防止进入Coding循环前的帧已经淘汰。存盘前flush异步写入；checkpoint保留淘汰帧的归档blob。日志、来源或资产写入失败不继续发起新工具调用；已发生副作用不会被叙述成回滚。没有自动重放。

完整性检查校验所有JSON/JSONL资产和请求哈希，列出pending_tools、pending_attempts及requests_without_response；请求终止失败可以没有response，不把它计作成功。缺usage成本仍未知。资产不完整/工具或尝试悬空会阻止正常成功状态。

## 使用

```text
python scripts/review_episode_trace.py <episode>/trace
```

该工具不调用模型、仿真或执行cell。HTML转义模型文本与代码，显示真实输入图片和反馈。point/depth数组可通过来源资产和NumPy读取，报告不会为可视化伪造不存在的几何。

针对性测试覆盖请求重建/去重/损坏、重试/无usage、嵌套模型调用、完整说明和代码、部分副作用、日志故障前阻断、未发送/悬空工具、历史帧淘汰后保存及读取、HTML转义、局部候选对照。测试日志和实际云端实验分别保存；fixture不等于真实VLM定位通过。

原始SAM候选池、分数、派生布尔掩码和bind_target内部实际使用的点云另存为trace/perception与trace/geometry资产，并通过sam_batch_key/region_id和事件关联。不能只保存掩码叠加PNG冒充原始掩码。临时文件位于trace根目录，避免Windows深路径导致原子写入失败；未完成临时写入、未结束round和episode关闭状态均列入审计。
枚举与dataclass按现有HTTP journal的公开编码方式保存。工具回调已完成但结果写入失败，会记录failure_phase=record_result并触发完整性失败，不能把它当作未执行再重放。旧03枚举错误及其动作回执原样保留，不修改为成功。
记录故障是episode内不可自动解除的状态：禁止后续推理和工具执行；工具返回前flush观测归档，普通回调拒绝也先保存已发生的观测。普通证据/参数拒绝不被误判成存储故障。出现evidence_trace_incomplete或明确evidence_trace_unavailable时停止当前cohort，不启动下一episode；原始部分动作和错误保留。新机制有HTTP枚举、不可序列化结果后禁止重放/推理、普通回调失败可恢复等测试。
预算回退进一步将旧的、非活动且非最新反馈缩成可查询执行账本，保留cell_id、ok、错误/来源、实际cell_commit与动作ID；去除旧的重复进度/未完成条件快照。最新完整反馈、当前相机、活动区域及实际动作提交不变。projection记录每轮省略字段及world.execution入口。04抽屉真实回放30611→28017估算token，全部保留图像与最新完整反馈逐项一致；不改0.38系数。
