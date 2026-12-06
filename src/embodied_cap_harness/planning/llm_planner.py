"""LLM 规划层：控制流图(CFG)为中间数据结构，图到 code policy 确定性编译。

约束：LLM 只输出 CFG JSON，不直接编写执行代码；编译器模板展开，
生成可执行 policy.py。模型 qwen3.8-flash（关闭思考模式）。
密钥从环境变量 DASHSCOPE_API_KEY 读取。
"""
from __future__ import annotations

import base64
import json
import math
import os
import re

import requests

from embodied_cap_harness.contracts.types import Lifecycle

MODEL = "qwen3.8-flash"
API = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"

PRIMITIVE_DOC = """
- move_candidate: {"candidate_id":"当前候选ID","mode":"approach"或"engage"}。默认 approach。
  先 approach 到达候选点，之后才可用同一 ID 的 engage 尝试低速接触并确认接触位置。
  另有 lift、push、pull 三种短程接触运动模式。lift 必须先通过 contact；push、pull 必须先通过 engage。
  拉动和抬升要求双指接触。各模式会在接触消失时退出。
- reobserve: {"candidate_id": "当前候选ID"}。最多推进6步尝试重新观测同一表面点。
- observe_path: {"candidate_id":"可执行候选ID","path_id":"未知路径ID"}。
  移动到候选观察位姿，复查同一未知路径，实测未知减少才成功。
- set_gripper: {"closed": true 或 false}。只改变夹爪开度。
- verify_effect: {"kind": "contact"|"follow"|"release"|"drawer_motion"}。查询已发生的交互效果。
- check_success: {}。查询 RoboCasa 任务终态。
每个节点可写 on_fail: {"then":"replan"或"abort","by_reason":{"原因码":"之后的节点ID"}}。
失败码包括 part_occluded、corridor_unknown、corridor_occupied、ik_unconfirmed、
translation_no_progress、contact_unconfirmed、object_not_following、task_not_completed。
"""
PLAN_PROMPT = """为机器人生成有界控制流图。你负责根据图像选择目标、选择候选和安排恢复。
底层负责运动几何与闭环。移动节点只能引用当前快照提供的候选 ID。
可只输出当前证据支持的阶段。例：有物体候选、没有柜内候选时，只规划接近和接触验证，
然后用 check_success 交回当前结果，不拼凑剩余放置步骤。
候选 ID 只能从候选目录复制，以 p 开头的编号才是移动候选，slot 编号不能作为移动输入。
若可靠候选不可用，在图中用 check_success 返回当前可验证结果。
part_occluded 时可跳到 reobserve，再尝试一次同一候选；若仍不可见则重新规划。
路径占据时换候选。路径未知可尝试 observe_path；只有观测增益才能继续，请勿原样重试。
需要接触的操作先 approach 再 engage，接触失败走重新观测或重新规划。
夹爪闭合只证明开度，持物需要接触和随动验证。抽屉成功需要实际位移与任务终态。
上一轮动作可能已经改变世界，基于当前状态继续。所有跳转只能向后。包含 1 至 24 个节点，当前阶段优先控制在 8 个节点以内。
根对象必须是 {{"nodes": [...]}}（用 JSON 对象包住数组）。
无需跳转时省略 on_success，末节点不要写 on_success。
on_fail.then 只能是 replan 或 abort；节点名只能放在 by_reason。
by_reason 只列你确实有不同处理的原因。
若恢复以后要再试一次同样动作，把动作复制成后面的新节点，禁止跳回已执行的节点。

{primitive_doc}
当前快照与已检查候选：
{world}
任务：{task}
上轮反馈：{failure}

输出严格 JSON，例：
{{"nodes":[{{"id":"approach","op":"move_candidate","args":{{"candidate_id":"当前已列出的ID"}},
"on_success":"verify","on_fail":{{"then":"replan","by_reason":{{"part_occluded":"look"}}}}}},
{{"id":"look","op":"reobserve","args":{{"candidate_id":"同一已列出的ID"}}}},
{{"id":"again","op":"move_candidate","args":{{"candidate_id":"同一已列出的ID"}}}},
{{"id":"verify","op":"check_success","args":{{}}}}]}}
"""


# Override the archived, mixed-action prompt with the orthogonal primitive API.
PRIMITIVE_DOC = """
Available atomic robot primitives:
- move_arm: {"candidate_id":"listed candidate"} or {"position":[x,y,z]} or
  {"delta":[dx,dy,dz]}. It controls only end-effector translation. Its internal
  visual-servo loop re-senses, checks target freshness, reachability, invariants
  and the 3-D route, replans locally, executes one short command, then re-senses.
- set_eef_orientation: {"candidate_id":"listed candidate"} (preferred) or
  {"quaternion":[x,y,z,w]}. It controls orientation only. Candidate mode derives
  a contact frame from the perceived local surface geometry.
- set_gripper: {"closed":true|false}. It controls aperture only and does not
  claim that an object was grasped.
- move_base: {"target_pose":[world_x,world_y,yaw]}. It controls the planar base.
- move_torso: {"target_position":number}. It controls the torso joint only.
- compliant_contact: {"candidate_id":"listed candidate","intent":"engage"|"push"|"pull",
  optional "distance":meters, optional "max_force":newtons}. It is the
  force-limited contact-mode alternative to move_arm and never runs concurrently
  with free-space translation.
- reobserve, observe_path, verify_effect and check_success are sensing or
  verification operations, not motion primitives.
The LLM composes primitives and revises task nodes. It never performs local
servo decisions, collision recovery or repeated path polling.
"""

PLAN_PROMPT = """Generate a bounded code-policy IR for the robot task.
Use current images and records to select task logic and a listed candidate.
The low-level primitives own continuous sensing, constraints, motion planning,
short-step execution and termination. Do not imitate that loop in the policy.
Use only candidate/path IDs in the current catalog. Branch only forward.
Return strict JSON {"nodes":[...]}. Each node has id, op, args and optional
on_success/on_fail. Gripper closure is not grasp proof; use verify_effect.
For contact, first move_arm to a contact_aligned candidate, then call
set_eef_orientation with the same candidate_id at the reached pre-contact
position, and only then call compliant_contact. The engage node must use a
candidate whose engage_ready and contact_aligned fields are both true.
Re-observe when evidence is insufficient.
{primitive_doc}
Current world and checked candidates:
{world}
Task: {task}
Previous feedback: {failure}
"""


def world_summary(snapshot, max_slots=20) -> str:
    if hasattr(snapshot,'entities'):
        entities=sorted(snapshot.entities.values(),key=lambda e:(e.status=='removed',-e.last_seen_step))[:max_slots]
        return json.dumps(dict(world_revision=snapshot.version,
            evidence_contract=dict(history_is_not_current_permission=True,
                revalidate_target_geometry_and_remaining_motion=True,
                missing_candidates_do_not_prove_obstruction=True),
            entities=[dict(entity_id=e.entity_id,label=e.label,status=e.status,visibility=e.visibility,
                position=e.position,size=e.size,uncertainty=e.uncertainty,support_ids=e.support_ids[-3:]) for e in entities],
            parts=[dict(part_id=p.part_id,parent_id=p.parent_id,position=p.position,status=p.status,
                support_ids=p.support_ids[-3:]) for p in snapshot.parts.values()],
            geometry=dict(surfaces=len(snapshot.surfaces),coverage_keyframes=len(snapshot.keyframes)),
            recent_interactions=[dict(operation=a.operation,status=a.status,reason=a.reason,
                support_ids=a.support_ids,step=a.step,applicability='historical_event') for a in snapshot.interactions[-6:]],
            recent_changes=[dict(reason=c.reason,entity_id=c.entity_id,step=c.step) for c in snapshot.changes[-10:]]),ensure_ascii=False)
    lines = []
    slots = sorted((s for s in snapshot.slots.values() if s.lifecycle == Lifecycle.ACTIVE
                    and snapshot.step - s.last_seen_step <= 6),
                   key=lambda s: -s.n_points)[:max_slots]
    for s in slots:
        p = s.pose.position
        lines.append(
            f"slot {s.slot_id}: label={s.label} state={s.lifecycle.value} "
            f"pos=[{p[0]:.3f},{p[1]:.3f},{p[2]:.3f}] "
            f"size=[{s.size[0]:.2f},{s.size[1]:.2f},{s.size[2]:.2f}] "
            f"points={s.n_points}")
    return "\n".join(lines) if lines else "(空世界记录)"


def call_planner(task: str, world: str, failure: str = "",
                 model: str = MODEL, max_retries: int = 2, on_attempt=None, images=(), candidate_ids=None, path_ids=()) -> dict:
    prompt = PLAN_PROMPT.format(
        primitive_doc=PRIMITIVE_DOC, world=world, task=task,
        failure=f"上一轮失败信息：{failure}\n请修正规划。" if failure else "")
    from embodied_cap_harness.planning.planner_prompts import CONTEXT
    prompt=CONTEXT.substitute(feedback=failure)+'\n'+prompt
    key = os.environ["DASHSCOPE_API_KEY"].strip()
    last_err = None
    for attempt in range(1, max_retries + 2):
        p = prompt if last_err is None else (
            prompt + f"\n\nPrevious response failed validation: {last_err}\nReturn the full corrected JSON.")
        record = {"attempt": attempt, "model": model, "prompt": p, "image_count": len(images)}
        content = p
        if images:
            content = [{"type": "image_url", "image_url":
                        {"url": "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")}}
                       for image in images] + [{"type": "text", "text": p}]
        try:
            r = requests.post(API, headers={"Authorization": f"Bearer {key}"},
                              json={"model": model,
                                    "messages": [{"role": "user", "content": content}],
                                    "enable_thinking": False,
                                    "response_format": {"type": "json_object"},
                                    "max_tokens": 2800}, timeout=(10, 65))
            record["http_status"] = r.status_code
            if r.status_code != 200:
                raise ValueError(f"HTTP {r.status_code}")
            response = r.json()
            record["usage"] = response.get("usage")
            record["response"] = response["choices"][0]["message"]["content"]
            cfg = parse_cfg(record["response"])
            if candidate_ids is not None:
                validate_session(cfg, candidate_ids, path_ids)
            record["accepted"] = True
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as error:
            last_err = str(error).replace(key, "[redacted]")[:400] if key else "missing API key"
            record.update(accepted=False, error=last_err)
        if on_attempt is not None:
            on_attempt(record)
        if record["accepted"]:
            return cfg
    raise RuntimeError(f"planner failed: {last_err}")


def parse_cfg(text: str) -> dict:
    text = re.sub(r"^```(json)?|```$", "", text.strip(), flags=re.M).strip()
    cfg = json.loads(text)
    if isinstance(cfg, list):
        cfg = {"nodes": cfg}
    validate_cfg(cfg)
    return cfg


ARGUMENTS = {
    "move_arm": {"candidate_id", "position", "delta"},
    "set_eef_orientation": {"quaternion", "candidate_id"},
    "set_gripper": {"closed"},
    "move_base": {"target_pose"},
    "move_torso": {"target_position"},
    "compliant_contact": {"candidate_id", "intent", "distance", "max_force"},
    "reobserve": {"candidate_id"},
    "observe_path": {"path_id"},
    "verify_effect": {"kind"},
    "check_success": set(),
}


def validate_session(cfg, candidate_ids, path_ids=()):
    allowed = set(ARGUMENTS)
    for node in cfg["nodes"]:
        if node["op"] not in allowed:
            raise ValueError(f'{node["id"]}: unknown primitive')
        if node["op"] in {"reobserve", "compliant_contact"} and node["args"]["candidate_id"] not in candidate_ids:
            raise ValueError(f'{node["id"]}: choose a listed candidate ID from {sorted(candidate_ids)}')
        if node["op"] == "move_arm" and "candidate_id" in node["args"] and node["args"]["candidate_id"] not in candidate_ids:
            raise ValueError(f'{node["id"]}: choose a listed candidate ID from {sorted(candidate_ids)}')
        if node["op"] == "set_eef_orientation" and "candidate_id" in node["args"] and node["args"]["candidate_id"] not in candidate_ids:
            raise ValueError(f'{node["id"]}: choose a listed candidate ID from {sorted(candidate_ids)}')
        if node["op"] == "observe_path" and node["args"]["path_id"] not in path_ids:
            raise ValueError(f'{node["id"]}: path ID is absent from the current catalog')


def finite_number(value):
    return type(value) in (int, float) and abs(value) <= 100 and math.isfinite(value)


def validate_cfg(cfg: dict):
    nodes = cfg.get("nodes") if isinstance(cfg, dict) else None
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= 24:
        raise ValueError("nodes must contain 1 to 24 objects")
    ids, defined = set(), set()
    targets = {node.get("id"): i for i, node in enumerate(nodes)
               if isinstance(node, dict) and isinstance(node.get("id"), str)}
    incoming = {0: [set()]}
    for i, node in enumerate(nodes):
        paths = incoming.get(i, [])
        defined = set.intersection(*paths) if paths else set()
        if not isinstance(node, dict):
            raise ValueError("each node must be an object")
        uid, op, args = node.get("id"), node.get("op"), node.get("args")
        if not isinstance(uid, str) or not uid or uid in ids or uid in ("replan", "abort"):
            raise ValueError("node ids must be unique nonempty strings")
        ids.add(uid)
        if not isinstance(op, str) or op not in ARGUMENTS:
            raise ValueError(f"{uid}: unknown primitive {op!r}")
        if not isinstance(args, dict) or args.keys() - ARGUMENTS[op]:
            raise ValueError(f"{uid}: {op} accepts only {sorted(ARGUMENTS[op])}")
        on_fail = node.get("on_fail", {})
        if not isinstance(on_fail, dict) or on_fail.keys() - {"then", "retry", "by_reason"}:
            raise ValueError(f"{uid}: invalid on_fail")
        by_reason = on_fail.get("by_reason", {})
        if not isinstance(by_reason, dict) or not all(isinstance(k, str) and k for k in by_reason):
            raise ValueError(f"{uid}: by_reason must map reason codes to later node IDs")
        success_target = node.get("on_success")
        branch_targets = [target for target in by_reason.values() if target not in ("replan", "abort")]
        for target in [*branch_targets, *([success_target] if success_target is not None else [])]:
            if not isinstance(target, str) or targets.get(target, -1) <= i:
                raise ValueError(f"{uid}: branch {target!r} must name a later node; copy a repeated action into a new node")
        for target in branch_targets:
            incoming.setdefault(targets[target], []).append(defined.copy())
        retry = on_fail.get("retry", 0)
        if type(retry) is not int or not 0 <= retry <= 2 or on_fail.get("then", "replan") not in ("replan", "abort"):
            raise ValueError(f"{uid}: use retry 0 to 2 and then replan or abort")
        if op == "move_arm":
            if len(args) != 1 or not (set(args) & {"candidate_id", "position", "delta"}):
                raise ValueError(f"{uid}: provide exactly one candidate_id, position or delta")
            if "candidate_id" in args:
                if not isinstance(args["candidate_id"], str) or not args["candidate_id"]:
                    raise ValueError(f"{uid}: candidate_id must be nonempty")
                vector = None
            else:
                vector = args.get("position", args.get("delta"))
            if vector is not None and (
                    not isinstance(vector, list) or len(vector) != 3 or
                    not all(map(finite_number, vector))):
                raise ValueError(f"{uid}: provide three finite coordinates")
        if op == "set_eef_orientation":
            if set(args) == {"candidate_id"}:
                if not isinstance(args["candidate_id"], str) or not args["candidate_id"]:
                    raise ValueError(f"{uid}: provide a candidate ID")
            else:
                vector = args.get("quaternion")
                if set(args) != {"quaternion"} or not isinstance(vector, list) or len(vector) != 4 or not all(map(finite_number, vector)):
                    raise ValueError(f"{uid}: provide a candidate ID or xyzw quaternion")
        if op == "move_base":
            vector = args.get("target_pose")
            if set(args) != {"target_pose"} or not isinstance(vector, list) or len(vector) != 3 or not all(map(finite_number, vector)):
                raise ValueError(f"{uid}: provide world x, y and yaw")
        if op == "move_torso" and (
                set(args) != {"target_position"} or not finite_number(args["target_position"])):
            raise ValueError(f"{uid}: provide one finite torso position")
        if op == "compliant_contact":
            if not isinstance(args.get("candidate_id"), str) or args.get("intent", "engage") not in ("engage", "push", "pull"):
                raise ValueError(f"{uid}: invalid contact reference or intent")
            if "distance" in args and not finite_number(args["distance"]):
                raise ValueError(f"{uid}: invalid contact distance")
            if "max_force" in args and not finite_number(args["max_force"]):
                raise ValueError(f"{uid}: invalid force limit")
        if op == "set_gripper" and (set(args) != {"closed"} or type(args["closed"]) is not bool):
            raise ValueError(f"{uid}: closed must be a boolean")
        if op == "reobserve" and (
                not isinstance(args.get("candidate_id"), str) or not args["candidate_id"]):
            raise ValueError(f"{uid}: provide one candidate ID")
        if op == "observe_path" and (set(args) not in ({"path_id"}, {"candidate_id", "path_id"})
                                     or not all(isinstance(value, str) for value in args.values())):
            raise ValueError(f"{uid}: provide an unknown path ID; candidate_id is optional legacy input")
        if op == "verify_effect" and args.get("kind") not in ("contact", "follow", "release", "drawer_motion"):
            raise ValueError(f"{uid}: provide an observable effect kind")
        successor = targets[success_target] if success_target is not None else i + 1
        incoming.setdefault(successor, []).append(defined.copy())


def compile_policy(cfg: dict) -> str:
    validate_cfg(cfg)
    nodes = cfg["nodes"]
    targets = {node["id"]: i for i, node in enumerate(nodes)}
    lines = ['"""Deterministically compiled from the LLM CFG."""',
             "def run(api):", "    slots = {}", "    pc = 0", "    local_recoveries = 0", "    recovering = False",
             "    no_retry = {'corridor_occupied', 'corridor_unknown', 'translation_budget_exceeded', "
             "'slot_not_found', 'slot_stale', 'target_shifted', 'ambiguous_slot_label', 'part_occluded', 'engage_precondition'}",
             f"    while pc < {len(nodes)}:"]
    for i, node in enumerate(nodes):
        uid, op, args = node["id"], node["op"], node["args"]
        on_fail = node.get("on_fail", {})
        retry, then = on_fail.get("retry", 0), on_fail.get("then", "replan")
        reasons = on_fail.get("by_reason", {})
        by_reason = {reason: targets[target] for reason, target in reasons.items() if target in targets}
        terminal = {reason: target for reason, target in reasons.items() if target in ("replan", "abort")}
        successor = targets.get(node.get("on_success"), i + 1)
        call = _emit_call(op, args)
        lines += [
            f"        if pc == {i}:",
            f"            for attempt in range(1, {retry + 2}):",
            f"                result = api.invoke({uid!r}, {op!r}, {args!r}, attempt, lambda: {call})",
            "                if result.ok:",
            "                    break",
            "                if result.reason in no_retry:",
            "                    break",
            "            if not result.ok:",
        ]
        if by_reason:
            lines += [f"                next_node = {by_reason!r}.get(result.reason)",
                      "                if next_node is not None:",
                      "                    recovering = True",
                      "                    pc = next_node",
                      "                    continue"]
        lines.append(f"                return {{'status': {terminal!r}.get(result.reason, {then!r}), 'reason': {f'{uid} {op}: '!r} + result.reason, 'local_recoveries': local_recoveries}}")
        lines += ["            if recovering:",
                  "                local_recoveries += 1",
                  "                recovering = False",
                  f"            pc = {successor}", "            continue"]
    lines.append("    return {'status': 'done', 'reason': '', 'local_recoveries': local_recoveries}")
    return "\n".join(lines) + "\n"


def _emit_call(op, args):
    return f"api.{op}(**{args!r})"
