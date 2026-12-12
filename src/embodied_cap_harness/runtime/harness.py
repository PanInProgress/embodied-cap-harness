"""Harness：感知-原语-LLM 三层闭环执行与记录。

每轮（LLM 规划节点）记录：
  round_XXX/plan.json        控制流图（LLM 产出）
  round_XXX/policy.py        确定性编译的 code policy
  round_XXX/execution.jsonl  每个原语的统一返回结构（含世界差分）
  round_XXX/summary.json     本轮结果、失败原因、成功判定
  round_XXX/world_before.json / world_after.json
  round_XXX/video.mp4        本轮执行全程相机视频（三路拼接）
run.json                     任务、配置、轮次索引、最终成功判定
"""
from __future__ import annotations

import dataclasses
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import imageio
import numpy as np

from embodied_cap_harness.planning.llm_planner import MODEL, PLAN_PROMPT, PRIMITIVE_DOC, call_planner, compile_policy, parse_cfg, world_summary
from embodied_cap_harness.world.world_model import WorldService
from embodied_cap_harness.planning.node_planner import plan_node
from embodied_cap_harness.planning.task_graph import TaskGraph
from embodied_cap_harness.motion.reachability import can_reach
from embodied_cap_harness.motion.primitives import (FailureLayer, PrimitiveContext, PrimitiveResult)
from embodied_cap_harness.contracts.types import Lifecycle, VerdictState
from embodied_cap_harness.contracts.contracts import ProposalAssessment, ObservationNeed
from embodied_cap_harness.perception.camera import calibrated_world_to_pixel
from embodied_cap_harness.runtime.context_search import ContextSearch

CAMERAS = ["robot0_agentview_left", "robot0_agentview_right",
           "robot0_eye_in_hand"]
FPS = 20
PERCEPT_CAM = "robot0_agentview_left"


def result_to_dict(r: PrimitiveResult) -> dict:
    d = dataclasses.asdict(r)
    d["state"] = r.state.value
    d["failure_layer"] = int(r.failure_layer)
    d["events_diff"] = [dataclasses.asdict(e) for e in r.events_diff]
    d['assessment'] = r.checks.get('execution_assessment',r.assessment)
    return d


class TargetResolution(dict):
    ok = property(lambda self: self.get('ok',self.get("status") in {"bound","localized"}))
    status = property(lambda self: self["status"])
    reason = property(lambda self: self.get("reason") or ("" if self.ok else self.status))
    part_id = property(lambda self: self.get("part_id"))
    observation_id = property(lambda self: self.get("observation_id"))
    target_ref = property(lambda self:self.get('target_ref'))
    request_id = property(lambda self:self.get('request_id'))


class HarnessApi(ContextSearch):
    """code policy 可调用的原语 API（世界记录查询 + 运动原语）。"""

    def search_state(self):
        return self.search_session.readout(self.active_node_id)

    def _search_progress(self):
        session = getattr(self, 'search_session', None)
        if session is None or getattr(self, 'active_node_type', None) not in {'locate', 'recover'}:
            return None
        p = session.progress
        s = p.node(self.active_node_id)
        goal = getattr(self, 'active_node_goal', '')
        if s.get('goal') != goal:
            s.update(goal=goal, query=None, last_result=None, pending_request_id=None)
        if not s['query']:
            record = getattr(self.world, 'target_measurements', {}).get(getattr(self, 'recovery_reference', None))
            if record:
                p.set_query(self.active_node_id, record.get('query', ''))
        return p

    def _search_query(self, query, parent_id=None):
        p = self._search_progress()
        if p:
            p.set_query(self.active_node_id, query, parent_id)

    def _search_result(self, query, observation_id, camera_id, result):
        if not isinstance(query, str):
            return
        p = self._search_progress()
        if p:
            frame = next((f for f in self.world.snapshot().current if f.observation_id == observation_id), None)
            p.outcome(self.active_node_id, query, observation_id, camera_id,
                      frame.step if frame else None, result, current=frame is not None)

    def _legacy_advance_search(self, outcome):
        """Finish the current-view recognition obligation before another planner turn."""
        p = self._search_progress()
        if p is None or outcome.get('status') == 'abort':
            return outcome
        s = p.node(self.active_node_id)
        # A changed view must return to contextual decision making. Never infer
        # automatically with an old query or a preselected camera here.
        last = s['last_result'] or {}
        ref = last.get('target_ref')
        current_target = self.target_state(ref) if ref else {}
        if current_target.get('status') == 'localized' and current_target.get('interaction_ready') is True:
            s['phase'] = 'ready'
            return dict(status='done', reason_code='target_localized',
                reason='Current identity and geometry validated by existing target contracts.',
                outputs={'target_ref': ref}, evidence_ids=[], search_progress=p.readout(self.active_node_id))
        p.finish_policy(self.active_node_id)
        if s['exhausted']:
            return dict(status='blocked', reason_code='search_session_budget_exhausted',
                reason='Persistent search-node budget exhausted; no new motion authorized.',
                outputs={}, evidence_ids=[], search_progress=p.readout(self.active_node_id))
        if last.get('status') == 'backend_error':
            return dict(status='blocked', reason_code='search_backend_error', reason=last.get('reason', ''),
                outputs={}, evidence_ids=[], search_progress=p.readout(self.active_node_id))
        if s['required_after_step'] is not None:
            return dict(status='needs_planning', reason_code='search_recognition_required',
                reason=('Recognition is still pending; poll SAME request ' + s['pending_request_id']
                    if s['pending_request_id'] else
                    'Supply the exact target query and evaluate CURRENT evidence before another motion.'),
                outputs={}, evidence_ids=[], search_progress=p.readout(self.active_node_id))
        if outcome.get('reason_code') == 'search_views_ready' and last:
            outcome = dict(outcome, status='needs_planning', reason_code='search_view_evaluated',
                reason='Current view evaluated: ' + str(last.get('reason', last.get('status'))) +
                    '; missing evidence: ' + str(last.get('view_need') or last.get('visual_reason') or 'choose a discriminating viewpoint'))
        return dict(outcome, search_progress=p.readout(self.active_node_id))

    def capture_view(self,camera_id=PERCEPT_CAM,note=''):
        obs=self.ctx.observe_now(force=True)
        current=self.world.snapshot().current
        frame=next((f for f in current if f.camera_id==camera_id),None)
        if frame is None:return dict(ok=False,reason='unknown_camera')
        state=self.ctx.perception_frame(obs)
        result=self.search_session.capture(self.active_node_id,frame,state,note,
            self.camera_mounts.get(camera_id,{}))
        if getattr(self,'record_search_view',None) and result['ok']:
            entry=self.search_session.select(self.active_node_id,[result['observation_id']])[0]
            self.record_search_view(entry)
        return result

    def bind_grounded_part(self, observation, mask, *, parent_id=None):
        """Resolve a segmented target to an existing persistent part ID."""
        from embodied_cap_harness.perception.grounding_association import bind_part
        return bind_part(self.world, observation, mask, parent_id=parent_id)

    def _recognition_context(self,observation):
        context=getattr(self,'active_node_goal','')
        record=self.world.target_measurements.get(getattr(self,'recovery_reference',None))
        if record:
            uv,_,inside=observation.project([record['position']])
            if inside[0]:
                context+='; Reidentify the SAME prior part, whose previous 3-D position projects near pixel '+str(uv[0].tolist())
                context+=' in this view. This is only a spatial prior, NOT a proposed box or identity proof. Do not pick a different nearby knob; report not_found/ambiguous if this part is occluded.'
        return context

    def ground_part(self, observation, query, *, parent_id=None):
        """Run on-demand grounding outside the motion servo."""
        from embodied_cap_harness.perception.task_grounding import ground_task_target
        key=(query.strip().casefold(),observation.observation_id,parent_id)
        context=getattr(self,'target_contexts',{}).get(key,self._recognition_context(observation))
        return ground_task_target(self.world,observation,query,target_context=context)

    def _legacy_request_target(self,query,observation_id,parent_id=None):
        if not isinstance(query,str) or not 0<len(query.strip())<=120:raise ValueError('invalid_query')
        self._search_query(query, parent_id)
        current=self.world.snapshot().current
        if observation_id in {f.camera_id for f in current}:
            return TargetResolution(status='invalid_input',reason='camera_id_is_not_observation_id',
                next_action='Use api.observe().observations entries; pass entry.observation_id, not entry.camera_id.',
                observations=[dict(camera_id=f.camera_id,observation_id=f.observation_id) for f in current])
        frame=next((f for f in current if f.observation_id==observation_id),None)
        if frame is None:return TargetResolution(status='stale_evidence',reason='observation_not_current')
        key=(query.strip().casefold(),frame.observation_id,parent_id)
        if not hasattr(self,'target_contexts'):self.target_contexts={}
        self.target_contexts.setdefault(key,self._recognition_context(frame))
        if self.target_budget<=0 and key not in self.target_requests.keys:
            return TargetResolution(status='budget_exhausted',reason='policy_recognition_budget_exhausted')
        progress = self._search_progress()
        if progress and key not in self.target_requests.keys and not progress.charge(self.active_node_id, query, frame.observation_id, parent_id):
            return TargetResolution(status='budget_exhausted', reason='search_session_recognition_budget')
        rid=self.target_requests.submit(query,frame,parent_id)
        if rid not in self._budgeted_requests:
            self.target_budget-=1;self._budgeted_requests.add(rid)
        return TargetResolution(status='pending',ok=True,accepted=True,request_id=rid,observation_id=observation_id)

    def _legacy_target_result(self,request_id,timeout=0):
        if isinstance(request_id,dict):
            if not request_id.get('request_id'):return TargetResolution(request_id)
            request_id=request_id['request_id']
        result=self.target_requests.result(request_id,timeout)
        if result.get('target_ref'):
            from embodied_cap_harness.perception.target_measurements import resolve_measurement
            current=resolve_measurement(self.world,result['target_ref'])
            if current['status'] in {'stale_evidence','geometry_insufficient'}:
                result=dict(result,status=current['status'],reason=current['reason'],
                    uncertainty_m=current.get('uncertainty_m'),max_uncertainty_m=current.get('max_uncertainty_m'))
        result=TargetResolution(result)
        result.setdefault('request_id',request_id)
        result.setdefault('world_revision',self.world.snapshot().version)
        if result.status!='pending' and request_id not in self._logged_requests:
            self._logged_requests.add(request_id)
            self._search_result(result.get('query',''), result.get('observation_id'), result.get('camera_id'), result)
            self.search_history.append(dict(query=result.get('query',''),camera_id=result.get('camera_id'),
                outcome=result.status,reason=result.reason,observation_id=result.get('observation_id')))
            if hasattr(self,'record_target'):
                self.record_target(dict(query=result.get('query',''),camera_id=result.get('camera_id'),result=result))
            elif result.ok and hasattr(self,'record'):
                self.record(dict(node_id=request_id,op='resolve_target',args={},state='holds',result=result,failure_layer=0))
        return result

    def wait_target(self,request_id,timeout=30):return self.target_result(request_id,timeout)

    def target_state(self,target_ref):
        from embodied_cap_harness.perception.target_measurements import resolve_measurement
        return TargetResolution(resolve_measurement(self.world,target_ref))

    def execute_for_target(self,operation,target_ref,**kwargs):
        if getattr(self,'active_node_type',None)=='act':
            allowed={value for value in self.node_inputs().values() if isinstance(value,str) and value.startswith('target-')}
            if target_ref not in allowed:return self._perception_fail(operation,'target_ref_not_in_node_scope')
        previous=getattr(self,'recovery_reference',None)
        if previous and previous!=target_ref:
            from embodied_cap_harness.perception.target_measurements import target_continuity
            if not target_continuity(self.world,previous,target_ref)['valid']:
                return self._perception_fail(operation,'reidentified_target_geometry_mismatch')
        self.ctx.observe_now(force=True)
        from embodied_cap_harness.perception.target_measurements import promote_measurement,resolve_measurement
        current=resolve_measurement(self.world,target_ref)
        if not current.get('interaction_ready'):
            return self._perception_fail(operation,'task_identity_and_part_not_verified')
        if operation=='move_arm' and current.get('status')=='localized' and not current.get('normal_valid'):
            if kwargs:return self._perception_fail(operation,'target_ref_cannot_override_translation')
            direction=np.asarray(current['camera_position'])-np.asarray(current['position'])
            distance=np.linalg.norm(direction)
            if distance<.1:return self._perception_fail(operation,'insufficient_view_ray_standoff')
            offset=direction/distance*.10
            def target_check():
                state=resolve_measurement(self.world,target_ref)
                return '' if state['status']=='localized' else state.get('reason','target_requires_revalidation')
            def target_provider():return np.asarray(resolve_measurement(self.world,target_ref)['position'])+offset
            result=self._translate_checked(target_provider(),target_check,target_provider)
            result.checks['approach_geometry']='camera_ray_standoff;not_contact_orientation'
            return result
        result=promote_measurement(self.world,target_ref)
        if not result.get('part_id'):return self._perception_fail(operation,result.get('reason') or 'target_normal_or_identity_unconfirmed')
        part_id=result['part_id'];parent=self.world.snapshot().entities.get(self.world.snapshot().parts[part_id].parent_id)
        if self.active_target_refs.get(part_id)!=target_ref:self.last_approach=None
        self.active_target_refs[part_id]=target_ref
        self.bound_targets[part_id]=parent.identity_revision if parent else None
        return self.execute_for_part(operation,part_id,**kwargs)

    def verify_recovery(self,target_ref,condition='target_evidence'):
        from embodied_cap_harness.perception.target_measurements import resolve_measurement
        result=resolve_measurement(self.world,target_ref);ok=result['status']=='localized'
        if ok and not result.get('interaction_ready'):
            ok=False; result=dict(result,status='ambiguous',reason='task_identity_and_part_not_verified')
        if condition not in {'target_evidence','approach_path'}:raise ValueError('unknown recovery condition')
        previous=getattr(self,'recovery_reference',None)
        if ok and previous:
            from embodied_cap_harness.perception.target_measurements import target_continuity
            continuity=target_continuity(self.world,previous,target_ref)
            result=dict(result,continuity=continuity)
            if not continuity['valid']:
                ok=False;result.update(status='ambiguous',reason=continuity['reason'])
        if ok and condition=='approach_path':
            from embodied_cap_harness.perception.target_measurements import promote_measurement
            promoted=promote_measurement(self.world,target_ref)
            if not promoted.get('part_id'):ok=False
            else:
                part=self.world.resolve_part(promoted['part_id'])
                if part['verdict']!='supported':ok=False
                else:
                    self.refresh_target_candidates(part['part'])
                    ok=bool(self._part_approaches(promoted['part_id']))
            if not ok:result=dict(result,status='blocked',reason='approach_path_not_revalidated')
        if hasattr(self,'record'):
            self.record(dict(node_id='verify_recovery',op='verify_recovery',args={'condition':condition},state='holds' if ok else 'unknown',result=result,failure_layer=0))
        return TargetResolution(result)

    def _legacy_find_target(self, query, parent_id=None):
        """Read verified bindings only. No camera refresh, inference or motion."""
        if not isinstance(query,str) or not query.strip():
            return TargetResolution(status='invalid_query',reason='invalid_query')
        self._search_query(query, parent_id)
        name=query.strip().casefold().rstrip('.')
        from embodied_cap_harness.perception.target_measurements import resolve_measurement
        valid=[resolve_measurement(self.world,ref) for ref,r in self.world.target_measurements.items()
            if r['query'].strip().casefold().rstrip('.')==name and
            (parent_id is None or r['association'].get('entity_id')==parent_id)]
        valid=[r for r in valid if r['status']=='localized' and r.get('interaction_ready')]
        if valid:
            result=TargetResolution(valid[-1])
            if hasattr(self,'record'):self.record(dict(node_id='find_target',op='resolve_target',args={},state='holds',result=result,failure_layer=0))
            return result
        matches={}
        for (label,observation,owner),result in self.target_results.items():
            if label!=name or (parent_id is not None and owner!=parent_id) or result.get('status')!='bound':continue
            resolved=self.world.resolve_part(result['part_id'])
            if resolved['verdict']!='supported':continue
            part=resolved['part'];entity=self.world.snapshot().entities.get(part.parent_id)
            identity=entity.identity_revision if entity is not None else None
            if identity!=result.get('identity_revision'):continue
            matches[part.part_id]=dict(result,world_revision=self.world.snapshot().version)
        if len(matches)==1:return TargetResolution(next(iter(matches.values())))
        return TargetResolution(status='ambiguous' if matches else 'not_found',
            reason='multiple_valid_bindings' if matches else 'no_valid_record',
            candidate_ids=sorted(matches),source='world_record',inference_performed=False)

    def _legacy_resolve_target(self, query, camera_id="robot0_eye_in_hand", parent_id=None,
                       fallback_box=None, observation_id=None):
        result = TargetResolution(self._resolve_target(
            query, camera_id, parent_id, fallback_box, observation_id))
        if isinstance(query, str):
            self._search_query(query, parent_id)
        snapshot = self.world.snapshot()
        result.setdefault("world_revision", snapshot.version)
        camera_id = result.get('camera_id', camera_id)
        result["observations"] = [
            dict(camera_id=frame.camera_id, observation_id=frame.observation_id, step=frame.step)
            for frame in snapshot.current if frame.camera_id == camera_id]
        result["search_can_continue"] = (
            result.status in {"not_found", "ambiguous", "geometry_insufficient"}
            and self.target_budget > 0)
        result['outcome']='found' if result.ok else {
            'not_found':'not_found_in_view','backend_unavailable':'backend_error',
            'stale_evidence':'stale_evidence'}.get(result.status,result.status)
        result['next_action']=('use_part_reference' if result.ok else
            'repair_backend_or_replan' if result['outcome']=='backend_error' else
            'supply_current_observation_id' if result.status=='stale_evidence' else
            'obtain_new_view' if result['search_can_continue'] else 'replan')
        selected = next((f for f in snapshot.current if f.camera_id == camera_id), None)
        self._search_result(query, result.get('observation_id') or observation_id or (selected.observation_id if selected else None), camera_id, result)
        self.search_history.append(dict(query=query,camera_id=camera_id,
            observation_ids=[x['observation_id'] for x in result['observations']],
            outcome=result['outcome'],reason=result.reason,world_revision=snapshot.version))
        if hasattr(self, "record_target"):
            self.record_target(dict(query=query, camera_id=camera_id, result=result))
        return result

    def _resolve_target(self, query, camera_id, parent_id, fallback_box, observation_id):
        """Resolve one part description and offer checked candidates for that part."""
        if not isinstance(query, str) or not 0 < len(query.strip()) <= 120 or "." in query.strip().rstrip("."):
            return {"status": "invalid_input", "reason":"invalid_query"}
        self.ctx.observe_now(force=True)
        snapshot = self.world.snapshot()
        frame = next((item for item in snapshot.current if item.camera_id == camera_id), None)
        if frame is None:
            return {"status": "invalid_input", "reason":"observation_unavailable"}
        if observation_id is not None and observation_id!=frame.observation_id:
            return {'status':'stale_evidence','reason':'observation_not_current'}
        key = (query.strip().casefold().rstrip("."), frame.observation_id, parent_id)
        if fallback_box is not None:
            if observation_id != frame.observation_id or observation_id not in self.planner_observation_ids:
                return {'status':'stale_evidence','reason':'missing_or_unoffered_observation_id'}
            return {'status':'ambiguous','reason':'manual_box_requires_staged_object_and_part_verification'}
        if key not in self.target_results or fallback_box is not None:
            if self.target_budget <= 0:
                return {'status':'budget_exhausted','reason':'policy_recognition_budget_exhausted'}
            progress = self._search_progress()
            if progress and not progress.charge(self.active_node_id, query, frame.observation_id, parent_id):
                return {'status':'budget_exhausted','reason':'search_session_recognition_budget'}
            self.target_budget -= 1
            self.target_results[key] = self.ground_part(frame,query,parent_id=parent_id)
            while len(self.target_results)>128:self.target_results.pop(next(iter(self.target_results)))
        result = dict(self.target_results[key])
        if result.get('target_ref'):
            from embodied_cap_harness.perception.target_measurements import resolve_measurement
            validity=resolve_measurement(self.world,result['target_ref'])
            if validity['status']!='localized':return dict(result,status=validity['status'],reason=validity.get('reason','target_requires_revalidation'),
                uncertainty_m=validity.get('uncertainty_m'),max_uncertainty_m=validity.get('max_uncertainty_m'))
        if result["status"] == "bound":
            part = self.world.resolve_part(result["part_id"])
            if part["verdict"] != "supported" or self.world.snapshot().version != result["world_revision"]:
                return {"status": "stale_evidence"}
            self.bound_targets[result["part_id"]] = result.get("identity_revision")
        return result

    def execute_for_part(self, operation, part_id, **kwargs):
        """Keep temporary approach and observation plans inside the executor."""
        self.ctx.observe_now(force=True)
        resolved = self.world.resolve_part(part_id)
        if part_id not in self.bound_targets:
            return self._perception_fail(operation, "identity_invalid")
        if resolved["verdict"] != "supported":
            return self._perception_fail(operation, resolved["reason"])
        part = resolved["part"]
        parent = self.world.snapshot().entities.get(part.parent_id)
        identity = parent.identity_revision if parent is not None else None
        if identity != self.bound_targets[part_id]:
            return self._perception_fail(operation, "identity_invalid")
        if operation != "move_arm":
            arrived = self.last_approach
            if arrived is None or arrived[1]["part"].part_id != part_id:
                return self._perception_fail(operation, "target_approach_required")
            return getattr(self, operation)(candidate_id=arrived[0], **kwargs)
        self.refresh_target_candidates(part)
        prefix = f"u{part_id}_"
        choices = self._part_approaches(part_id)
        if not choices:
            path = next((key for key in self.unknown_paths if key.startswith(prefix)), None)
            if path is not None:
                recovery = self.observe_path(path_id=path)
                if not recovery.ok:
                    return recovery
                current = self.world.resolve_part(part_id)
                if current["verdict"] != "supported":
                    return self._perception_fail(operation, current["reason"])
                self.refresh_target_candidates(current["part"])
                choices = self._part_approaches(part_id)
        if not choices:
            result = self._perception_fail(operation, "target_approach_not_available")
            result.checks["proposal_assessments"] = getattr(self, "target_assessments", [])
            return result
        return self.move_arm(candidate_id=choices[0], **kwargs)

    def _part_approaches(self, part_id):
        return sorted(
            (key for key, entry in self.candidates.items() if entry["part"].part_id == part_id),
            key=lambda key: (not self.candidates[key]["contact_aligned"],
                             self.candidates[key]["distance_m"]),
        )

    def __init__(self, ctx: PrimitiveContext, world: WorldService):
        self.ctx = ctx
        self.world = world
        self.candidates = {}
        self.target_results = {}
        self.search_history = []
        from embodied_cap_harness.runtime.target_requests import TargetRequests
        def recognize(query, frame, parent):
            result = dict(self.ground_part(frame,query,parent_id=parent),query=query)
            result.setdefault('camera_id',frame.camera_id)
            result.setdefault('observation_id',frame.observation_id)
            return result
        self.target_requests=TargetRequests(recognize)
        self._budgeted_requests=set();self._logged_requests=set()
        self.bound_targets = {}
        self.active_target_refs={}
        self.recovery_references={}
        self.target_budget = 6
        self.planner_observation_ids = set()
        self.unknown_paths = {}
        self.last_approach = None
        self.initial_drawer = self._drawer_position()
        self.contact_anchor = None
        self.follow_confirmed = False
        self.engaged_candidate = None

    def invoke(self, node_id, op, args, attempt, action):
        progress = self._search_progress()
        if progress and op in {'move_arm', 'set_eef_orientation', 'move_base', 'move_torso'}:
            allowed, reason = (self.context_motion_allowed(op,args) if getattr(self,'context_search_enabled',False)
                               else progress.motion_allowed(self.active_node_id))
            if not allowed:
                # Keep rejected requests in the normal command/feedback audit path.
                action = lambda: PrimitiveResult(op, VerdictState.UNKNOWN, reason=reason,
                    failure_layer=FailureLayer.PERCEPTION if 'recognition_required' in reason else FailureLayer.PLANNING)
        # Preserve simulator thread affinity and the existing audit/validation path.
        if not hasattr(self, 'command_executor'):
            from embodied_cap_harness.runtime.command_executor import CommandExecutor
            from embodied_cap_harness.runtime.robot_client import RobotClient
            self.command_executor = CommandExecutor(
                episode_id=getattr(self, 'execution_episode_id', None),
                step_count=lambda: self.ctx.step_count,
                journal=getattr(self, 'execution_journal', None))
            self.robot_client = RobotClient(self.command_executor)
        command_id = uuid4().hex
        result = self.robot_client.call(op, dict(node_id=node_id, arguments=args, attempt=attempt),
            lambda: self._invoke_recorded(node_id, op, args, attempt, action, command_id),
            command_id=command_id)
        if progress and getattr(self,'context_search_enabled',False) and op in {'move_arm','set_eef_orientation','move_base','move_torso'}:
            progress.node(self.active_node_id)['observation_results'].append(dict(operation=op,arguments=args,
                ok=result.ok,reason=result.reason,steps=result.steps,step=self.ctx.step_count))
        return result

    def _invoke_recorded(self, node_id, op, args, attempt, action, command_id):
        start = self.ctx.step_count
        initial_place=self.world.current_place_id
        frame = self.frame_count()
        before = self.world.snapshot()
        eef_before = self.ctx.eef_pos(self.ctx.env._get_observations()).tolist()
        try:
            result = action()
        except BaseException as error:
            result = PrimitiveResult(op, VerdictState.UNKNOWN, reason=f"{type(error).__name__}: {error}")
            raise
        finally:
            from embodied_cap_harness.contracts.execution_contract import execution_assessment
            result.command_id = command_id
            result.episode_id = self.command_executor.episode_id
            available=[]
            candidate=self.candidates.get(args.get('candidate_id'))
            paths=[key for key,value in self.unknown_paths.items()
                   if key==args.get('path_id') or (candidate is not None and
                       value['slot_id']==candidate['slot_id'])]
            if paths and self.ctx.visibility_map is not None:available.append('observe_path')
            if candidate is not None:available.append('reobserve')
            result.checks['execution_assessment']=execution_assessment(
                result.ok,result.reason,result.failure_layer.name,available)
            result.checks['execution_assessment']['recovery_arguments']={
                name:({'path_ids':paths} if name=='observe_path' else {'candidate_id':args['candidate_id']})
                for name in result.checks['execution_assessment']['available_recoveries']}
            result.checks['effect_status']='operation_completed;task_requires_verifier' if result.ok else (
                'partial_effect_possible' if self.ctx.step_count>start else 'no_command_executed')
            self.world.record_interaction(node_id,op,args,result.state.value,result.reason,
                                          self.ctx.step_count-start)
            after = self.world.snapshot()
            if op=='move_base' and result.ok and initial_place and self.world.current_place_id:
                if initial_place!=self.world.current_place_id:
                    self.world.record_navigable(initial_place,self.world.current_place_id,
                        tuple(f.observation_id for f in after.current))
            result.steps = self.ctx.step_count - start
            result.world_before = before.version
            result.world_after = after.version
            observed = self.ctx.env._get_observations()
            state = self.ctx.perception_frame(observed)
            result.final_state = {
                key: value.tolist() if hasattr(value, "tolist") else value
                for key, value in state.items()}
            result.observation_ids = tuple(frame.observation_id for frame in after.current)
            result.observation_step = after.step
            result.partial_execution = not result.ok and result.steps > 0
            progress = self._search_progress()
            if progress and result.steps > 0 and op in {'move_arm', 'set_eef_orientation', 'move_base', 'move_torso'}:
                progress.moved(self.active_node_id, self.ctx.step_count)
            result.checks['actual_eef_displacement_m']=float(np.linalg.norm(
                self.ctx.eef_pos(observed)-np.asarray(eef_before)))
            result.checks['local_recovery_exhausted']=bool(not result.ok and
                any(token in result.reason for token in ('budget_exhausted','replan_budget','route_not_found')))
            if args.get('target_ref'):
                from embodied_cap_harness.perception.target_measurements import resolve_measurement
                validity=resolve_measurement(self.world,args['target_ref'])
                result.checks['target_reference']=dict(target_ref=args['target_ref'],
                    status=validity['status'],reason=validity.get('reason',''),world_revision=after.version)
            self.last_execution_feedback=dict(op=op,args=dict(args),ok=result.ok,reason=result.reason,
                target_reference=result.checks.get('target_reference'))
            result.events_diff = tuple(e for e in after.events if e.version > before.version)
            event = result_to_dict(result)
            from embodied_cap_harness.runtime.policy_budget import execution_links
            event.update(execution_links(), command_id=command_id, episode_id=self.command_executor.episode_id,
                         node_id=node_id, op=op, args=args, attempt=attempt,
                         steps_span=[start, self.ctx.step_count],
                         frames=[frame, self.frame_count()],
                         eef_before=eef_before, eef_after=self.ctx.eef_pos(self.ctx.env._get_observations()).tolist(),
                         gripper_closed=self.ctx.gripper_closed)
            self.record(event)
        return result

    def _candidate(self, candidate_id, check_path=True):
        candidate = self.candidates.get(candidate_id)
        if candidate is None:
            return None, None, "unknown_candidate"
        part = candidate["part"]
        dependency=candidate.get('dependency')
        if dependency is None:return candidate,part,'candidate_evidence_missing'
        validity=self.world.validate_dependency(dependency)
        resolved=self.world.resolve_part(part.part_id)
        if resolved['verdict']!='supported':return candidate,part,resolved['reason']
        if not validity['valid']:
            if 'identity_invalid' in validity['reasons']:return candidate,part,'identity_invalid'
            # Rebuild the target from the same part-relative offset; never
            # revive the previously checked path after geometry changes.
            anchor=np.asarray(candidate.get('bound_point',part.point))
            if np.linalg.norm(part.point-anchor)>.025:return candidate,part,'target_shifted'
            # A live reference check is not a new motion authorization.
            # Translation's servo checks its remaining route against the
            # latest world before commanding motion; arrival needs a valid
            # target, not a fictitious extra corridor through the robot.
            if not check_path:return candidate,part,''
            target=part.point+np.asarray(candidate['relative_offset'])
            start=self.ctx.eef_pos(self.ctx.env._get_observations())
            evidence=self.world.corridor(start,target)
            candidate['revalidation']=dict(dependency=validity,current_corridor=evidence)
            if evidence['state']!='clear':
                return candidate,part,'path_blocked' if evidence['state']=='blocked' else 'path_evidence_insufficient'
            candidate['position']=target
            points=np.array([start,target,part.point])
            candidate['dependency']=self.world.capture_dependency(part_ids=(part.part_id,),
                support_ids=evidence['support_ids'],
                region=(tuple(points.min(axis=0)-.03),tuple(points.max(axis=0)+.03)))
        return candidate, part, ""

    def move_arm(self, candidate_id=None, position=None, delta=None):
        """Resolve a geometric reference, then call the atomic translation servo."""
        target_check = None
        candidate = None
        target_provider = None
        if candidate_id is not None:
            candidate, part, reason = self._candidate(candidate_id)
            if reason:
                return self._perception_fail("move_arm", reason)
            position = np.asarray(candidate["position"], dtype=float)
            relative_offset = position - part.point.copy()
            bound_point = part.point.copy()
            target_provider = lambda: part.point.copy() + relative_offset
            def target_check():
                _, latest, reason = self._candidate(candidate_id,check_path=False)
                return reason if reason else (
                    "target_shifted" if np.linalg.norm(latest.point-bound_point) > .025 else "")
        elif delta is not None:
            position = self.ctx.eef_pos(
                self.ctx.env._get_observations()) + np.asarray(delta, dtype=float)
        result=self._translate_checked(position,target_check,target_provider)
        if candidate_id is not None:
            result.checks.update(candidate_id=candidate_id,
                                 part_observed_step=part.observed_step)
            if result.ok:
                self.last_approach = (candidate_id, candidate.copy())
        return result

    def _translate_checked(self,position,target_check=None,target_provider=None):
        """Both geometric-reference routes share the same checked dispatcher."""
        start=self.ctx.eef_pos(self.ctx.observe_now(force=True))
        if position is not None and np.linalg.norm(np.asarray(position)-start) > .40:
            from embodied_cap_harness.motion.preposition import execute_prefix
            fixed_target = np.asarray(position, float).copy()
            report = execute_prefix(self.ctx,
                target_provider or (lambda: fixed_target.copy()),
                target_check or (lambda: ''),
                goal_quaternion=self.ctx.eef_quat(self.ctx.env._get_observations()).copy())
            result = PrimitiveResult('move_arm',
                VerdictState.HOLDS if report['status']=='achieved' else VerdictState.INSUFFICIENT_EVIDENCE,
                residual=float(report.get('residual',np.linalg.norm(fixed_target-self.ctx.eef_pos(self.ctx.env._get_observations())))),
                reason=report['reason'],
                failure_layer=FailureLayer.NONE if report['status']=='achieved' else FailureLayer.PLANNING,
                checks={'preposition':report})
        else:
            result = self.ctx.move_arm(position, target_check=target_check,
                                       target_provider=target_provider)
        return result

    def set_eef_orientation(self, quaternion=None, candidate_id=None, delta_rotvec=None):
        if delta_rotvec is not None:
            if quaternion is not None or candidate_id is not None:
                return self._perception_fail("set_eef_orientation", "invalid_orientation_arguments")
            vector = np.asarray(delta_rotvec, dtype=float)
            if vector.shape != (3,) or not np.all(np.isfinite(vector)):
                return self._perception_fail("set_eef_orientation", "invalid_rotation_vector")
            from scipy.spatial.transform import Rotation
            observation = self.ctx.observe_now(force=True)
            current = Rotation.from_quat(self.ctx.eef_quat(observation))
            quaternion = (current * Rotation.from_rotvec(vector)).as_quat()
        target_check = None
        if candidate_id is not None:
            candidate, part, reason = self._candidate(candidate_id)
            if reason:
                return self._perception_fail("set_eef_orientation", reason)
            if part.normal is None:
                return self._perception_fail(
                    "set_eef_orientation", "surface_normal_unavailable")
            direction = -np.asarray(part.normal, dtype=float)
            direction /= max(np.linalg.norm(direction), 1e-9)
            # Panda grip SITE: X is the jaw closing axis; +Z points through
            # the finger tips. The legacy BODY -X convention is incompatible.
            import robosuite.utils.transform_utils as T
            current = T.quat2mat(
                self.ctx.eef_quat(self.ctx.env._get_observations()))
            z_axis = direction
            x_axis = current[:, 0] - np.dot(current[:, 0], z_axis) * z_axis
            if np.linalg.norm(x_axis) < 1e-5:
                reference = np.eye(3)[np.argmin(np.abs(z_axis))]
                x_axis = reference - np.dot(reference,z_axis)*z_axis
            x_axis /= np.linalg.norm(x_axis)
            y_axis = np.cross(z_axis, x_axis)
            y_axis /= np.linalg.norm(y_axis)
            z_axis = np.cross(x_axis, y_axis)
            quaternion = T.mat2quat(np.column_stack((x_axis, y_axis, z_axis)))
            def target_check():
                _, _, current_reason = self._candidate(candidate_id)
                return current_reason
        return self.ctx.set_eef_orientation(
            quaternion, target_check=target_check)

    def move_base(self, target_pose):
        return self.ctx.move_base(target_pose)

    def move_torso(self, target_position):
        return self.ctx.move_torso(target_position)

    def contact_status(self, candidate_id):
        obs = self.ctx.observe_now(force=True)
        candidate, part, reason = self._candidate(candidate_id)
        if candidate is None:
            return {'candidate_id':candidate_id,'reason':reason,'available':False}
        gap = float(np.linalg.norm(self.ctx.eef_pos(obs)-candidate['position']))
        left, right = self._finger_contacts()
        same_contact = self.engaged_candidate == candidate_id and bool(left | right)
        aligned = bool(candidate.get('contact_aligned',False))
        stage = 'contact_established' if same_contact else 'at_preapproach' if gap <= .025 else 'approach_required'
        return dict(candidate_id=candidate_id, available=not bool(reason),
                    reason=reason, stage=stage, distance_to_preapproach_m=gap,
                    preapproach_tolerance_m=.025, contact_aligned=aligned,
                    contact_confirmed=same_contact,
                    observed_step=part.observed_step,
                    world_version=self.world.snapshot().version,
                    required_next=('reobserve' if reason else 'select_contact_aligned_candidate'
                                   if not aligned else 'move_arm' if gap > .025 else
                                   'engage' if not same_contact else 'push_or_pull'))

    def _contact_refusal(self, candidate_id, reason):
        result = self._perception_fail('compliant_contact',reason)
        result.checks = dict(self.contact_status(candidate_id), executed=False,
                             failed_condition=reason)
        result.fallback = result.checks.get('required_next','reobserve')
        return result

    def compliant_contact(self, candidate_id, intent="engage",
                          distance=.055, max_force=25.0):
        """Resolve contact geometry; the context owns the force-limited loop."""
        import mujoco
        ctx = self.ctx
        env = ctx.env
        sim = env.sim
        if intent not in {'engage','push','pull'} or not isinstance(distance,(int,float)) or not 0 < distance <= .20:
            return PrimitiveResult('compliant_contact',VerdictState.VIOLATED,
                                   failure_layer=FailureLayer.PARAM,
                                   reason='invalid_contact_parameters',
                                   checks={'executed':False})
        candidate, part, reason = self._candidate(candidate_id)
        arrived = (self.last_approach is not None and
                   self.last_approach[0] == candidate_id and
                   candidate is not None and
                   np.linalg.norm(ctx.eef_pos(env._get_observations()) -
                                  candidate["position"]) <= .025)
        if reason and arrived:
            part, reason = candidate["part"], ""
        if reason:
            return self._perception_fail("compliant_contact", reason)
        obs = env._get_observations()
        start = ctx.eef_pos(obs)
        if intent == "engage":
            bound=candidate.get('geometry_snapshot')
            if bound is None or not bound['ready']:
                return self._contact_refusal(candidate_id,'contact_geometry_unverified')
            current_geometry=part.geometry_snapshot()
            point_change=float(np.linalg.norm(current_geometry['point']-bound['point']))
            normal_change=(float(np.degrees(np.arccos(np.clip(
                current_geometry['normal']@bound['normal'],-1,1))))
                if current_geometry['normal'] is not None else 180.)
            if not current_geometry['ready'] or point_change>.005 or normal_change>10:
                result=self._contact_refusal(candidate_id,'contact_geometry_version_stale')
                result.checks.update(bound_revision=bound['revision'],
                    current_revision=current_geometry['revision'],
                    point_change_m=point_change,normal_change_deg=normal_change)
                result.fallback='refresh_geometry_and_preposition'
                return result
            from embodied_cap_harness.motion.contact_contract import geometry
            from embodied_cap_harness.motion.reachability import _quat_to_matrix_xyzw
            evidence = geometry(start,part.point,part.normal,
                _quat_to_matrix_xyzw(ctx.eef_quat(obs))[:,2]) if part.normal is not None else {'ok':False,'reason':'surface_normal_unavailable'}
            if not evidence['ok']:
                result=self._contact_refusal(candidate_id,evidence['reason'])
                result.checks['geometry']=evidence
                result.checks['required_next']='refresh_geometry_and_preposition'
                result.fallback='refresh_geometry_and_preposition'
                return result
            if not candidate.get("contact_aligned", False):
                return self._contact_refusal(candidate_id, 'contact_geometry_unavailable')
            if np.linalg.norm(start - candidate["position"]) > .025:
                return self._contact_refusal(candidate_id, 'preapproach_not_reached')
            direction = (-np.asarray(part.normal, dtype=float)
                         if part.normal is not None
                         else part.point - start)
            direction /= max(np.linalg.norm(direction), 1e-9)
            length = np.linalg.norm(part.point - start)
            if not .025 <= length <= .20:
                return self._contact_refusal(candidate_id, 'surface_distance_out_of_range')
            target = part.point + .006 * direction
            stop_on_contact = True
        else:
            left, right = self._finger_contacts()
            if self.engaged_candidate != candidate_id or not (left | right):
                self.engaged_candidate = None
                return self._contact_refusal(candidate_id, 'contact_not_established')
            direction = part.point - candidate["position"]
            direction[2] = 0
            length = np.linalg.norm(direction)
            if length < .03:
                return self._perception_fail("compliant_contact",
                                             "interaction_axis_unconfirmed")
            direction /= length
            if intent == "pull":
                direction *= -1
            target = start + float(distance) * direction
            stop_on_contact = False
        fingers = {sim.model.geom_name2id(n) for key in ("left_finger","right_finger")
                   for n in env.robots[0].gripper["right"].important_geoms[key]}
        robot_geoms = {
            index for index, body in enumerate(sim.model.geom_bodyid)
            if (sim.model.body_id2name(int(body)) or "").startswith(
                ("robot0_", "gripper0_"))}
        contact_memory = {"expected": False}
        contact_start_step = ctx.step_count
        bound_point=part.point.copy()
        bound_normal=None if part.normal is None else part.normal.copy()
        def contact():
            best = None
            for i in range(sim.data.ncon):
                sample = sim.data.contact[i]
                pair = {int(sample.geom1), int(sample.geom2)}
                robot_side = pair & robot_geoms
                if not robot_side or pair <= robot_geoms:
                    continue
                if float(sample.dist) > .001:
                    continue
                if not (pair & fingers):
                    distance_to_tool = np.linalg.norm(
                        np.asarray(sample.pos) -
                        ctx.eef_pos(env._get_observations()))
                    if distance_to_tool <= .25:
                        return {"state": "unexpected", "force_n": 0.0,
                                "reason": "non_finger_robot_contact",
                                "distance_to_tool_m": float(distance_to_tool)}
                    continue
                other = next(iter(pair-fingers), -1)
                body = int(sim.model.geom_bodyid[other])
                name = sim.model.body_id2name(body) or ""
                if name.startswith(("robot0_", "gripper0_")):
                    continue
                force = np.zeros(6)
                mujoco.mj_contactForce(sim.model._model, sim.data._data, i, force)
                error = float(np.linalg.norm(np.asarray(sample.pos)-part.point))
                state = "expected" if error <= .04 else "unexpected"
                row = {"state": state, "anchor_error_m": error,
                       "force_n": float(force[0]), "body_id": body}
                if best is None or row["force_n"] > best["force_n"]:
                    best = row
            result = best or {"state": "none", "force_n": 0.0}
            contact_memory["expected"] = result["state"] == "expected"
            return result
        def require_part():
            # Once contact is measured, tactile/contact state is the stronger
            # observation and temporary visual occlusion is expected.
            if contact_memory["expected"]:
                return ""
            if np.linalg.norm(part.point-bound_point)>.015:
                return 'contact_surface_changed'
            if bound_normal is not None and part.normal is not None:
                if np.dot(bound_normal,part.normal)<np.cos(np.radians(15)):
                    return 'contact_normal_changed'
            if arrived and ctx.step_count - contact_start_step <= 30:
                return ""
            _, _, current_reason = self._candidate(candidate_id)
            return current_reason
        result = ctx.compliant_contact(
            target, direction, contact, target_check=require_part,
            max_force=max_force, stop_on_contact=stop_on_contact)
        result.checks.update(candidate_id=candidate_id, intent=intent)
        if result.ok:
            self.engaged_candidate = candidate_id
        return result

    def reobserve(self, candidate_id):
        candidate = self.candidates.get(candidate_id)
        if candidate is None:
            return self._perception_fail("reobserve", "unknown_candidate")
        for _ in range(6):
            self.ctx.step()
            part = candidate["part"]
            if part.visible and self.ctx.step_count - part.observed_step <= 1:
                return PrimitiveResult("reobserve", VerdictState.HOLDS,
                                       checks={"part_observed_step": part.observed_step})
        return self._perception_fail("reobserve", "part_occluded")

    def set_gripper(self, closed):
        return self.ctx.set_gripper(closed)

    def observe_path(self, path_id, candidate_id=None):
        target_path = self.unknown_paths.get(path_id)
        if target_path is None:
            return self._perception_fail("observe_path", "unknown_path")
        start, target = target_path["start"], target_path["target"]
        if self.ctx.visibility_map is not None:
            from embodied_cap_harness.motion.active_view import recover
            report=recover(self.ctx,self.ctx.visibility_map,start,target)
            return PrimitiveResult('observe_path',
                VerdictState.HOLDS if report['success'] else VerdictState.INSUFFICIENT_EVIDENCE,
                reason=report['reason'],failure_layer=FailureLayer.NONE if report['success'] else FailureLayer.PERCEPTION,
                checks=report)
        before = self.ctx.check_corridor(start, target, self.ctx.step_count)
        if before["state"] != "unknown":
            return self._perception_fail("observe_path", "view_not_needed")
        # Legacy fallback requires a checked movement proposal. Active-view
        # recovery above plans its own checked poses from the observation need.
        if candidate_id not in self.candidates:
            return self._perception_fail('observe_path', 'observation_planner_unavailable')
        motion = self.move_arm(candidate_id=candidate_id)
        if not motion.ok:
            return motion
        after = self.ctx.check_corridor(start, target, self.ctx.step_count)
        gain = before["unknown"] - after.get("unknown", before["unknown"])
        ok = gain > 0 and after["state"] != "blocked"
        return PrimitiveResult("observe_path", VerdictState.HOLDS if ok else VerdictState.INSUFFICIENT_EVIDENCE,
                               failure_layer=FailureLayer.NONE if ok else FailureLayer.PERCEPTION,
                               reason="" if ok else "view_no_gain",
                               checks={"before": before, "after": after, "unknown_gain": gain})

    def _drawer_position(self):
        drawer = getattr(self.ctx.env, "drawer", None)
        if drawer is None:
            return None
        sim = self.ctx.env.sim
        key = sim.model.get_joint_qpos_addr(f"{drawer.name}_slidejoint")
        return -float(sim.data.qpos[key])

    def _finger_contacts(self):
        env = self.ctx.env
        sim = env.sim
        grip = env.robots[0].gripper["right"].important_geoms
        fingers = [{sim.model.geom_name2id(n) for n in grip[key]} for key in ("left_finger", "right_finger")]
        measured = [set(), set()]
        for contact in sim.data.contact[:sim.data.ncon]:
            for i, finger in enumerate(fingers):
                a, b = int(contact.geom1), int(contact.geom2)
                other = b if a in finger else a if b in finger else -1
                if other < 0:
                    continue
                body = int(sim.model.geom_bodyid[other])
                body = int(sim.model.body_rootid[body])
                name = sim.model.body_id2name(body) or ""
                if body and not name.startswith(("robot0_", "gripper0_")):
                    measured[i].add(body)
        return measured

    def verify_effect(self, kind):
        if kind not in {'contact','follow','release','drawer_motion'}:
            return PrimitiveResult('verify_effect',VerdictState.VIOLATED,
                reason='unsupported_effect_kind',failure_layer=FailureLayer.PARAM)
        env = self.ctx.env
        contacts = self._finger_contacts()
        both = contacts[0] & contacts[1]
        position = self.ctx.eef_pos(env._get_observations())
        checks = {"source": "robocasa_simulation", "left_contacts": len(contacts[0]),
                  "right_contacts": len(contacts[1])}
        reason = ""
        if kind == "contact":
            if len(both) == 1:
                body = next(iter(both))
                self.contact_anchor = (body, env.sim.data.body_xpos[body].copy(), position.copy())
                self.follow_confirmed = False
            else:
                reason = "contact_unconfirmed"
        elif kind == "follow":
            reason = "object_not_following"
            if self.contact_anchor is not None:
                body, initial, initial_hand = self.contact_anchor
                displacement = env.sim.data.body_xpos[body] - initial
                hand = position - initial_hand
                checks.update(object_displacement_m=float(np.linalg.norm(displacement)),
                              hand_displacement_m=float(np.linalg.norm(hand)),
                              relative_error_m=float(np.linalg.norm(displacement-hand)))
                if body in both and checks["hand_displacement_m"] >= .025 and checks["relative_error_m"] <= .02:
                    self.follow_confirmed = True
                    reason = ""
        elif kind == "release":
            if (self.contact_anchor is None or not self.follow_confirmed or
                    self.contact_anchor[0] in (contacts[0] | contacts[1]) or not env._check_success()):
                reason = "release_not_verified"
        else:
            q = self._drawer_position()
            if q is None or self.initial_drawer is None:
                reason = "drawer_motion_unobserved"
            else:
                sign = -1 if getattr(env, "behavior", "") == "close" else 1
                delta = sign * (q - self.initial_drawer)
                checks["directional_travel_m"] = delta
                if delta < .025:
                    reason = "drawer_motion_unconfirmed"
        return PrimitiveResult("verify_effect", VerdictState.HOLDS if not reason else VerdictState.VIOLATED,
                               reason=reason, failure_layer=FailureLayer.PHYSICS if reason else FailureLayer.NONE,
                               checks=checks)

    def check_success(self):
        ok = bool(self.ctx.env._check_success())
        return PrimitiveResult(
            name="check_success",
            state=VerdictState.HOLDS if ok else VerdictState.VIOLATED,
            reason="" if ok else "task_not_completed",
            failure_layer=FailureLayer.NONE if ok else FailureLayer.PARAM,
            fallback="replan")

    def _perception_fail(self, name, reason):
        return PrimitiveResult(
            name=name, state=VerdictState.INSUFFICIENT_EVIDENCE,
            reason=reason, failure_layer=FailureLayer.PERCEPTION,
            fallback="choose_slot_id" if reason == "ambiguous_slot_label" else "reobserve")


class Harness:
    def __init__(self, task: str, instruction: str, seed: int = 3,
                 max_rounds: int = 3, img: int = 640, out_root="outputs/runs",
                 semantic_labeler=None, max_slots_semantic=6, planner="dashscope",
                 inject_synthetic_depth_noise=True, planner_vision=True, map_mode="multi", node_harness=True,
                 localization_only=False):
        import robocasa  # noqa: F401
        import robosuite
        self.task = task
        self.seed = seed
        self.planner = planner
        self.planner_vision = planner_vision
        self.map_mode = map_mode
        self.node_harness = node_harness
        self.localization_only = localization_only
        self.instruction = instruction
        self.max_rounds = max_rounds
        self.img = img
        self.image_height = 480 if img == 640 else img
        self.semantic_labeler = semantic_labeler  # fn(crop_png)->label|None
        self.max_slots_semantic = max_slots_semantic
        self.inject_synthetic_depth_noise = inject_synthetic_depth_noise
        self.env = robosuite.make(
            task, robots="PandaMobile",
            has_renderer=False, has_offscreen_renderer=True,
            use_camera_obs=True, camera_names=CAMERAS,
            camera_heights=self.image_height, camera_widths=img, camera_depths=True,
            control_freq=FPS, seed=seed)
        self.world = WorldService(archive_all=True)
        self.rng = {camera: np.random.default_rng(42 + index)
                    for index, camera in enumerate(CAMERAS)}
        self.run_dir = os.path.join(
            out_root, f"{task}_seed{seed}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid4().hex[:6]}")
        os.makedirs(self.run_dir, exist_ok=True)
        self.world.evidence_root=Path(self.run_dir)/'world'
        self.writer = None
        self.round_dir = None
        self.frame_count = 0
        self.label_pool = None
        self.label_jobs = {}
        self.label_budget = 0
        self.label_attempted = set()
        self.motion_evidence = None
        self.local_map = self.world  # execution compatibility view, one authority
        self.parts = {}
        self.next_part_id = 1
        self.robot_geom_ids = None

    # ---- 感知与视频回调 ----

    def _camera_mounts(self):
        model=self.env.sim.model
        result={}
        for camera in CAMERAS:
            body=int(model.cam_bodyid[model.camera_name2id(camera)])
            chain=[];joints=[]
            while body:
                chain.append(model.body_id2name(body) or str(body))
                start=int(model.body_jntadr[body]);count=int(model.body_jntnum[body])
                joints.extend(model.joint_id2name(i) for i in range(start,start+count))
                body=int(model.body_parentid[body])
            result[camera]=dict(ancestor_bodies=chain,ancestor_joints=joints,
                rule='Camera moves only with ancestors in this actual model chain. Wrist rotation does not turn a base-mounted camera.')
        return result

    @staticmethod
    def _camera_image(obs, key):
        from robosuite import macros
        array = obs[key]
        return array[::-1] if macros.IMAGE_CONVENTION == "opengl" else array

    def _fast_motion_check(self,obs,step,start,end):
        """Current RGB-D gate, without association or persistent surface fusion."""
        from dataclasses import replace
        from embodied_cap_harness.world.world_input import current_robot_frames
        from embodied_cap_harness.world.world_queries import corridor_samples
        frames=current_robot_frames(self.env,obs,step,
            CAMERAS if self.map_mode!='single' else [PERCEPT_CAM],self._camera_image)
        previous=self.world.snapshot()
        # Match the ordinary world query's support rules. Restricting this to
        # just the last frame discarded still-valid self-occluded support and
        # forced a costly fusion that returned the same answer each tick.
        # Age uncertainty, external occlusion and change invalidation are
        # enforced by query_points, rather than by a second ad-hoc memory rule.
        recent=previous.keyframes+previous.current
        snap=replace(previous,step=step,timestamp=float(self.env.sim.data.time),
            current=frames,keyframes=recent)
        result=self.world.query_points(corridor_samples(start,end),snap,allow_remembered=True)
        return dict(state='blocked' if result.verdict=='violated' else
            'unknown' if result.verdict=='insufficient' else 'clear',
            observation_step=step,support_ids=list(result.support_ids),
            source='current_rgbd+validated_world_support',persistent_fusion=False,
            conditions=list(result.conditions))

    def _segment(self, obs, step, force=False):
        if self.world.snapshot().step == step:
            return
        # Cached camera observables can precede the last physics integration.
        # Forward and refresh before assigning the current timestamp/calibration.
        self.env.sim.forward()
        obs=self.env._get_observations(force_update=True)
        from embodied_cap_harness.world.world_input import ingest_robot_observation
        from embodied_cap_harness.perception.noise import inject_depth_noise
        noise=(lambda depth,cam:inject_depth_noise(depth,self.rng[cam])) if self.inject_synthetic_depth_noise else None
        association_period=max(1,int(os.environ.get('HARNESS_ENTITY_PERIOD','5')))
        previous_association=getattr(self,'_last_association_step',step-association_period)
        association_due=(step-previous_association>=association_period or not self.world.snapshot().entities)
        snapshot=ingest_robot_observation(self.world,self.env,obs,step,
            CAMERAS if self.map_mode!='single' else [PERCEPT_CAM],self._camera_image,noise,
            update_entities=association_due)
        if association_due:self._last_association_step=step
        self.motion_evidence=snapshot.current[0]
        if self.label_pool is not None:
            self._collect_labels()
            if self.label_budget:
                self._label_slots(obs)

    def _robot_spheres(self):
        sim = self.env.sim
        if self.robot_geom_ids is None:
            self.robot_geom_ids = [
                i for i, body in enumerate(sim.model.geom_bodyid)
                if (sim.model.body_id2name(int(body)) or "").startswith(("robot0_", "gripper0_"))
                and 0 < sim.model.geom_rbound[i] <= 0.25
            ]
        return [(sim.data.geom_xpos[i], sim.model.geom_rbound[i] + 0.005)
                for i in self.robot_geom_ids]

    def _check_corridor(self, start, end, step):
        return self.world.corridor(start,end,step,use_history=True)

    def _check_base_path(self, start, target, step):
        """Conservative swept-cylinder query through the current 3-D map."""
        start = np.asarray(start, dtype=float)
        target = np.asarray(target, dtype=float)
        delta = target[:2] - start[:2]
        length = np.linalg.norm(delta)
        # Check the actual full robot sweep, including the carried arm, in
        # scratch FK. This is a simulator adapter, not visual-map clearance.
        from embodied_cap_harness.motion.reachability import base_configuration_path
        configuration=base_configuration_path(self.env,target)
        if configuration['state']!='clear':return configuration
        if length < 1e-6:
            return configuration
        side = np.array([-delta[1], delta[0]]) / length
        results = []
        # Query the base body at several heights and lateral offsets.  The
        # current robot volume is removed by LocalMap.update.
        for height in (.78, .92, 1.06):
            for lateral in (-.24, 0., .24):
                a = np.r_[start[:2] + side*lateral, height]
                b = np.r_[target[:2] + side*lateral, height]
                results.append(self._check_corridor(a, b, step))
        if any(row.get("state") == "blocked" for row in results):
            state = "blocked"
        elif all(row.get("state") == "clear" for row in results):
            state = "clear"
        else:
            state = "unknown"
        return {"state": state, "swept_queries": results,
                "samples": len(results)}

    def _approach_hints(self, state, eef, step, arrived=None, target_part_id=None):
        origin = np.asarray(eef)
        slots = sorted((s for s in state.slots.values() if s.lifecycle == Lifecycle.ACTIVE
                        and s.surface_points),
                       key=lambda s: np.linalg.norm(s.pose.position - origin))[:12]
        candidates = {}
        unknown_paths = {}
        self.proposal_assessments = []
        preposition_trials = 0
        def assess(part_id, slot_id, status, condition, measurements=None, required=''):
            self.proposal_assessments.append(ProposalAssessment(
                f'part_{part_id}', slot_id, step, status, condition,
                measurements or {}, required).to_dict())
        live_views = self.local_map.views or (self.motion_evidence,)
        for slot in slots if target_part_id is None else ():
            anchor = np.asarray(slot.surface_points[0])
            matches = [part for part, _ in self.parts.values()
                       if np.linalg.norm(part.point - anchor) < .018]
            if not matches:
                try:handle=self.world.create_part(anchor,slot.slot_id)
                except ValueError:continue
                self.parts[handle.part_id]=(handle,slot.slot_id)
                self.next_part_id=max(self.next_part_id,handle.part_id+1)
        for part_id, (part, source_slot) in self.parts.items():
            if target_part_id is not None and part_id != target_part_id:
                continue
            if not part.update(live_views):
                assess(part_id, source_slot, 'blocked', 'part_update_unavailable',
                       required='target_reobservation')
                continue
            geometry_snapshot=part.geometry_snapshot()
            toward_robot = origin - part.point
            toward_robot[2] = 0
            norm = np.linalg.norm(toward_robot)
            offsets = []
            if part.normal is not None:
                offsets.append((np.asarray(part.normal) * .12, geometry_snapshot['ready']))
            offsets.append((np.array([0, 0, 0.12]), False))
            if norm > 0.01:
                offsets.append((toward_robot * (0.12 / norm) +
                                [0, 0, 0.04], False))
            for index, (offset, contact_aligned) in enumerate(offsets):
                target = part.point + offset
                distance = float(np.linalg.norm(target - origin))
                if not 0.015 < distance <= 0.40:
                    assess(part_id, source_slot, 'not_generated', 'direct_distance_budget',
                           {'distance_m': distance, 'min_m': .015, 'max_m': .40,
                            'offset_index': index}, 'checked_preposition_or_other_goal')
                    # Bounded planning effort, no distance-limit relaxation:
                    # expose a far goal only with a checked executable prefix.
                    if distance > .40 and preposition_trials < 3:
                        preposition_trials += 1
                        from embodied_cap_harness.motion.preposition import plan_prefix
                        current = self.env._get_observations()
                        route = plan_prefix(self.env, origin, target,
                            current['robot0_eef_quat_site'], self._check_corridor, step)
                        assess(part_id, source_slot, route['status'], route['reason'],
                               {'route': route}, 'checked_preposition')
                        if route['waypoints']:
                            candidates[f'p{part_id}_{index}'] = {
                                'slot_id':source_slot, 'part':part, 'position':target,
                                'geometry_snapshot':geometry_snapshot,
                                'distance_m':round(distance,3),
                                'path':{'state':'checked_prefix','route':route},
                                'contact_aligned':contact_aligned,
                                'surface_normal':None if part.normal is None else part.normal.copy()}
                    continue
                evidence = self._check_corridor(origin, target, step)
                from embodied_cap_harness.motion.reachability import can_reach_pose
                obs_now=self.env._get_observations()
                if evidence["state"] not in {"clear", "unknown"}:
                    assess(part_id, source_slot, 'blocked', 'corridor_not_clear',
                           {'offset_index': index, 'path': evidence}, 'alternative_path')
                    continue
                if evidence["state"] == "unknown":
                    need_id = f"u{part_id}_{index}"
                    unknown_paths[f"u{part_id}_{index}"] = {
                        "slot_id": source_slot, "start": origin.copy(), "target": target, "path": evidence,
                        'observation_need': ObservationNeed(need_id, f'part_{part_id}', step,
                            start=tuple(origin.tolist()), target=tuple(target.tolist())).to_dict()}
                    assess(part_id, source_slot, 'needs_observation', 'corridor_unknown',
                           {'path_id': need_id, 'path': evidence}, 'active_observation')
                # A need is not an executable target pose. The observation
                # planner independently checks the poses it chooses.
                if not can_reach_pose(self.env,target,obs_now['robot0_eef_quat_site']):
                    assess(part_id, source_slot, 'not_generated', 'current_pose_ik_not_found',
                           {'offset_index': index}, 'alternative_configuration')
                    continue
                if evidence["state"] == "clear":
                    key = f"p{part_id}_{index}"
                    candidates[key] = {"slot_id": source_slot, "part": part, "position": target,
                                       "geometry_snapshot": geometry_snapshot,
                                       "distance_m": round(distance, 3), "path": evidence,
                                       "contact_aligned": contact_aligned,
                                       "surface_normal": None if part.normal is None
                                       else part.normal.copy()}
        if arrived is not None:
            candidate_id, candidate = arrived
            distance = float(np.linalg.norm(candidate["position"] - origin))
            part = candidate["part"]
            if distance <= 0.022 and part.update(live_views):
                candidates[candidate_id] = {**candidate, "distance_m": round(distance, 3),
                                            "engage_ready": True}
        for candidate in candidates.values():
            candidate.setdefault('bound_point',candidate['part'].point.copy())
            candidate.setdefault('relative_offset',candidate['position']-candidate['part'].point)
            points=np.array([origin,candidate['position'],candidate['part'].point])
            candidate['dependency']=self.world.capture_dependency(
                part_ids=(candidate['part'].part_id,),
                region=(tuple(points.min(axis=0)-.03),tuple(points.max(axis=0)+.03)))
        return candidates, unknown_paths

    def _video(self, obs, step):
        if self.writer is not None:
            frame = np.concatenate(
                [obs[f"{c}_image"] for c in CAMERAS], axis=1)
            self.writer.append_data(frame)
            self.frame_count += 1

    def _round_observation(self,ctx,round_no):
        # Settle once at episode startup. A stage transition is a sensor read,
        # not nine additional actuator commands that can occlude its target.
        count=getattr(self,'round_warmup_steps',9 if round_no==1 else 0)
        if type(count) is not int or not 0<=count<=100:raise ValueError('invalid round warmup budget')
        for _ in range(count):ctx.step(arm6=np.zeros(6))
        return ctx.observe_now(force=True)

    # ---- 主流程 ----

    def run(self):
        final = {"task": self.task, "instruction": self.instruction, "seed": self.seed,
                 "planner_model": MODEL if self.planner == "dashscope" else "current-codex-chat", "camera_resolution": [self.img, self.image_height],
                 "camera_order": CAMERAS, "fps": FPS, "max_rounds": self.max_rounds,
                 "semantic_labeling": self.semantic_labeler is not None,
                 "synthetic_depth_noise": self.inject_synthetic_depth_noise,
                 "map_mode": self.map_mode, "planner_vision": self.planner_vision,
                 "architecture": "revisable_task_graph" if self.node_harness else "flat_cfg",
                 "success": False, "status": "running", "rounds": []}
        final['scope']='localization_only' if self.localization_only else 'full_task'
        path = Path(self.run_dir)
        self._json(path / "run.json", final)
        if self.semantic_labeler is not None and self.max_slots_semantic:
            self.label_pool = ThreadPoolExecutor(max_workers=min(4, self.max_slots_semantic))
        try:
            self._run_rounds(final, path)
        except BaseException as error:
            final.update(status="interrupted", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            self._json(path / "run.json", final)
            if hasattr(self, 'target_api') and getattr(self.target_api, 'execution_journal', None):
                self.target_api.execution_journal.close()
            if hasattr(self,'target_api'):self.target_api.target_requests.close()
            self.world.close()
            if self.label_pool is not None:
                self.label_pool.shutdown(wait=True, cancel_futures=True)
            self.env.close()
        print(f"run dir: {self.run_dir}, success: {final['success']}", flush=True)
        return final

    def _run_rounds(self, final, path):
        isolation = os.environ.get('HARNESS_POLICY_ISOLATION', 'process')
        if isolation not in {'process', 'local'}:
            raise ValueError('HARNESS_POLICY_ISOLATION must be process or local')
        final['policy_isolation'] = isolation
        obs = self.env.reset()
        initial_step=0
        if hasattr(self,'bootstrap_state'):
            obs,initial_step=self.bootstrap_state(self,obs)
        ctx = PrimitiveContext(self.env, world=self.world, segment_fn=self._segment,
                               on_step=self._video,
                               observe=lambda obs, step: self._segment(obs, step, force=True),
                               check_corridor=self._check_corridor,
                               check_base_path=self._check_base_path,
                               visibility_map=self.local_map,
                               fast_motion_check=self._fast_motion_check)
        api = HarnessApi(ctx, self.world)
        api.localization_only=self.localization_only
        self.target_api=api
        from embodied_cap_harness.runtime.execution_journal import ExecutionJournal
        api.execution_episode_id = path.name
        api.execution_journal = ExecutionJournal(path / 'execution.sqlite3', path.name)
        ctx.step_count=initial_step
        agent_mode=os.environ.get('HARNESS_AGENT_MODE', 'coding')
        if agent_mode not in {'coding','legacy'}:
            raise ValueError('HARNESS_AGENT_MODE must be coding or legacy')
        def refresh_target_candidates(part):
            from embodied_cap_harness.world.world_parts import PartHandle,MeasuredPartHandle
            ref=api.active_target_refs.get(part.part_id)
            handle=MeasuredPartHandle(self.world,part.part_id,ref) if ref else PartHandle(self.world,part.part_id)
            self.parts[part.part_id] = (handle, part.parent_id)
            origin = ctx.eef_pos(self.env._get_observations())
            candidates, paths = self._approach_hints(
                self.world.snapshot(), origin, ctx.step_count, target_part_id=part.part_id
            )
            api.target_assessments = list(self.proposal_assessments)
            for key, entry in list(api.candidates.items()):
                if entry["part"].part_id == part.part_id:
                    del api.candidates[key]
            for key in list(api.unknown_paths):
                if key.startswith(f"u{part.part_id}_"):
                    del api.unknown_paths[key]
            api.candidates.update(candidates)
            api.unknown_paths.update(paths)
        api.refresh_target_candidates = refresh_target_candidates
        api.frame_count = lambda: self.frame_count
        if agent_mode == 'coding':
            from embodied_cap_harness.runtime.coding_agent import run_coding
            return run_coding(self, api, final, path)
        failure = ""
        previous_plan = None
        graph = TaskGraph(localization_only=self.localization_only) if self.node_harness else None
        if graph is not None and getattr(self,'initial_task_nodes',None):
            nodes=self.initial_task_nodes
            graph.validate(dict(task_nodes=nodes,active_node=nodes[0]['id'],
                policy_python='def run(api):\n    return {"status":"replan","reason":"bootstrap"}',
                decision_summary='Use the supplied four-stage plan.',revision_summary='No decomposition requested.',deferred=False),set(),set())
            graph.apply({node['id']:node for node in nodes})
            final['supplied_plan']=getattr(self,'supplied_plan','')
            final['initial_task_nodes']=nodes
        def node_output(node_id):
            outputs=dict(graph.outputs.get(node_id,{})) if graph else {}
            return dict(outputs,ok=bool(graph and node_id in graph.completed),outputs=outputs)
        api.node_output=node_output
        from embodied_cap_harness.runtime.search_session import SearchSession
        api.search_session=SearchSession()
        api.active_node_id='bootstrap'
        api.camera_mounts=self._camera_mounts()
        def record_search_view(entry):
            folder=path/'search_views';folder.mkdir(exist_ok=True)
            uid=entry['observation_id']
            (folder/(uid+'.jpg')).write_bytes(entry['image'])
            self._json(folder/(uid+'.json'),entry['metadata'])
        api.record_search_view=record_search_view
        if graph is not None:
            final["episode_instruction"] = self.env.get_ep_meta().get("lang")
        for rnd in range(1, self.max_rounds + 1):
            self.round_dir = path / f"round_{rnd:03d}"
            self.round_dir.mkdir()
            # Recognition is pinned to observation IDs, not planning rounds.
            # Keep bounded results so rewriting policy cannot rerun the same
            # expensive inference on an unchanged view without new evidence.
            api.target_budget = 6
            def record_target(row):
                with (self.round_dir / "target_resolution.jsonl").open("a", encoding="utf-8") as stream:
                    self._jsonl(stream, row)
                if row["result"].get("status") in {"bound","localized"} and hasattr(api, "record"):
                    api.record(dict(node_id="resolve_target", op="resolve_target",
                                    args={"query":row["query"]}, state="holds",
                                    result=row["result"], failure_layer=0))
            api.record_target = record_target
            self.frame_count = 0
            self.label_budget = self.max_slots_semantic
            rows = []
            t0, step0 = time.monotonic(), ctx.step_count
            search_history_start=len(api.search_history)
            round_summary = {"round": rnd, "directory": self.round_dir.name,
                             "previous_round": rnd - 1 or None, "incoming_feedback": failure}
            stage = "observation"
            attempt_count = 0
            active_node = None
            graph_changes = None
            if graph is not None:
                self._json(self.round_dir / "task_graph_before.json", graph.snapshot())
            world_before = world_after = self.world.snapshot()
            try:
                with ExitStack() as stack:
                    self.writer = imageio.get_writer(self.round_dir / "video.mp4", fps=FPS,
                                                     codec="libx264", pixelformat="yuv420p",
                                                     ffmpeg_params=["-movflags", "+faststart", "-threads", "2"])
                    stack.callback(self.writer.close)
                    obs=self._round_observation(ctx,rnd)
                    world_before = self.world.snapshot()
                    if graph is not None:
                        self._record_observation(obs, ctx.step_count, "before")
                    eef = ctx.eef_pos(obs).round(4).tolist()
                    base_obs = obs.get("robot0_base_pos")
                    base = base_obs.round(4).tolist() if base_obs is not None else None
                    self.proposal_assessments = []
                    if graph is None:
                        api.candidates, api.unknown_paths = self._approach_hints(
                            world_before, eef, ctx.step_count)
                    world_before=self.world.snapshot()
                    planner_views = [frame for camera in (CAMERAS if self.node_harness else (PERCEPT_CAM, "robot0_eye_in_hand"))
                                     for frame in world_before.current if frame.camera_id == camera]
                    api.planner_observation_ids = {frame.observation_id for frame in planner_views}
                    ready_node=next((uid for uid,n in graph.nodes.items() if uid not in graph.completed
                        and all(d in graph.completed for d in n['depends_on'])),None) if graph else None
                    search_entries=api.search_session.select(ready_node)[-4:] if ready_node else []
                    self._dump_world(world_before,"world_before.json")
                    catalog = {key: dict(slot_id=value["slot_id"],
                                         position=value["position"].round(4).tolist(),
                                         surface_normal=None if value.get("surface_normal") is None
                                         else value["surface_normal"].round(4).tolist(),
                                         distance_m=value["distance_m"], path=value["path"],
                                         dependency=value['dependency'].as_dict(),
                                         applicability='requires_live_revalidation',
                                         contact_aligned=value.get("contact_aligned", False),
                                         engage_ready=value.get("engage_ready", False))
                               for key, value in api.candidates.items()}
                    unknown_catalog = {key: dict(slot_id=value["slot_id"], path=value["path"],
                                                observation_need=value.get('observation_need'))
                                       for key, value in api.unknown_paths.items()}
                    self._json(self.round_dir / "candidates.json",
                               {"movement": catalog, "unknown_paths": unknown_catalog,
                                'assessments': self.proposal_assessments})
                    episode_instruction = self.env.get_ep_meta().get("lang")
                    summary = (f"RoboCasa episode instruction: {episode_instruction}\n"
                               + ('Already supplied stage plan:\n'+self.supplied_plan+'\n' if getattr(self,'supplied_plan',None) else '')
                               + f"EEF world xyz: {eef}; raw offset support sensor xyz (NOT base motion origin): {base}; "
                               f"gripper command closed: {ctx.gripper_closed}\n"
                               + 'Measured base_pose [world_x,world_y,yaw_rad]: '+json.dumps(ctx.perception_frame(obs)['base_pose'])
                               + '; measured torso joint position: '+str(ctx.perception_frame(obs)['torso_position'])+'\n'
                               "Base motion is available only through the checked move_base primitive.\n"
                               + world_summary(world_before)
                               + '\nFlat world memory (ID-only relationships): '
                               + json.dumps(self.world.memory_readout(),ensure_ascii=False)
                               + "\nPlanner images in order: " + json.dumps([
                                   {"camera_id": frame.camera_id, "observation_id": frame.observation_id}
                                   for frame in planner_views])
                               + '\nCamera mounts: '+json.dumps(api.camera_mounts)
                               + '\nActive-node visual search memory: '+json.dumps(api.search_session.readout(ready_node))
                               + '\nAdditional images AFTER current images are historical search views in this order: '
                               +json.dumps([entry['metadata'] for entry in search_entries])
                               )
                    if graph is None:
                        summary += "\nChecked pre-approach candidates: " + json.dumps(catalog)
                    stage = "planner"
                    api.model_request_id = None
                    with (self.round_dir / "planner_attempts.jsonl").open("w", encoding="utf-8") as attempts:
                        def record_attempt(row):
                            nonlocal attempt_count
                            attempt_count += 1
                            owner=row.get('active_node') or ready_node or '__initial_planner__'
                            if not api.search_session.progress.charge_model(owner):
                                raise RuntimeError('persistent_search_model_budget_exhausted')
                            api.model_request_id = self.round_dir.name + ':attempt:' + str(attempt_count)
                            api.execution_journal.event('model_attempt_recorded', dict(
                                model_request_id=api.model_request_id,
                                evidence=str(self.round_dir.relative_to(path) / 'planner_attempts.jsonl'),
                                attempt=attempt_count))
                            row = dict(row, model_request_id=api.model_request_id)
                            self._jsonl(attempts, row)
                        feedback = failure
                        if previous_plan is not None:
                            feedback += ("\nPrevious CFG (revise affected nodes using current evidence): "
                                         + json.dumps(previous_plan, ensure_ascii=False))
                        if graph is None:
                            plan = self._plan(summary, feedback, record_attempt, obs, world_before,
                                              api.candidates, api.unknown_paths)
                        else:
                            images = self._planner_images(obs, world_before, {})
                            mask_feedback=api.search_feedback(ready_node) if ready_node else []
                            history_room=max(0,20-len(images)-len(mask_feedback))
                            search_entries=search_entries[-history_room:] if history_room else []
                            images += [entry['image'] for entry in search_entries]
                            images += [data for data,label in mask_feedback]
                            graph.search_goals={node:s['current_goal'] for node,s in api.search_session.progress.nodes.items() if s['current_goal']}
                            api.search_session.mark_presented(ready_node,search_entries)
                            graph.previous_policy=(previous_plan or {}).get('policy_python')
                            reply, nodes, plan = plan_node(
                                final["episode_instruction"] or self.instruction,
                                summary, feedback, graph, images,
                                set(api.candidates), set(api.unknown_paths), record_attempt,
                                image_labels=[dict(kind='CURRENT',camera_id=f.camera_id,observation_id=f.observation_id,step=f.step)
                                    for f in planner_views]+[dict(entry['metadata'],kind='HISTORICAL_SEARCH') for entry in search_entries]
                                    +[label for data,label in mask_feedback])
                            graph_changes = graph.apply(nodes)
                            active_node = reply["active_node"]
                            self._json(self.round_dir / "decision.json", {
                                "active_node": active_node, "decision_summary": reply["decision_summary"],
                                "revision_summary": reply["revision_summary"], "changes": graph_changes,
                                "search_decision":reply.get('search_decision'),
                                "deferred": reply.get("deferred", False)})
                    previous_plan = plan
                    self._json(self.round_dir / "plan.json", plan)
                    stage = "compile"
                    policy_src = (plan["policy_python"] if "policy_python" in plan
                                  else compile_policy(plan))
                    (self.round_dir / "policy.py").write_text(policy_src, encoding="utf-8")
                    ns = {}
                    if "policy_python" not in plan:
                        exec(compile(policy_src, "policy.py", "exec"), ns)
                    stage = "execution"
                    with (self.round_dir / "execution.jsonl").open("w", encoding="utf-8") as trace:
                        def record_primitive(row):
                            rows.append(row)
                            self._jsonl(trace, row)
                        api.record = record_primitive
                        from embodied_cap_harness.planning.task_graph import node_type
                        api.active_node_type=node_type(graph.nodes[active_node]) if graph is not None else None
                        api.active_node_id=active_node
                        api.active_node_goal=graph.nodes[active_node]['goal'] if graph is not None else self.instruction
                        api.node_inputs=lambda: {name:graph.outputs.get(spec['node'],{}).get(spec['field'])
                            for name,spec in graph.nodes[active_node].get('inputs',{}).items()} if graph is not None else {}
                        api.recovery_reference=None
                        if api.active_node_type=='recover':
                            prior=(graph.recent.get('recovery_need') or {}).get('target_ref')
                            if not prior:prior=next((v for v in api.node_inputs().values() if isinstance(v,str) and v.startswith('target-')),None)
                            if not prior:
                                previous_execution=getattr(api,'last_execution_feedback',{})
                                prior=(previous_execution.get('args') or {}).get('target_ref') or (getattr(api,'last_target_feedback',{}) or {}).get('target_ref')
                            api.recovery_reference=api.recovery_references.setdefault(active_node,prior)
                        if "policy_python" in plan:
                            if api.active_node_type in {'locate','recover'}:
                                api.apply_search_decision(plan['search_decision'])
                            from embodied_cap_harness.runtime.python_policy import execute
                            outcome = execute(policy_src, api,
                                isolated=isolation == 'process')
                        else:
                            outcome = ns["run"](api)
            except Exception as error:
                outcome = {"status": f"{stage}_error", "reason": f"{type(error).__name__}: {error}"}
            finally:
                self._collect_labels()
                self.writer = None
                world_after = self.world.snapshot()
                self._dump_world(world_after, "world_after.json")
                with (self.round_dir / "motion_events.jsonl").open("w") as stream:
                    for event in ctx.motion_events:
                        if event["step"] > step0:
                            self._jsonl(stream, event)
                if graph is not None:
                    self._record_observation(self.env._get_observations(), ctx.step_count, "after")
            if graph is not None:
                if active_node is not None:
                    if outcome.get('status')=='done' and graph.nodes[active_node].get('type')=='locate':
                        measured=next((row.get('result',{}) for row in reversed(rows)
                            if row.get('op')=='resolve_target' and row.get('state')=='holds'),{})
                        ref=measured.get('target_ref')
                        from embodied_cap_harness.perception.target_measurements import resolve_measurement
                        validity=resolve_measurement(self.world,ref) if ref else {'status':'unknown_target'}
                        contract=graph.nodes[active_node]['acceptance']
                        require_identity=isinstance(contract,dict) and contract.get('require_identity',False)
                        require_normal=isinstance(contract,dict) and contract.get('require_normal',False)
                        if (validity['status'] != 'localized' or not validity.get('interaction_ready') or
                            (require_identity and validity.get('association',{}).get('status')!='bound') or
                            (require_normal and not validity.get('normal_valid'))):
                            outcome.update(status='replan',node_status='blocked',reason_code='target_requires_revalidation',
                                reason='Locate output lacks currently supported 3-D measurement')
                    graph.record(active_node, outcome, rows, rnd)
                self._json(self.round_dir / "task_graph_after.json", graph.snapshot())
                self._json(path / "task_graph.json", graph.snapshot())
            success = bool(self.env._check_success()) if not self.localization_only else False
            if self.localization_only:
                final['localization_passed']=bool(graph and graph.nodes and len(graph.completed)==len(graph.nodes))
            last = rows[-1] if rows else {}
            round_summary.update(
                outcome_status=outcome["status"], outcome_reason=outcome["reason"],
                node_status=outcome.get('node_status',outcome['status']),reason_code=outcome.get('reason_code'),
                recovery_need=outcome.get('recovery_need'),partial_effect=outcome.get('partial_effect',False),
                active_task_node=active_node, task_graph_changes=graph_changes,
                task_node_verified=bool(graph is not None and active_node in graph.completed),
                env_success=success, n_primitives=len(rows), planner_attempts=attempt_count,
                primitive_states=[row["state"] for row in rows],
                new_recognition_results=len(api.search_history)-search_history_start,
                failure_layers=[row["failure_layer"] for row in rows if row["state"] != "holds"],
                local_branch_recoveries=outcome.get("local_recoveries", 0),
                world_versions=[world_before.version, world_after.version],
                world_events_added=sum(e.version > world_before.version for e in world_after.events),
                control_steps=[step0, ctx.step_count], video_frames=self.frame_count,
                video_seconds=self.frame_count / FPS, elapsed_seconds=round(time.monotonic() - t0, 3))
            failure = (f"round {rnd}: {outcome['status']} {outcome['reason']}; "
                       f"env_success={success}; last attempt="
                       f"{ {k: last[k] for k in ('op', 'args', 'state', 'residual', 'eef_after', 'checks') if k in last} }")
            round_summary["outgoing_feedback"] = failure
            if active_node and api.active_node_type in {'locate', 'recover'}:
                round_summary['search_progress'] = api.search_session.progress.readout(active_node)
            self._json(self.round_dir / "summary.json", round_summary)
            final["rounds"].append(round_summary)
            final["success"] = success
            self._json(path / "run.json", final)
            print(f"[round {rnd}] {outcome['status']}: {outcome['reason']} success={success}", flush=True)
            if outcome['status']!='done' and api.search_history and api.search_history[-1].get('outcome')=='backend_error':
                final['stop_reason']='recognition_backend_unavailable';break
            if outcome.get('node_status')=='blocked':
                final['stop_reason']=outcome.get('reason_code','node_blocked');break
            if len(final['rounds'])>=2 and not rows and round_summary['new_recognition_results']==0:
                previous=final['rounds'][-2]
                if (previous.get('new_recognition_results',0)==0 and previous.get('active_task_node')==active_node and previous.get('reason_code')==outcome.get('reason_code')
                    and previous.get('n_primitives')==0 and outcome.get('status')!='done'):
                    final['stop_reason']='repeated_blocker_without_new_action';break
            if success or (graph is not None and graph.nodes and len(graph.completed) == len(graph.nodes)) or outcome["status"] in {"abort", "observation_error", "compile_error", "execution_error"}:
                break
        final["status"] = "completed"

    @staticmethod
    def _json(path, data):
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temp.replace(path)

    @staticmethod
    def _jsonl(handle, data):
        handle.write(json.dumps(data, ensure_ascii=False) + "\n")
        handle.flush()

    def _planner_images(self, obs, snapshot, candidates):
        from io import BytesIO
        from PIL import Image, ImageDraw
        if self.node_harness:
            encoded=[]
            for index,camera in enumerate(CAMERAS):
                image=Image.fromarray(self._camera_image(obs,camera+'_image'))
                image.save(self.round_dir/f'planner_view_{index}.jpg',quality=90)
                data=BytesIO();image.save(data,format='JPEG',quality=90);encoded.append(data.getvalue())
            return encoded
        image_side = self.img * 3
        left = Image.fromarray(self._camera_image(obs, f"{PERCEPT_CAM}_image")).resize((image_side, self.image_height * 3))
        draw = ImageDraw.Draw(left)
        evidence = self.motion_evidence
        for slot in snapshot.slots.values():
            if slot.lifecycle != Lifecycle.ACTIVE or snapshot.step - slot.last_seen_step > 6:
                continue
            point = np.r_[slot.pose.position, 1.0] @ evidence.world_to_pixel.T
            if point[2] <= 0:
                continue
            u, v = np.rint(point[:2] / point[2]).astype(int)
            if not (0 <= u < self.img and 0 <= v < self.image_height):
                continue
            depth = evidence.depth[v, u]
            x, y = 3 * u, 3 * v
            color = "lime" if abs(depth - point[2]) < 0.06 else "yellow"
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
            draw.text((x + 4, y), str(slot.slot_id), fill=color, stroke_width=2, stroke_fill="black")
        wrist = Image.fromarray(self._camera_image(obs, "robot0_eye_in_hand_image")).resize((image_side, self.image_height * 3))
        views = {PERCEPT_CAM: (left, evidence)}
        if len(self.local_map.views) == len(CAMERAS):
            views["robot0_eye_in_hand"] = (wrist, self.local_map.views[-1])
        for image, view in views.values():
            draw = ImageDraw.Draw(image)
            for key, candidate in candidates.items():
                anchor = np.r_[candidate["part"].point, 1.] @ view.world_to_pixel.T
                if anchor[2] <= 0:
                    continue
                u, v = np.rint(anchor[:2] / anchor[2]).astype(int)
                if not (0 <= u < self.img and 0 <= v < self.image_height):
                    continue
                depth = view.depth[v, u]
                if not np.isfinite(depth) or abs(depth - anchor[2]) > .04:
                    continue
                x,y=3*u,3*v
                draw.rectangle((x-3,y-3,x+3,y+3),outline="cyan",width=2)
                draw.text((x+6,y-11 if key.endswith("_0") else y+8),key,
                          fill="cyan",stroke_width=2,stroke_fill="black")
        encoded = []
        for idx, image in enumerate((left, wrist)):
            image.save(self.round_dir / f"planner_view_{idx}.jpg", quality=88)
            data = BytesIO()
            image.save(data, format="JPEG", quality=88)
            encoded.append(data.getvalue())
        return encoded

    def _plan(self, summary, failure, record_attempt, obs, snapshot, candidates, unknown_paths):
        if self.planner == "dashscope":
            images = self._planner_images(obs, snapshot, candidates) if self.planner_vision else []
            if images:
                summary += ("\n图像依次为左侧标号视图、腕部视图。左图编号是世界区域的投影候选，"
                            "不保证对应独立物体。青色 p... 编号是候选绑定的实际表面点。"
                            "只有青色表面点确实落在任务要操作的部位时，才将候选用于接触。")
            return call_planner(self.instruction, summary, failure, on_attempt=record_attempt, images=images, candidate_ids=set(candidates), path_ids=set(unknown_paths))
        prompt = PLAN_PROMPT.format(primitive_doc=PRIMITIVE_DOC, world=summary,
                                    task=self.instruction, failure=failure)
        deadline = time.monotonic() + 900
        for attempt in range(1, 4):
            reply = self.round_dir / f"codex_response_{attempt:02}.json"
            request = self.round_dir / f"codex_request_{attempt:02}.json"
            self._json(request, {"model": "current-codex-chat", "prompt": prompt,
                                 "world_summary": summary, "failure": failure, "reply": reply.name})
            print(f"waiting for Codex CFG: {request}", flush=True)
            while not reply.exists():
                if time.monotonic() >= deadline:
                    record_attempt({"attempt": attempt, "model": "current-codex-chat",
                                    "prompt": prompt, "accepted": False, "error": "reply deadline exceeded"})
                    raise TimeoutError("Codex reply deadline exceeded")
                time.sleep(0.5)
            response = reply.read_text(encoding="utf-8")
            row = {"attempt": attempt, "model": "current-codex-chat",
                   "prompt": prompt, "response": response}
            try:
                cfg = parse_cfg(response)
            except ValueError as error:
                record_attempt(dict(row, accepted=False, error=str(error)))
                prompt += f"\nCorrect the previous response: {error}"
            else:
                record_attempt(dict(row, accepted=True))
                return cfg
        raise ValueError("three Codex responses failed CFG validation")

    def _record_observation(self, obs, step, phase):
        import robosuite.utils.camera_utils as camera_utils
        arrays = {"control_step": np.array(step), "sim_time": np.array(self.env.sim.data.time)}
        arrays['pixel_convention'] = np.array('integer_centers_calibration_v2')
        for name in CAMERAS:
            arrays[name + "_rgb"] = self._camera_image(obs, name + "_image")
            arrays[name + "_depth_m"] = camera_utils.get_real_depth_map(
                self.env.sim, np.squeeze(self._camera_image(obs, name + "_depth")))
            arrays[name + "_world_to_pixel"] = calibrated_world_to_pixel(
                self.env.sim, name, self.image_height, self.img)
        for name in ("robot0_eef_pos", "robot0_eef_quat", "robot0_base_pos", "robot0_gripper_qpos",
                     "robot0_joint_pos_cos", "robot0_joint_pos_sin", "robot0_joint_vel"):
            if name in obs:
                arrays[name] = obs[name]
        np.savez_compressed(self.round_dir / f"observation_{phase}.npz", **arrays)

    def _dump_world(self, snap, name):
        checkpoint=self.world.save(self.round_dir/(Path(name).stem+'_state'),snapshot=snap)
        data = {"version": snap.version, "step": snap.step,
                'backend':'persistent_world','checkpoint':str(checkpoint),
                'surface_count':len(snap.surfaces),'coverage_keyframes':len(snap.keyframes),
                "slots": [{"id": s.slot_id, "label": s.label,
                           "state": s.lifecycle.value,
                           "pos": s.pose.position.tolist(),
                           "size": s.size.tolist(),
                           "n_points": s.n_points,
                           "surface_points": s.surface_points}
                          for s in snap.slots.values()]}
        with open(os.path.join(self.round_dir, name), "w") as f:
            json.dump(data, f, indent=2)

    def _label_slots(self, obs):
        """对无标签 ACTIVE slot 调语义识别（qwen-vl），版本对齐贴附。"""
        from io import BytesIO
        from PIL import Image
        import robosuite.utils.camera_utils as CU
        snap = self.world.snapshot()
        world2pixel = calibrated_world_to_pixel(
            self.env.sim, PERCEPT_CAM, self.image_height, self.img)
        rgb = self._camera_image(obs, f"{PERCEPT_CAM}_image")
        cands = [s for s in snap.slots.values()
                 if s.lifecycle == Lifecycle.ACTIVE and s.label == "unknown"
                 and s.n_points >= 100 and s.last_seen_step == snap.step
                 and s.slot_id not in self.label_attempted]
        # Prefer compact candidates close to the arm over large background surfaces.
        eef = np.asarray(obs["robot0_eef_pos"])
        cands.sort(key=lambda s: (float(max(s.size)) > 0.30,
                                  float(np.linalg.norm(s.pose.position - eef)),
                                  -s.n_points))
        capacity = min(self.label_budget, min(4, self.max_slots_semantic) - len(self.label_jobs))
        for s in cands[:capacity]:
            c = s.pose.position
            half = np.maximum(s.size, 0.02) / 2
            corners = np.array([[c[0] + dx * half[0], c[1] + dy * half[1],
                                 c[2] + dz * half[2]]
                                for dx in (-1, 1) for dy in (-1, 1)
                                for dz in (-1, 1)])
            px = CU.project_points_from_world_to_camera(
                corners, world2pixel, self.image_height, self.img)
            v, u = px[:, 0], px[:, 1]
            if u.max() - u.min() < 4 or v.max() - v.min() < 4:
                continue
            u0, u1 = max(0, u.min() - 3), min(self.img, u.max() + 3)
            v0, v1 = max(0, v.min() - 3), min(self.image_height, v.max() + 3)
            if u1 <= u0 or v1 <= v0:
                continue
            im = Image.fromarray(rgb[v0:v1, u0:u1]).resize(
                (max(32, (u1 - u0) * 4), max(32, (v1 - v0) * 4)),
                Image.NEAREST)
            buf = BytesIO()
            im.save(buf, format="PNG")
            future = self.label_pool.submit(self.semantic_labeler, buf.getvalue())
            entity=snap.entities[s.slot_id]
            self.label_jobs[future] = (s.slot_id, snap.version, c.copy(), snap.step,
                                        entity.identity_revision,entity.support_ids[-3:])
            self.label_attempted.add(s.slot_id)
            self.label_budget -= 1

    def _collect_labels(self):
        tok = self.world.writer_token()
        for future, (slot_id, version, center, observed_step, identity_revision, support_ids) in tuple(self.label_jobs.items()):
            if not future.done():
                continue
            del self.label_jobs[future]
            snap = self.world.snapshot()
            slot = snap.get(slot_id)
            if slot is None or slot.lifecycle != Lifecycle.ACTIVE or slot.label != "unknown":
                continue
            if any(e.version > version and slot_id in e.slot_ids
                   and e.kind in {"disappear", "reappear", "retire"} for e in snap.events):
                continue
            try:
                label = future.result()
            except Exception:
                continue
            attached = bool(label and label.strip().casefold() != "unknown" and
                            self.world.attach_label(tok, snap.step, slot_id, label,
                                                    version, center, 0.05,
                                                    identity_revision=identity_revision,support_ids=support_ids))
            with (Path(self.run_dir) / "semantic.jsonl").open("a", encoding="utf-8") as log:
                self._jsonl(log, dict(slot_id=slot_id, evidence_version=version,
                                      observed_step=observed_step, result_step=snap.step,
                                      label=label, attached=attached))



