"""Incremental multimodal coding loop. No mandatory boxes or search-state schema."""
import json
import os
from dataclasses import asdict
from pathlib import Path

from embodied_cap_harness.runtime.coding_session import CodingSession
from embodied_cap_harness.runtime.workbench import Workbench, image_payload


SYSTEM = '''You are an embodied Coding Agent. Work incrementally in ONE persistent Python session.
world, perception, api, plan, Subgoal and EpisodePlan are ALREADY bound globals. Never import
any external agent SDK (there is no embodied_agent or embodied_agent_sdk package). Combine setup
steps (plan.add, describe_scene, initial crops) instead of spending turns on dir() or probing
unsupported world.query kinds.
Decompose the task into subgoals with dependencies and executable state machines using plan,
EpisodePlan and Subgoal. A Subgoal defines goal, precondition, roles, states (dict of callables),
initial, verify, recovery, dependencies, parent, timeout, transitions {(source,event):target}.
The global plan is already an initialized EpisodePlan with evidence validation and world logging.
Use it directly; do not replace it with EpisodePlan(goal=...), which is not a supported constructor.
Conditions return {verdict:'true'|'false'|'unknown', reason:str, evidence:[{kind:str,value:any}]}.
Use a SMALL number of fact-based states. Do not create a state for every crop, SAM call or
matrix calculation. Analysis cells may gather evidence incrementally while a state is deferred.
For a localization subgoal, a valid minimal pattern is:
 plan.add('locate', Subgoal(goal='identify the required object/part and measure usable geometry',
   precondition=lambda c: world.observation_status(), roles={'object':'task object','part':'required part'},
   states={'unconfirmed':None},initial='unconfirmed',
   verify=lambda c: world.target_status(target_ref=c.get('target_ref'), subgoal_id='locate'),
   recovery=lambda c,e:'needs_planning'))
Then investigate using Python cells; AFTER an accepted binding, call
 plan.tick('locate', {'target_ref':binding['target_ref']}).
This is an example, not a mandatory task template. Never mark verification true merely because
a string target_ref exists; target_status checks the actual current reviewed evidence.
For world evidence use kind='observation' with an existing observation ID, or kind='measurement',
'hypothesis','action','plan' with an existing valid record ID. Never invent references.
State bodies return the same plus event. plan.tick(uid, context) runs verification, conditions,
state code and recovery. It never regards issuing an action as proof of its effect.
Exact plan API: plan.add(uid: str, spec: Subgoal); plan.tick(uid: str, context: dict);
plan.snapshot(); plan.cancel(uid: str, reason: str); plan.revise(uid: str, spec: Subgoal, reason: str).
You may declare future state bodies as None, then call plan.implement(uid,state,handler,reason).
Entering an unimplemented state waits without acting. terminal defaults to ('done',), and arrival
at done ONLY waits for verify(); it never implies success by itself.
Do not call plan.add with only a dictionary. Construct Subgoal(goal='...',precondition=pre_fn,
roles={...},states={'inspect':body_fn,'next_state':None},initial='inspect',verify=verify_fn,recovery=recover_fn,
dependencies=(),parent=None,timeout=60.,transitions={('inspect','ready'):'next_state'}).
Every transition source must exist in states; targets must exist in states or terminal. Functions take context; recovery takes
(context,error) and returns a state name, 'failed', or 'needs_planning'.
The provided plan automatically records PlanRecord snapshots on tick/revise. Inspect plan.snapshot();
never serialize plan.nodes or Python callables into JSON. Keep hypotheses separate from measurements.
ObjectHypothesis payloads should include a stable name, object, part and remaining uncertainties;
remember the returned integer record_id as hypothesis_id across cells.
An ObjectHypothesis is not a localization result. Never substitute robot contact positions or
visually guessed coordinates for target measurements. Identify the object AND its required part,
then obtain geometry with a suitable workbench method; inspect quality and missing evidence.
In localization-only episodes, do not spend every turn restating a hypothesis: use the available
computational tools to test it, or record the concrete reason further observation is needed.
You can revise your Python functions and strategy after errors. Never invent evidence or object poses.
The current images include ALL cameras. Hidden or occluded target: observation motions
(api.move_arm / api.move_base / api.move_torso) ARE allowed even in localization_only scope to
clear robot-arm occlusion or bring eye_in_hand closer to a small/far part (>1.2m or <400px).
Do NOT repeatedly re-segment an occluded parent surface or a tiny far-view background region.
Three search cases guide reasoning, not mandatory outputs.
Do not confuse object identity, part identity, geometric quality, or actual action effect.
Before accepting identity, compare other plausible parent objects in ALL views using visible
discriminating features and counterevidence. Accessibility, proximity and expectations about
benchmark layouts are NOT identity evidence. If alternatives remain unresolved, keep identity
unknown and inspect clean parent-object crops before accepting a part mask. Never justify an
ambiguous object by claiming the task must refer to the easier-to-reach instance.
If identity is not established, use perception.describe_scene() for a task-free visual inventory
before committing a candidate, then inspect its source images/crops. This descriptor does not
select the target or plan actions: YOU still match the task and assess counterevidence.
Tools available in Python:
 world.latest_observations(); world.observation(observation_id=...): RGB payload, depth and projection.
 world.robot(); world.query(kind=...); world.get_hypothesis(name=...)
 world.observation_status() returns a canonical condition with current observation evidence.
 world.target_status(target_ref=...) returns a canonical condition for current reviewed geometry;
 use these directly in guards/verify when their condition matches the subgoal. Unknown is not success.
 bind_target returns integer record_id for ledger evidence; measurement_id is a different legacy
 string identifier and must NOT be used as a ledger evidence ID.
 world.append(kind='ObjectHypothesis'|'PlanRecord'|'SearchRecord'|'Measurement',
              payload={...}, observation_ids=[...], supersedes=None)
   returns {id:integer, record_id:integer, kind:..., payload:..., observation_ids:[...]};
   use the integer id/record_id, not the entire returned record, for supersedes or hypothesis_id.
 world.reject(record_id=..., reason=...)
 Qwen visual grounding uses normalized coordinates [0,999]. Do NOT treat those as pixels.
 perception.to_pixels(observation_id=...,box=[...],coordinate_space='normalized_999') returns original pixel box
 and provenance. segment/crop also accept coordinate_space='normalized_999' explicitly.
 Never guess the units or silently scale a box based on its magnitude; inspect the converted overlay.
 perception.crop(observation_id=..., box=[x1,y1,x2,y2],scale=1..4) in original pixels.
 perception.describe_scene() optionally describes ALL current images WITHOUT task/action context.
 Use it to test identity assumptions when similar objects or task expectations bias selection.
 It returns source-linked ObjectHypothesis records, NOT verified identities or geometry.
 The return value is a DICT with hypotheses:[record,...]; each record has payload containing
 label, camera_id, visible_features and optional box_normalized_999, plus observation_ids.
 Iterate result['hypotheses'], then record['payload']; do not iterate the result as a list
 of observations or assume result has an objects field. Model-written labels remain opinions.
 Compare their visible features with the task and inspect parent crops before accepting a part.
 Crop results include original_box, image_size and pixel_to_original (2x3 affine for pixel centers).
 Never submit crop-local or zoomed coordinates as original-image coordinates.
 perception.segment(observation_id=..., box=[x1,y1,x2,y2], label=...): region_id, overlay, record_id
 SAM is box-prompted here: label is metadata, not a semantic detector. A wrong box is not fixed by renaming it.
 Use display(segment_result) to inspect BOTH full mask overlay and magnified raw/SAM context.
 SAM results include candidate_count, candidate_index, scores and a candidate_gallery when multiple
 masks exist. Scores do not identify the part. Select another returned mask with segment(...,
 candidate_index=i), using the SAME observation and box; no new inference is needed. Inspect the
 selected detail in a later turn before binding. If no candidate matches, obtain new evidence.
 Inspect mask_quality.self_overlap_fraction. Robot depth filtering does NOT validate a mixed mask;
 masks with >5% known robot pixels cannot be bound. Refine the region/use another view; do not
 simply reuse its centroid or declare it accepted. Depth consistency does not identify the part.
 The detail montage is for semantic review, not a coordinate frame for grounding. A tiny or
 ambiguous control part may need a checked closer viewpoint; do not repeatedly box nearby background.
 perception.measure(region_id=...): {points,centroid,normal,principal_axis,frame:'world',
   observation_ids,quality:{valid_depth_fraction,area_pixels,median_depth_m,self_overlap_fraction,
   plane_rms_m,point_count,crossview_support},record_id};
   centroid is NOT a contact point. Inspect quality.crossview_support and median_depth_m: small
   far-view masks (<400px, >1.2m) without independent multi-view depth_consistent support cannot
   be bound—move closer or inspect from another view. If triangulate() and measure() disagree by
   >0.05m, resolve the discrepancy instead of binding the drifted point. There is no centroid_world field.
 perception.bind_target(region_id=...,hypothesis_id=...,position=[computed_world_x,y,z],review={verdict:'accepted',evidence:'...',
   object_matches_task:True,part_belongs_to_object:True,mask_matches_part:True})
   binds a reviewed current mask to a measured target_ref; this still requires geometry validation.
   If source depth is missing, you may pass geometry_record_id from triangulate() or a measured
   ray-plane intersection instead. Runtime recomputes it from source observations, checks uncertainty
   and current support. An arbitrary plane is exploratory only: intersect_plane(...,plane_record_id=...)
   must cite a measured plane region. A ray-plane target also needs independent depth support.
   The chosen point must project inside the clean part mask. Alternatives authorize coarse use only.
 Binding initially supports observation/coarse_approach only. It does not certify contact geometry.
 For observation motions, record the question and rationale in SearchRecord, inspect the real receipt,
 and explain what the new view resolved. Cropping/resizing does not create a new physical viewpoint.
   Before binding a pushing/pulling face (e.g. drawer front vs inner sidewall), verify the displayed
   mask is on the exterior face and that the measured surface normal aligns with the interaction axis
   (not a perpendicular sidewall) with source-view depth_consistent support.
 After motion, remeasure using new frames and a hypothesis revision with supersedes=old_hypothesis_id.
 To keep the SAME target/approach, pass previous_target_ref=old_ref to bind_target and include
 same_instance_as_previous:True in the new review. Continuity also requires spatial, normal and
 part support checks; a new target cannot inherit an old approach just by being nearby.
 The default plan clock is measured world observation time, so paused simulation/model thinking
 does not consume a physical stage timeout. world.clock() returns timestamp and step.
 perception.triangulate(observation_ids=[...], pixels=[[u,v],...])
 perception.intersect_plane(observation_id=...,pixel=[u,v],normal=[...],offset=...)
 perception.compare_measurements(record_ids=[...],hypothesis_id=...,point_description='same physical point',tolerance_m=.02)
 records numeric differences between world positions/centroids without averaging. Establish that the
 methods refer to the SAME physical point first. An active conflict blocks binding that hypothesis;
 inspect and reject an invalid source with a reason or obtain new measurements, never hide disagreement.
 display(image_payload_or_PIL_or_array_or_text) returns evidence to your next turn.
 np (numpy), Image (PIL) are available. Use dir(api) to list all robot motion/observe primitives;
 never use world.append(kind='ActionRecord', ...)—action records are created only by calling api.*.
 api.observe() refreshes sensors without commanded motion.
 Motion: api.move_arm(position=[world_x,y,z]) or delta=[dx,dy,dz] in metres;
 api.set_eef_orientation(quaternion=[x,y,z,w]); api.set_gripper(closed=True|False);
 api.move_base(target_pose=[world_x,y,yaw_rad]); api.move_torso(target_position=metres).
 Reobserve and remeasure after motion when evidence is stale; inspect receipts before continuing.
 Existing collision and evidence gates remain authoritative. Prefer short bounded increments and
 verify measured state/contact/effect after actions. No simulator truth access is provided by SDK.
 Do not repeatedly reuse a rejected region. Old geometry requires revalidation after motion/contact.
 Return JSON {"code":"incremental Python cell", "summary":"brief intent"}.
 You may return {"code":"", "summary":"...", "finish":true} only after explicit task verification.
 Do not define run(api); execute incremental statements. Do not fabricate unavailable capabilities.
'''

SYSTEM_LOCALIZATION_ADDENDUM = '''
Scope is localization_only: stop after coarse localization is verified. Do NOT pursue contact
geometry certification (assess_geometry) or manipulation motions in this scope.
Once bind_target succeeds on a visually reviewed clean part mask, call plan.tick('locate',
{'target_ref': binding['target_ref']}). The runtime stops when that evidence verifies the stage;
no additional finish turn or contact certification is required.
Check segment() mask_quality.touches_prompt_box_edges against the actual raw/mask boundaries.
This flag alone does not prove clipping. A partial visible surface may support coarse localization.
'''

SYSTEM_R7 = '''
Use Python to preserve the task-to-interaction-role chain. Before binding, set the subgoal roles:
 plan.bind_roles('locate', {'object':hyp['payload']['object'], 'part':hyp['payload']['part'],
     'hypothesis_id':hyp['id'], 'interaction':'describe intended physical interaction',
     'purpose':'why this part is needed next'}, reason='cite visual support and counterevidence')
 bind_target requires subgoal_id='locate', part_role=the SAME planned part, hypothesis_id=hyp['id'].
 Review also requires identity_evidence, part_relationship, alternatives (plausible competing regions
 and why rejected), remaining_uncertainties (list). These are hypotheses, never ground truth.
For pulling a door with its handle, localizing door glass does not localize the handle.
Explain another interaction strategy explicitly if it uses another part. A flat table near a faucet
is not its control lever; depth and a fitted normal cannot establish identity or part ownership.
Unknown identity/ownership: do not bind. Inspect the parent object AND candidate part together.
perception.inspect_target(region_id=...,parent_box=[original pixel xyxy],position=[...]) displays
actual mask with parent context and point projection. display it before binding.
perception.diagnose(region_id=...,position=[...]) returns structured projection flags.
perception.measure returns matching points and source_pixels arrays. Use numpy to project/filter
supported points; the centroid can land in a hole. Never guess world coordinates to bypass a fault.
A repeated rejected binding with identical sources/arguments is cached; compute new evidence or
parameters instead of replaying the cell. Motion failures can be partial: inspect actual receipts.
world.query(kind='ActionRecord',record_id=...) gives the full record;
world.execution(round_number=...) gives prior code and full output. Summaries are not full evidence.
SAM touching a prompt box does not prove clipping; inspect raw boundaries. Partial visible surfaces
can support coarse localization; they do not prove complete part geometry or contact readiness.
'''

SYSTEM_INTERACTION_ADDENDUM = ''' 
Full interaction scope:
 perception.assess_geometry(target_ref=...,interaction_axis=[...]) compares current measured normal,
 surface quality and independent depth support, recording unresolved conditions. A geometry check
 never proves semantic identity, physical contact or task effect. Do not invent an axis from task names.
 For reviewed target geometry: api.move_arm(target_ref=...),
 api.set_eef_orientation(target_ref=...), api.compliant_contact(target_ref=...,intent='engage').
'''


def content_image(payload):
    return dict(type='image_url', image_url=dict(url='data:'+payload['mime']+';base64,'+payload['data']))


from embodied_cap_harness.runtime.context_projection import record_summary, project_messages


class ContextBudgetExceeded(RuntimeError):
    pass


def run_coding(harness, api, final, path):
    final.update(architecture='persistent_coding_agent', policy_isolation='persistent_process')
    api.active_node_type = None
    api.active_node_id = 'coding'
    task_instruction=harness.instruction
    if hasattr(getattr(harness,'env',None),'get_ep_meta'):
        task_instruction=harness.env.get_ep_meta().get('lang') or task_instruction
    api.active_node_goal = task_instruction
    api.require_stage_contract=True
    api.camera_mounts = harness._camera_mounts()
    api.record = lambda row: None
    api.frame_count = lambda: harness.frame_count
    workbench = Workbench(api, path/'workbench')
    evaluator=None
    if getattr(harness,'offline_evaluation',False):
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'scripts'))
        from offline_acceptance import Recorder
        evaluator=Recorder(harness);api.evaluation_capture=evaluator.capture
    system_prompt = SYSTEM + SYSTEM_R7 + (SYSTEM_LOCALIZATION_ADDENDUM if harness.localization_only else SYSTEM_INTERACTION_ADDENDUM)
    messages = [dict(role='system', content=system_prompt),dict(role='user',content=json.dumps(dict(
        task=task_instruction,user_instruction=harness.instruction,scope=final['scope'])))]
    model = getattr(harness, 'coding_model', None) or 'qwen3.8-flash'
    client = getattr(harness, 'coding_model_client', None)
    def request(context=None):
        if context is None:
            request_messages,trace=project_messages(messages)
            final.setdefault('context_projections',[]).append(trace)
            workbench.presented_regions=set(trace.get('visible_region_ids',[]))
            if trace.get('estimated_tokens',0)>30000:
                raise ContextBudgetExceeded('required visual/context evidence exceeds conservative budget; no camera or active mask silently removed')
        else:request_messages=context
        if client is not None:
            return client(request_messages)
        mailbox=os.environ.get('HARNESS_MODEL_MAILBOX')
        if mailbox:
            from embodied_cap_harness.runtime.model_mailbox import request as mailbox_request
            body=mailbox_request(mailbox, dict(model=model,messages=request_messages,max_tokens=6000,
                enable_thinking=False,response_format={'type':'json_object'}),
                seconds=float(os.environ.get('HARNESS_MODEL_WAIT_SECONDS','600')))
            if 'error' in body:raise RuntimeError('local_model_relay:'+body['error'])
            final.setdefault('model_usage',[]).append(body.get('usage'))
            return body['content']
        from embodied_cap_harness.planning.llm_planner import API
        from embodied_cap_harness.runtime.credentials import model_key
        from embodied_cap_harness.runtime.model_client import complete
        payload=dict(model=model,messages=request_messages,max_tokens=6000,
            response_format={'type':'json_object'},enable_thinking=False)
        body=complete(API,model_key(),payload,final.setdefault('model_attempts',[]))
        usage=body.get('usage') or {}
        final.setdefault('model_usage',[]).append(usage)
        if usage.get('prompt_tokens',0)>30000:
            raise ContextBudgetExceeded('provider prompt_tokens exceeds frozen 30000 target; response not executed')
        return body['choices'][0]['message']['content']
    workbench.semantic_client=request
    workbench.semantic_model_version=model
    session = CodingSession(workbench.handle, seconds=float(os.environ.get('HARNESS_POLICY_MAX_SECONDS','300')),
        journal=getattr(api,'execution_journal',None))
    last_sent_obs_ids = None
    last_error_sig = None
    recent_cells = []
    try:
        harness._round_observation(api.ctx, 1)
        for turn in range(1, harness.max_rounds+1):
            folder = path/f'round_{turn:03d}'
            folder.mkdir(exist_ok=True)
            harness.round_dir = folder
            current = harness.world.latest_observations()
            if evaluator:evaluator.capture()
            cur_obs_ids = tuple(f.observation_id for f in current)
            obs_changed = cur_obs_ids != last_sent_obs_ids
            robot_state=workbench.call('world','robot')
            robot_summary={k:robot_state[k] for k in ('robot_step','eef_position','eef_quaternion',
                'eef_speed_m_s','gripper_aperture','base_pose','torso_position') if k in robot_state}
            ctx_payload = dict(
                task=task_instruction, user_instruction=harness.instruction, scope=final['scope'],
                observations=[dict(observation_id=f.observation_id,camera_id=f.camera_id,
                    step=f.step,timestamp=f.timestamp,height=f.depth.shape[0],width=f.depth.shape[1]) for f in current],
                observations_unchanged=not obs_changed,
                robot=robot_summary, camera_mounts=api.camera_mounts,
                search_memory=record_summary(harness.world.episode_records.query('SearchRecord'), limit=8),
                execution_history=record_summary(harness.world.episode_records.query('ActionRecord'), limit=6),
                target_hypotheses=record_summary(harness.world.episode_records.query('ObjectHypothesis'), limit=8),
                measurements=record_summary(harness.world.episode_records.query('Measurement'), limit=8),
                rejection_memory=[dict(record_id=i,reason=reason) for i,reason in list(harness.world.episode_records.invalid.items())[-12:]],
                stage_plans=record_summary(harness.world.episode_records.query('PlanRecord'), limit=1),
                recent_python_cells=recent_cells[-5:])
            context = [dict(type='text', text=json.dumps(ctx_payload, default=str))]
            for frame in current:
                context.append(dict(type='text',text='CURRENT '+frame.camera_id+' '+frame.observation_id))
                context.append(content_image(image_payload(frame.rgb)))
            last_sent_obs_ids=cur_obs_ids
            messages.append(dict(role='user', content=context))
            try:raw=request()
            except ContextBudgetExceeded as error:
                final.update(status='context_budget_exceeded',budget_error=str(error));break
            harness._json(folder/'model_response.json',raw)
            protocol_error=None
            try:
                reply = json.loads(raw) if isinstance(raw,str) else raw
                if not isinstance(reply,dict) or not isinstance(reply.get('code'),str):
                    raise ValueError('Return code as an incremental Python string; an empty string is allowed for uncertainty. Do not return a task graph instead of code.')
            except (ValueError,TypeError) as error:
                protocol_error=str(error)
                reply=dict(code='',summary='model protocol correction required')
            messages.append(dict(role='assistant',content=raw if isinstance(raw,str) else json.dumps(raw)))
            (folder/'cell.py').write_text(reply['code'],encoding='utf8')
            result = dict(ok=False,error=protocol_error,displays=[]) if protocol_error else session.execute(reply['code'])
            err_sig = None if result['ok'] else (result.get('error') or '').strip().splitlines()[-1][:200]
            if err_sig and err_sig == last_error_sig:
                result['repeated_failure_warning'] = (
                    'Same error repeated on consecutive turns. Do NOT resubmit identical arguments; '
                    'inspect the diagnostic fields, pick a clean interior point from measure()["points"], '
                    'adjust the prompt box, or move for a clearer viewpoint.')
            last_error_sig = err_sig
            result['evidence_progress']={kind:len(harness.world.episode_records.query(kind))
                for kind in ('ObjectHypothesis','Measurement','SearchRecord','ActionRecord','PlanRecord')}
            if harness.localization_only and not result['evidence_progress']['Measurement']:
                result['remaining_requirement']='No measured target geometry exists. Hypothesis text is not localization. Use available perception/geometry tools or explain missing evidence.'
            missing=[]
            if not result['evidence_progress']['PlanRecord']:
                missing.append('No stage/subgoal plan recorded. Define and maintain the current subgoal and its verification conditions.')
            else:
                latest_plan=harness.world.episode_records.query('PlanRecord')[-1]['payload'].get('records',{})
                if not latest_plan or not all(r.get('status')=='completed' for r in latest_plan.values()):
                    missing.append('Executable subgoals are not all verified complete; use plan.tick and its actual condition results, not a completion declaration.')
            if harness.localization_only:
                if not result['evidence_progress']['ObjectHypothesis']:
                    missing.append('No object/part hypothesis linked to observations.')
                from embodied_cap_harness.perception.target_measurements import resolve_measurement
                ready=[]
                for target_ref in harness.world.target_measurements:
                    measured=resolve_measurement(harness.world,target_ref)
                    stage=harness.world.target_measurements[target_ref].get('semantic_evidence',{}).get('subgoal_id')
                    if workbench.call('world','target_status',target_ref=target_ref,subgoal_id=stage)['verdict']=='true':
                        ready.append(target_ref)
                result['reviewed_target_refs']=ready
                if not ready:
                    missing.append('No reviewed measured target binding. A segmentation or centroid alone is not accepted localization.')
            result['displayed_region_ids']=list(dict.fromkeys(item.get('region_id') for item in result.get('displays',[]) if item.get('region_id')))
            result['remaining_requirements']=missing
            recent_cells.append(dict(round=turn,summary=reply.get('summary',''),
                code=reply['code'][:900],ok=result['ok'],stdout=result.get('stdout','')[:400],
                error=(result.get('error') or '')[-500:],evidence_progress=result['evidence_progress']))
            harness._json(folder/'cell_result.json',result)
            feedback = [dict(type='text',text=json.dumps({k:v for k,v in result.items() if k!='displays'}))]
            for item in result.get('displays',[]):
                feedback.append(content_image(item) if item['type']=='image' else dict(type='text',text=item['text']))
                if item['type']=='image' and item.get('region_id') in workbench.regions:
                    workbench.presented_regions.add(item['region_id'])
            messages.append(dict(role='user',content=feedback))
            harness._json(path/'conversation.json',messages)
            harness.world.save(path/'world')
            final['rounds'].append(dict(round=turn,code_ok=result['ok'],summary=reply.get('summary','')))
            if not harness.localization_only:
                final['success'] = bool(harness.env._check_success())
            if final['success']:
                final['status'] = 'success'
                break
            if harness.localization_only and result['ok'] and not missing:
                final['status']='localization_stage_verified'
                break
            if reply.get('finish') and result['ok'] and not missing:
                final['status'] = 'agent_finished_unverified'
                break
        else:
            final['status'] = 'decision_budget_exhausted'
    finally:
        session.close()
        if evaluator:
            try:
                audit=evaluator.finish(workbench,path,agent_closed=session.closed)
                final['independent_evaluation']=dict(
                    all_bindings_pass=audit['all_bindings_pass'],false_release_count=audit['false_release_count'],
                    unreviewed_binding_ids=audit['unreviewed_binding_ids'],review='independent_truth/review.json')
                final['independent_localization_passed']=bool(audit['all_bindings_pass'] and
                    final.get('status')=='localization_stage_verified')
            except Exception as error:
                final['independent_evaluation']=dict(status='unknown',error=type(error).__name__+': '+str(error))
                final['independent_localization_passed']=False
        usages = [u for u in final.get('model_usage', []) if isinstance(u, dict)]
        if usages:
            final['token_usage_summary'] = dict(
                calls=len(usages),
                max_prompt_tokens=max(int(u.get('prompt_tokens', 0)) for u in usages),
                total_prompt_tokens=sum(int(u.get('prompt_tokens', 0)) for u in usages),
                total_tokens=sum(int(u.get('total_tokens', 0)) for u in usages),
            )
        # A model/worker interruption must retain the latest evidence, not only
        # the checkpoint from the previous successful coding cell.
        harness._json(path/'conversation.json',messages)
        harness.world.save(path/'world')

