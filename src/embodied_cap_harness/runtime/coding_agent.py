"""Incremental multimodal coding loop. No mandatory boxes or search-state schema."""
import json
import os
import re
import hashlib
import time
from dataclasses import asdict
from pathlib import Path

from embodied_cap_harness.runtime.coding_session import CodingSession
from embodied_cap_harness.runtime.workbench import Workbench, image_payload


SYSTEM = '''You are an embodied Coding Agent working incrementally in ONE persistent Python session.
Prebound globals: world, perception, api, plan, Subgoal, EpisodePlan, np, Image, display.
No external embodied_agent SDK exists. Do not import it, recreate the plan, repeat successful
setup, or spend rounds on dir(). Read actual previous results and current plan before acting.
Task -> fact-based subgoals -> executable state machines; Python performs analysis and local
feedback. VLM chooses goals, identities, uncertainty and recovery. Do not fabricate coordinates,
evidence or unavailable capabilities. Unknown is a normal result and must not become success.
Output a single `SUMMARY: <brief intent>` line followed by ONE fenced ```python ... ``` block of
incremental Python statements (do NOT wrap Python inside a JSON string; do not define run(api)).
If needed evidence cannot be obtained, add `STOP_REASON: <concrete unresolved evidence and why>`
outside the code block (an empty ```python``` block is allowed); this exits UNVERIFIED with missing
conditions preserved and never declares success. If a required part is occluded or too small/far in
fixed views, execute a short bounded observation motion (`api.move_arm` / `api.move_base` /
`api.move_torso`) with a `SearchRecord` stating what question it answers, then inspect the new views
instead of repeating crops.

PLAN. Global plan is already initialized with measured-world clock, evidence validation and logging.
Minimal example (adapt goal/roles; not a required task template):
 plan.add('locate', Subgoal(goal='identify the required part and measure usable geometry',
   precondition=lambda c:world.observation_status(), roles={},states={'unconfirmed':None},
   initial='unconfirmed',verify=lambda c:world.target_status(target_ref=c.get('target_ref'),subgoal_id='locate'),
   recovery=lambda c,e:'needs_planning'))
Conditions return {verdict:'true'|'false'|'unknown',reason:str,evidence:[{kind:str,value:any}]}.
Use fact states, not a state per crop/calculation. None bodies wait while analysis cells gather evidence.
plan.add(uid, Subgoal(...)); plan.snapshot(); plan.tick(uid,context); plan.cancel(uid,reason);
plan.revise(uid,new_Subgoal,reason); plan.implement(uid,state,handler,reason).
Subgoal fields: goal,precondition,roles,states,initial,verify,recovery,dependencies=(),parent=None,
timeout=60.,transitions={(source,event):target},terminal=('done',).
State callables take context and return condition plus event; recovery takes (context,error) and
returns state, 'failed' or 'needs_planning'. Transitions must reference declared states/terminal.
Reaching terminal or issuing an action NEVER proves success: verify must cite current evidence.
Evidence kinds: observation -> actual observation ID; measurement/hypothesis/action/plan -> integer
ledger record ID. Never use a string measurement_id as a ledger ID. Do not serialize callables.

WORLD. world.latest_observations(); world.observation(observation_id=...) -> RGB, depth, projection,
calibration and state. world.robot(); world.observation_status(); world.clock();
display(observation) shows clean RGB; np.asarray(observation['rgb']) returns its HxWx3 uint8 pixels.
Image wire payloads also remain displayable and source metadata is retained. Do not cast the whole observation dict.
world.query(kind='Measurement'|'ObjectHypothesis'|'SearchRecord'|'ActionRecord'|'PlanRecord',record_id=...);
world.get_hypothesis(name=...); world.execution(round_number=...) -> prior code and complete result.
world.query returns a LIST; world.get_hypothesis returns ONE record dict or None.
world.append(kind=...,payload={...},observation_ids=[...],supersedes=old_integer_id) returns id/record_id,
payload and observation_ids. world.reject(record_id=...,reason=...). Raw records remain queryable.
ObjectHypothesis includes name, object, part, uncertainties and visible supporting/counterevidence.
Labels/associations are revisable hypotheses, not facts. PlanRecord is separate from measurement.
Never append ActionRecord or runtime-authored binding records yourself.

SEARCH. Use ALL current cameras; compare plausible parents and required parts before committing.
Task expectations, proximity, depth consistency and reachability do not prove identity.
Before committing to a target ObjectHypothesis, call perception.describe_scene() first to get a
task-free inventory: DICT {'hypotheses':[record,...]}; each record has integer id, payload
{label,mounting_location,camera_id,visible_features,box_normalized_999}, observation_ids.
It supplies unverified opinions, not targets or a second plan. Inspect discriminating clean parent
crops (e.g. mounting location and control hardware) to rule out look-alike appliances/fixtures.
Target visible -> identity/part/geometry checks; absent but clue -> directed observation;
absent without clue -> explore using current-episode search/failed areas. Do not invent a bbox.
Record observation question, attempted motion, result and unresolved issue in SearchRecord.
Observation motions are allowed in localization_only to clear occlusion or improve small/far views.
Do not repeatedly segment the same occluded background. Crops are not new physical viewpoints.

IMAGES. Qwen grounding uses [0,999], NOT pixels. Explicitly convert:
perception.to_pixels(observation_id=...,box=[x1,y1,x2,y2],coordinate_space='normalized_999').
This returns a coordinate-description DICT: coords=perception.to_pixels(...); pixel_box=coords['box'].
Pass pixel_box (a list), never the whole coords dict, to crop/segment.
perception.crop(observation_id=...,box=[...],scale=1..4,coordinate_space='original_pixels').
Crop output includes original_box,image_size,pixel_to_original affine. Never use crop-local
coordinates as original coordinates. Keep clean raw RGB accessible; overlays are additional evidence.
SAM green tint, boxes, labels and colored markers are artificial annotations, never object color
or identity evidence. Judge material, color and part ownership in the CLEAN RGB panel. Repeated
identical crops contain no new evidence: inspect missing information and change analysis or physical
view when necessary; do not spend rounds expecting repeated enlargement to reveal occluded parts.
perception.segment(observation_id=...,box=[...],label=...,coordinate_space='original_pixels',candidate_index=i).
SAM uses BOX prompts: label is metadata, not a semantic detector. display(result) shows actual mask,
parent detail and alternative candidate_gallery. Scores do not prove part identity. Another candidate
with SAME frame/box reuses cached inference. Inspect a selected mask in a later turn before binding.
candidate_gallery compares identical source-local crops; candidate_summaries supplies numeric support,
not identity. A default highest-score selection is just a proposal: compare alternative boundaries
against CLEAN RGB before committing. A tight box can omit the visible part or SAM can include adjacent
body/background even with a correct box. If no candidate isolates the required part, revise the prompt,
compute a source-linked region, or obtain a checked new physical view. Do not call a cached re-query
new evidence. Explain which visible feature distinguishes the required part and what remains unknown.
Check actual mask, parent relationship and contamination. >5% robot pixels blocks binding. Prompt
edge contact is only a hint, not proof of clipping; partial visible surfaces can support coarse use.

GEOMETRY. perception.measure(region_id=...) -> points,source_pixels,centroid,normal,principal_axis,
frame='world',observation_ids,record_id,quality {valid_depth_fraction,area_pixels,median_depth_m,
self_overlap_fraction,uncertain_fraction,plane_rms_m,point_count,crossview_support}.
Centroid is not a contact point and may project into holes. Use actual supported points and diagnostics.
Small/far masks (<400px, >1.2m) require independent multi-view depth support or a better physical view.
perception.triangulate(observation_ids=[...],pixels=[[u,v],...]);
perception.intersect_plane(observation_id=...,pixel=[u,v],normal=[...],offset=...,plane_record_id=...);
perception.compare_measurements(record_ids=[...],hypothesis_id=...,point_description='same physical point',tolerance_m=.02).
Establish SAME physical point before comparing. Known occluded/robot/uncertain pixels cannot be visible
correspondences. Missing depth is not confirmed depth. Ray-plane authorization requires a measured
plane and independent support. Conflicts remain source-linked and block the hypothesis; resolve with
new evidence/reject invalid sources, never silently average. Geometry_record_id can cite supported
alternative measurement when mask depth is missing; runtime recomputes and checks it.
Binding returns target_ref and integer record_id, initially observation/coarse_approach only. It does
not certify contact or task effect. After robot/object motion, old geometry is historical: remeasure
new frames, revise hypothesis with supersedes=old_id. To preserve same instance, bind with
previous_target_ref=old_ref and review.same_instance_as_previous=True; runtime checks continuity.

MOTION. api.observe() refreshes sensors; api.move_arm(position=[world x,y,z] or delta=[dx,dy,dz]);
api.move_base(target_pose=[world x,y,yaw]); api.move_torso(target_position=metres);
api.set_eef_orientation(quaternion=[x,y,z,w]); api.set_gripper(closed=True|False).
Before moving, inspect world.robot() (includes torso_limits, base_forward_xy, base_left_xy) and test
candidate observation moves with read-only world.check_arm_path(position=... or delta=...) and
world.check_base_path(target_pose=... or local_delta=[forward,left,dyaw]). If an arm path is
'unknown', move to its clear_prefix_point and api.observe(), or rotate the wrist with
api.set_eef_orientation to scan unknown space before translating.
Use short bounded movements and inspect real request/actual state/partial failure receipts. No action
or uncertain cell is automatically replayed. Cancellation/collision/evidence gates remain authoritative.
Observation-only scope forbids contact/gripper interaction. Closing a gripper is not proof of grasp;
reaching a point is not proof of task effect. Query new evidence after motion.
display(PIL_or_array_or_workbench_result_or_text) feeds evidence back to the same Agent.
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
Before writing code, world.describe_api() can confirm SDK shapes. get_hypothesis is dict/None.
Neutral inventory records have label/description, not a verified task object/part. After inspecting
current evidence, append your own ObjectHypothesis with name, object, part, uncertainties and actual
observation_ids; use its returned integer id. Do not treat a whole-fixture inventory label as a part.
After moving or choosing another camera, inspect NEW clean parent/part images. If supported,
append a revised ObjectHypothesis with current observation_ids and supersedes=old integer ID,
then plan.bind_roles to its object/part and new ID. Do not reuse old camera evidence for a new mask.
Read actual masks via region=perception.region(region_id=...); region['mask'] is a NumPy bool array.
World observation depth/self masks and measure source_pixels allow Python filtering and component checks.
If genuinely supported, perception.derive_region(source_region_id=...,mask=boolean_array,
derivation_method='describe computation',parameters={},reason='observed reason',purpose='coarse localization',
claimed_extent='visible_part' or 'partial_visible_part') creates a traced subset, never identity proof.
Display and inspect it in a later turn before binding. Keep parent/part identity evidence; no arbitrary
tiny mask or contact patch may masquerade as the part to improve purity. Prefer better SAM candidate,
box or physical viewpoint when boundaries are ambiguous. No task-specific pixel coordinates are supplied.
Use Python to preserve the task-to-interaction-role chain. Before binding, set the subgoal roles:
 plan.bind_roles('locate', {'object':hyp['payload']['object'], 'part':hyp['payload']['part'],
     'hypothesis_id':hyp['id'], 'interaction':'describe intended physical interaction',
     'purpose':'why this part is needed next'}, reason='cite visual support and counterevidence')
 bind_target requires subgoal_id='locate', part_role=the SAME planned part, hypothesis_id=hyp['id'].
 Example: binding=perception.bind_target(region_id=region['region_id'],hypothesis_id=hyp['id'],
     subgoal_id='locate',part_role=hyp['payload']['part'],position=measured_point,
     review={'verdict':'accepted','evidence':'cite the actually displayed source',
       'object_matches_task':True,'part_belongs_to_object':True,'mask_matches_part':True,
       'identity_evidence':'visible discriminating parent features',
       'part_relationship':'visible attachment to this parent',
       'alternatives':'competing objects/regions and counterevidence','remaining_uncertainties':[]})
 Review also requires identity_evidence, part_relationship, alternatives (plausible competing regions
 and why rejected), remaining_uncertainties (list). These are hypotheses, never ground truth.
For pulling a door with its handle, localizing door glass does not localize the handle.
If the required operable part (e.g. handle or lever) is occluded in one camera, switch to another
camera or move to clear occlusion—NEVER substitute non-operable parent surfaces (door glass, fixture
base, countertop). Check segment() mask_quality.connected_components and bbox_fill_ratio to spot
disconnected or bleeding mask pixels on thin parts and refine with a tighter box or derive_region.
perception.components(region_id=...,position=optional_world_point) reports source-linked 4-connected
regions and depth support. perception.region(region_id=...,include_components=True) exposes read-only
component_labels for NumPy. Choose evidence-supported subsets explicitly via derive_region, redisplay
and remeasure. Never assume the largest or point-containing component is the right part. Preserve
visible part extent; a tiny clean patch does not certify the full part. On stale_evidence inspect
currentness_diagnostic (age, current surface support, free-space conflict) and acquire the missing
evidence instead of replaying the same binding or replacing source IDs without visual review.
Explain another interaction strategy explicitly if it uses another part. A flat table near a faucet
is not its control lever; depth and a fitted normal cannot establish identity or part ownership.
Unknown identity/ownership: do not bind. Inspect the parent object AND candidate part together.
perception.inspect_target(region_id=...,parent_box=[original pixel xyxy],position=[...]) displays
actual mask with parent context and point projection. display it before binding.
The latest visual-review cell defines the active mask set. To compare masks, display them
together in one cell. An older region requires explicit redisplay before binding; its record
remains queryable but an old "seen before" does not authorize an unseen current selection.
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


def parse_agent_reply(raw):
    """Parse fenced Python reply (preferred) or legacy JSON/dict reply without auto-patching code."""
    if isinstance(raw, dict):
        if not isinstance(raw.get('code'), str):
            raise ValueError('Return SUMMARY: <intent> and a fenced ```python ... ``` block (or JSON with string code). Do not return a task graph instead of code.')
        return raw
    if not isinstance(raw, str):
        raise ValueError('Model reply must be a fenced Python string or dict.')
    fence = re.search(r'```(?:python|py)?[ \t]*\r?\n(.*?)```', raw, re.DOTALL)
    if fence is not None:
        code = fence.group(1)
        outside = (raw[:fence.start()] + '\n' + raw[fence.end():]).splitlines()
        summary = ''
        stop_reason = None
        finish = False
        for line in outside:
            s = line.strip()
            if s.upper().startswith('SUMMARY:'):
                summary = s.split(':', 1)[1].strip()
            elif s.upper().startswith('STOP_REASON:'):
                val = s.split(':', 1)[1].strip()
                if val and val.lower() not in {'none', 'null', 'false'}:
                    stop_reason = val
            elif s.upper().startswith('FINISH:'):
                finish = s.split(':', 1)[1].strip().lower() in {'true', '1', 'yes'}
        if not summary:
            non_empty = [ln.strip() for ln in outside if ln.strip()]
            summary = non_empty[0][:200] if non_empty else ''
        out = dict(code=code, summary=summary)
        if finish:
            out['finish'] = True
        if stop_reason:
            out['stop_reason'] = stop_reason
        return out
    parsed = json.loads(raw)
    if not isinstance(parsed, dict) or not isinstance(parsed.get('code'), str):
        raise ValueError('Return SUMMARY: <intent> and a fenced ```python ... ``` block (or JSON with string code). Do not return a task graph instead of code.')
    return parsed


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
    from .episode_trace import EpisodeTrace
    trace_log=EpisodeTrace(path/'trace')
    workbench.trace=trace_log
    if harness.world.evidence_root is None:harness.world.evidence_root=path/'world'
    harness.world.retain_episode_evidence()
    trace_log.write('episode.json',dict(task=task_instruction,scope=final['scope'],
        max_rounds=harness.max_rounds,explanation_kind='explicit model decision, not hidden reasoning'))
    trace_log.event('episode_started')
    evaluator=None
    if getattr(harness,'offline_evaluation',False):
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'scripts'))
        from offline_acceptance import Recorder
        evaluator=Recorder(harness);api.evaluation_capture=evaluator.capture
    from .sdk_contract import instructions
    system_prompt = SYSTEM + instructions() + SYSTEM_R7 + (SYSTEM_LOCALIZATION_ADDENDUM if harness.localization_only else SYSTEM_INTERACTION_ADDENDUM)
    messages = [dict(role='system', content=system_prompt),dict(role='user',content=json.dumps(dict(
        task=task_instruction,user_instruction=harness.instruction,scope=final['scope'])))]
    model = getattr(harness, 'coding_model', None) or 'qwen3.8-flash'
    final['coding_model']=model
    client = getattr(harness, 'coding_model_client', None)
    def request(context=None):
        started=time.monotonic();request_id=__import__('uuid').uuid4().hex
        if context is None:
            request_messages,trace=project_messages(messages)
            final.setdefault('context_projections',[]).append(trace)
            workbench.presented_regions=set(trace.get('visible_region_ids',[]))
            if trace.get('estimated_tokens',0)>30000:
                trace_log.request(request_id,dict(model=model,messages=request_messages,max_tokens=6000,
                    enable_thinking=False),'coding_agent',sent=False,projection=trace)
                raise ContextBudgetExceeded('required visual/context evidence exceeds conservative budget; no camera or active mask silently removed')
        else:request_messages=context
        payload=dict(model=model,messages=request_messages,max_tokens=6000,enable_thinking=False)
        purpose='coding_agent' if context is None else 'neutral_scene_description'
        if context is not None:payload['response_format']={'type':'json_object'}
        trace_log.request(request_id,payload,purpose,projection=trace if context is None else None)
        if client is not None:
            answer=client(request_messages)
            trace_log.response(request_id,dict(transport='injected_client',content=answer))
            return answer
        mailbox=os.environ.get('HARNESS_MODEL_MAILBOX')
        if mailbox:
            from embodied_cap_harness.runtime.model_mailbox import request as mailbox_request
            mb_payload=dict(model=model,messages=request_messages,max_tokens=6000,enable_thinking=False)
            if context is not None:
                mb_payload['response_format']={'type':'json_object'}
            body=mailbox_request(mailbox, mb_payload,
                seconds=float(os.environ.get('HARNESS_MODEL_WAIT_SECONDS','600')))
            trace_log.response(request_id,body)
            if 'error' in body:raise RuntimeError('local_model_relay:'+body['error'])
            final.setdefault('model_usage',[]).append(body.get('usage'))
            return body['content']
        from embodied_cap_harness.planning.llm_planner import API
        from embodied_cap_harness.runtime.credentials import model_key
        from embodied_cap_harness.runtime.model_client import complete
        payload=dict(model=model,messages=request_messages,max_tokens=6000,enable_thinking=False)
        if context is not None:
            payload['response_format']={'type':'json_object'}
        purpose='coding_agent' if context is None else 'neutral_scene_description'
        entry=dict(request_id=request_id,purpose=purpose,requested_model=model,
            estimate=trace if context is None else {'estimated_tokens':__import__('embodied_cap_harness.runtime.context_projection',fromlist=['estimate_tokens']).estimate_tokens(request_messages)['estimated_tokens']},
            status='pending',usage=None,cost='unknown_until_usage')
        final.setdefault('model_requests',[]).append(entry)
        try:
            body=complete(API,model_key(),payload,final.setdefault('model_attempts',[]),request_id=request_id,purpose=purpose,trace=trace_log)
        except BaseException as error:
            entry.update(status='failed',error_type=type(error).__name__,elapsed_seconds=time.monotonic()-started)
            raise
        usage=body.get('usage') or {}
        final.setdefault('model_usage',[]).append(usage)
        choice=body['choices'][0]
        entry.update(status='received',provider_request_id=body.get('id'),reported_model=body.get('model'),
            usage=usage,cost='known_from_usage' if usage else 'unknown_until_usage',
            finish_reason=choice.get('finish_reason'),elapsed_seconds=time.monotonic()-started)
        if usage.get('prompt_tokens',0)>30000:
            raise ContextBudgetExceeded('provider prompt_tokens exceeds frozen 30000 target; response not executed')
        if choice.get('finish_reason')=='length':
            return dict(code='',summary='Model output limit reached; no incomplete cell executed. Query existing Python/world state and write a shorter incremental cell.')
        return choice['message']['content']
    workbench.semantic_client=request
    workbench.semantic_model_version=model
    workbench.require_scene_inventory=bool(getattr(harness,'require_scene_inventory',getattr(harness,'env',None) is not None))
    session = CodingSession(workbench.handle, seconds=float(os.environ.get('HARNESS_POLICY_MAX_SECONDS','300')),
        journal=getattr(api,'execution_journal',None))
    last_sent_obs_ids = None
    last_error_sig = None
    recent_cells = []
    try:
        harness._round_observation(api.ctx, 1)
        for turn in range(1, harness.max_rounds+1):
            trace_log.round_id=turn
            trace_log.event('round_started')
            folder = path/f'round_{turn:03d}'
            folder.mkdir(exist_ok=True)
            harness.round_dir = folder
            current = harness.world.latest_observations()
            trace_log.sync_world(harness.world)
            trace_log.write(f'rounds/{turn:04d}/observations.json',[
                dict(observation_id=f.observation_id,camera_id=f.camera_id,step=f.step,timestamp=f.timestamp,
                     rgb=f.rgb,depth=f.depth,world_to_pixel=f.world_to_pixel,
                     self_mask=f.self_mask,uncertain_mask=f.uncertain_mask) for f in current])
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
                reply = parse_agent_reply(raw)
            except (ValueError,TypeError) as error:
                protocol_error=str(error)
                reply=dict(code='',summary='model protocol correction required')
            trace_log.round_output(turn,raw,reply)
            messages.append(dict(role='assistant',content=raw if isinstance(raw,str) else json.dumps(raw)))
            (folder/'cell.py').write_text(reply['code'],encoding='utf8')
            record_start=len(harness.world.episode_records.rows)
            workbench.current_cell=dict(round=turn,code_sha256=hashlib.sha256(reply['code'].encode()).hexdigest())
            result = dict(ok=False,error=protocol_error,displays=[]) if protocol_error else session.execute(reply['code'],cell_id=turn)
            committed=harness.world.episode_records.rows[record_start:]
            result['cell_commit']=dict(rolled_back=False,records=[dict(id=r['id'],kind=r['kind']) for r in committed],
                action_record_ids=[r['id'] for r in committed if r['kind']=='ActionRecord'],
                recovery='Query existing state and revise incrementally; never replay this cell automatically.')
            err_sig = None if result['ok'] else (result.get('error') or '').strip().splitlines()[-1][:200]
            if err_sig and err_sig == last_error_sig:
                code=(result.get('diagnostic') or {}).get('failure_code')
                if result.get('failure_phase')=='compile':
                    result['repeated_failure_warning']='Same compile error repeated. No code in this cell ran. Inspect the exact syntax line and return complete Python; do not repeat the broken print/string or reinitialize previous successful work.'
                elif code=='box_out_of_bounds':
                    result['repeated_failure_warning']='Same coordinate failure repeated. Read image_size, maximum_edges, source_box and offending_fields. Inspect the source or coordinate_view; crop pixels need their affine transform. Do not resubmit the same out-of-bounds box or guess a replacement target.'
                else:
                    result['repeated_failure_warning']='Same error repeated. Inspect its diagnostic and actual committed state via world.execution/plan.snapshot. Change the unresolved evidence or code; do not replay unchanged arguments or prior motion.'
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
            trace_log.write(f'rounds/{turn:04d}/execution.json',result)
            trace_log.write(f'rounds/{turn:04d}/record_delta.json',dict(rows=committed,
                invalid=harness.world.episode_records.invalid))
            for row in committed:
                if row['kind']=='ActionRecord':trace_log.append('actions.jsonl',row)
            trace_log.sync_world(harness.world)
            feedback = [dict(type='text',text=json.dumps({k:v for k,v in result.items() if k!='displays'}))]
            for item in result.get('displays',[]):
                if item['type']=='image' and item.get('kind'):
                    feedback.append(dict(type='text',text=json.dumps(dict(image_evidence_kind=item['kind'],
                        region_id=item.get('region_id'),history_access='world.execution'))))
                feedback.append(content_image(item) if item['type']=='image' else dict(type='text',text=item['text']))
                if item['type']=='image' and item.get('region_id') in workbench.regions:
                    workbench.presented_regions.add(item['region_id'])
            messages.append(dict(role='user',content=feedback))
            trace_log.write(f'rounds/{turn:04d}/feedback.json',feedback)
            trace_log.event('round_finished',ok=result['ok'])
            harness._json(path/'conversation.json',messages)
            harness.world.save(path/'world')
            final['rounds'].append(dict(round=turn,code_ok=result['ok'],summary=reply.get('summary','')))
            if trace_log.recording_failure is not None:
                final['status']='evidence_trace_incomplete'
                break
            if not harness.localization_only:
                final['success'] = bool(harness.env._check_success())
            if final['success']:
                final['status'] = 'success'
                break
            if harness.localization_only and result['ok'] and not missing:
                final['status']='localization_stage_verified'
                break
            if result['ok'] and isinstance(reply.get('stop_reason'),str) and reply['stop_reason'].strip():
                final.update(status='agent_stopped_unverified',stop_reason=reply['stop_reason'][:1200],
                    unresolved_requirements=missing)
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
        trace_log.sync_world(harness.world)
        import sys
        active_error=sys.exc_info()[0]
        if trace_log.audit()['pending_rounds']:
            trace_log.event('round_aborted',status=final.get('status'),
                            error_type=active_error.__name__ if active_error else None)
        trace_log.event('episode_closed',status=final.get('status'),
                        error_type=active_error.__name__ if active_error else None)
        trace_log.write('result.json',final)
        final['trace_integrity']=trace_log.audit()
        trace_log.write('integrity.json',final['trace_integrity'])
        if (not final['trace_integrity']['assets_complete'] or final['trace_integrity']['pending_tools']
                or final['trace_integrity']['pending_attempts'] or final['trace_integrity']['pending_writes']
                or final['trace_integrity']['failed_tool_records'] or final['trace_integrity']['recording_failure']):
            final['status']='evidence_trace_incomplete'
            final['independent_localization_passed']=False
        trace_log.write('result.json',final)

