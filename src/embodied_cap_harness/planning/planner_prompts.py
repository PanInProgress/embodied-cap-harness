"""Typed-node planning and policy templates using one runtime API contract."""
from string import Template
import json
from embodied_cap_harness.contracts.api_contract import render

REPAIR=Template("""Repair the full response. Error: $error
Previous response: $response
Return ONE JSON OBJECT, never a list or markdown. Preserve completed nodes and measured outputs.
For policy validation errors fix EVERY listed return branch, including input checks
that may be unreachable in this run. A correct final return does not repair earlier
missing fields. needs_recovery requires recovery_need={"kind":"new_view"} on EACH
needs_recovery return; missing upstream inputs should use needs_planning instead.
Do not replace missing evidence with invented success.""")

COMMON="""You control a RoboCasa robot through a typed CaP Harness.
Execution feedback distinguishes capability_missing, evidence_insufficient,
identity_unresolved, planning_or_input_failure and execution_unconfirmed.
World geometry and history are evidence, not current motion permission.
Positions are WORLD metres, angles radians, quaternions xyzw.
The runtime owns every primitive servo loop and revalidates current geometry.
Do not access simulator, filesystem, network, imports, or private attributes.
Image labels carry observation IDs. Never reuse an old literal ID after movement.
VLM+SAM localization uses a PINNED observation. resolve_target blocks for its
result; request_target + wait_target is the optional asynchronous path.
localized means a 3-D measurement exists; association may still be unassociated
or ambiguous. Do not invent part_id or discard valid measurement merely because
persistent association failed. Pass target_ref to motion; do not copy coordinates.
Target refs expire or become unsupported; obtain fresh evidence then replan remaining motion.
Do not infer attachment from gripper closure or task completion from EEF position.
A backend error is not object absence. Stop/replan on unavailable backend.
Each node policy is a complete bounded stage, not a single primitive wrapper.
At most 24 primitive calls and 6 recognition requests per policy. Exploration may
use up to six checked 60-degree base rotations, stopping on any refused motion.
Use wait_target(request_id,timeout=...) rather than busy loops or duplicate requests.
Do not issue conflicting motions while a measurement needed for that motion is pending.
Return policy_python defining run(api), with optional helpers and bounded loops.
Return status done/blocked/needs_recovery/needs_planning/abort, reason_code, reason,
outputs, evidence_ids, partial_effect, and recovery_need when appropriate.
recovery_need MUST be an object, for example {"kind":"new_view"}, never a string.
Include it on EVERY needs_recovery return branch, including invalid-input branches.
Public records support result.get("reason", "unknown") and public getattr;
private/dynamic introspection is forbidden. Prefer .get for optional fields.
done is subject to independent runtime acceptance; never mark graph nodes completed yourself.
Only request graph revision for a semantic change, missing capability, unresolved identity,
or exhausted bounded recovery. Ordinary servo replanning stays in primitives.
"""
CONTEXT=Template(COMMON)

NODE_SCHEMA="""Each task node has id, type, goal, depends_on, inputs, outputs, acceptance.
type is locate/act/recover/terminate. inputs maps names to upstream node IDs/fields.
outputs lists output field names. acceptance is {"kind":..., optional conditions}.
Kinds: target_localized (locate), preapproach/contact/drawer_motion/follow/release (act),
recovery_resolved or target_localized or preapproach (recover), task_complete (terminate).
recovery_resolved MUST declare condition="target_evidence" or "approach_path";
call verify_recovery with the SAME condition. Valid target evidence alone cannot
certify that a blocked path has become executable.
The final terminate node must depend transitively on all required nodes.
Do not add speculative recovery nodes to the required path: insert a recover node only
when a measured blocker requires it, then put it before the blocked node and revalidate.
Recovery completion requires a fresh verifier, never the model's own claim.
If the blocked locate is not completed yet, a preceding recover node must depend
only on already completed prerequisites, never on that same pending locate.
Completed nodes cannot be selected or edited. If a completed locate's output
needs refreshing, insert a NEW pending recover node with a new unique ID; never
select the completed locate node again. Connect the blocked act node to that
recover node and wire its target_ref input to the recover node's fresh output.
Legacy supplied graphs may use acceptance strings: preserve supplied nodes exactly
until actual feedback justifies changing pending nodes.
"""

VISUAL_SEARCH="""VISUAL SEARCH for BOTH locate and recover policies:
Runtime SearchSession.progress is the authoritative phase and persistent budget.
FIRST inspect current views and call find_target with the exact query; if a useful
current view exists, prefer resolve_target BEFORE any motion. Preserve the task
entity disambiguators and requested interaction part in a query <=120 characters.
State the missing evidence, intended view change, and what it should disambiguate
in decision_summary. A new observation ID or successful rotation is NOT localization.
After ONE executed viewpoint motion, capture the useful current view and run
resolve_target on that CURRENT observation before another motion. The runtime
refuses a second motion while recognition is outstanding. If your policy ends
early, it may complete that recognition using your remembered exact query.
Read progress.missing_evidence and progress.attempts on resumption. Choose a view
that addresses identity/occlusion/depth failure; do not keep rotating without
testing the target. Negative recognition applies only to the evaluated view.
Budgets persist across planner rounds for the same node. budget_exhausted is a
search limit, NOT an inference backend failure. Do not rename nodes to reset it.
The runtime may return target_localized with a verified TargetRef after grounding;
do not replace it with copied coordinates or an unverified neighbouring part.
Do NOT claim search_views_ready merely to show the same view again.
FIRST use the task and images to decide where the TARGET ENTITY is, not merely
which similar knob is visible. State the visual clue and intended observation
direction in decision_summary, then write a COMPLETE stage policy.
Never confuse base xyz height with yaw. Read observe().base_pose=[x,y,yaw_rad].
For relative rotation copy the actual current x/y and add the chosen angle to yaw.
Two alternatives, selected by YOU from the scene:
A. Target region visible: choose a directed viewpoint adjustment to expose the
actual task object's interaction part. If below frame, change viewing elevation
or position; do not blindly yaw the wrist or select a neighbour's visible knob.
B. No useful clue: choose ONE checked observation motion using current x/y and
an evidence-directed angle. Read base_pose from observe() each time. Recognize
before selecting another view; this is not a fixed six-turn recipe.
After EACH successful motion call capture_view(camera_id=...,note=...). Capture
the main view, not a wrist image unless the wrist is the intended search camera.
Use camera_mounts ancestor chains to select the joint that ACTUALLY moves it.
Do not silently assume the command achieved its intended heading; capture_view
records actual calibration, pose and optical axis. Stop a refused sweep and report
its actual blocker rather than repeating the same action or inventing views.
After acquiring useful views, return needs_planning, reason_code=search_views_ready,
outputs={"observation_ids":[captured IDs]}. This resumes THIS node with those images
and search_state(), not a new recovery node and not a completed locate node.
IMPORTANT: only IDs returned by successful capture_view() may be handed off.
An ID from observe()/request_target() alone is NOT a stored search view. Example:
cap=api.capture_view(camera_id="robot0_agentview_left",note="why this view matters")
if cap.ok:
    return {"status":"needs_planning","reason_code":"search_views_ready",
            "reason":"Choose direction using this captured view",
            "outputs":{"observation_ids":[cap.observation_id]}}
For refused motion, capture the actual CURRENT view if useful, or return
needs_planning with that blocker. Never return search_views_ready with an empty list.
Use one directed observation/recognition cycle at a time. Do not execute a blind
multi-turn panorama while a current-view recognition obligation is outstanding.
On resumption, inspect historical search views, select a direction based on task
evidence, move/observe, and recognize in CURRENT view IDs. Historical images guide
search but cannot certify current contact geometry. Avoid previously searched
directions unless a measured change or new viewpoint justifies revisiting them.
If search_state already contains views, DO NOT just recapture the same camera
and repeat recognition on identical observation IDs. Use the images to SELECT and
EXECUTE a bounded checked observation motion, or explain the actual refused motion
or missing capability. Capturing an unchanged image does not explore anything.
"""
LOCATE=VISUAL_SEARCH+"""LOCATE policy:
The query must preserve the exact object/PART and disambiguators in the node goal.
For a handle/knob goal, do not shorten the query to the whole drawer or cabinet.
If declared node inputs contain a target_ref from a verified recovery, validate it
with target_state and reuse that evidence rather than recognizing the same target again.
1 find_target(query); if valid, return its target_ref and measurement evidence.
Use result.ok or result.status=="localized" to check lookup success before reading
target_ref. Error explanations are in result.reason, not result.message.
2 observe(), choose a current observation. For a stage requiring a result before
movement, prefer result=api.resolve_target(query,camera_id=view.camera_id,
observation_id=view.observation_id). This waits for VLM+SAM completion.
3 Only use request_target + wait_target for intentional background recognition;
pending is UNFINISHED, never not_found. Poll the SAME ID with bounded waits until
complete. Do not lose a potentially successful localization by moving on after
a short 15-second wait; SAM cold start can take longer than that.
4 not_found only concerns that view: choose another current camera or checked small
rotation/translation, obtain NEW observation IDs, and recognize again.
Choose cameras and viewpoint changes according to the scene; this is NOT a fixed
try-all-cameras or fixed wrist-turn recipe. After an unhelpful result, capture a
new informative view and hand off for a directional search decision when needed.
Check action.ok; do not repeat a refused motion.
observe() alone does NOT move the robot or change viewpoint; waiting/round warmup
does not constitute a new-view recovery. stale_evidence requires reobservation,
not a retry of the same cached request. Backend errors stop this search immediately.
5 localized: return outputs={"target_ref": result.target_ref}; part_id is optional.
6 backend_error: blocked with diagnostic reason. ambiguous, geometry_insufficient,
and stale_evidence are view/evidence outcomes: try the other current cameras and
bounded checked viewpoint motions, just as for not_found. Do not label them a
backend error or stop after a single view while unused cameras remain.
Not finding an unverified target is NORMAL SEARCH, not a new recover node.
Continue inside this locate policy, using bounded checked viewpoint changes.
After the local budget is exhausted, request a revised search policy with
needs_planning. Use visual_reason, parent_box and view_limitation as clues for
choosing a viewpoint; they are not motion permissions. Do not always turn yaw
when the described part is below the image boundary.
Do not use raw guessed boxes, default image-centre targets, or force a semantic label.
Example success return (MANDATORY status even on success):
return {"status":"done","reason_code":"target_localized","reason":"Current 3-D measurement obtained",
        "outputs":{"target_ref":result.target_ref},"evidence_ids":[result.observation_id]}
Camera names are NOT observation IDs. Never call request_target(query,camera_name).
Use the exact IDs returned by observe(), for example:
for view in api.observe().observations:
    request=api.request_target(query,observation_id=view.observation_id)
Process every non-pending request result, including invalid_input/stale_evidence;
never treat a refused request as a completed recognition or object absence.
Request example: request=api.request_target(query,observation_id);
check request.status=="pending" before using request.request_id.
result=api.wait_target(request.request_id,timeout=60). If pending, wait on the SAME ID again.
"""

ACT="""ACT policy:
If an operation reports identity_invalid/identity_revision_changed, or its
target_reference.status is ambiguous/stale_evidence, request typed recovery of
the SAME target_ref with fresh identity evidence. Do not abort merely because
this is a new reason string; do not continue motion with that invalid reference.
Read input target_ref via api.node_output(upstream_id), recheck state, then combine
or api.node_inputs()["target_ref"]. api.target_state(target_ref) reads its current support.
the motion primitives needed for this stage. For approach end at a checked preapproach;
Preapproach acceptance uses the successful move_arm receipt and its geometry evidence;
DO NOT call verify_effect(kind="preapproach"), which is not a supported effect kind.
for manipulation engage then push/pull in bounded increments and verify actual effect.
Check every result, inspect partial_execution before recovery. Do not proceed after an
unresolved failure. Do not repeat a cached path after environment changes.
If target_state or a motion's target_reference is stale_evidence, return
needs_recovery with recovery_need={"kind":"new_view","target_ref":target_ref},
not terminal blocked. If a previous orientation adjustment hid the target, do
not repeat that adjustment blindly; consider checked approach before alignment.
"""
RECOVER=VISUAL_SEARCH+"""RECOVER policy:
Address the measured blocker stated in graph.last_result. Use bounded reobservation,
retreat or relocalization; do not substitute another object without semantic approval.
verify_recovery also checks consistency with the prior target. A fresh 3-D point
far from the old part is NOT a recovered identity. On geometry mismatch, inspect
the continuity fields, try another view of the SAME part, or return needs_planning
for an explicit semantic correction/new locate node. Never silently replace the target.
For new_view, inspect unused current cameras or perform a checked motion and obtain
its NEW observation IDs; observe()/waiting alone cannot claim viewpoint recovery.
If all current views fail, complete bounded checked viewpoint search INSIDE THIS
recover node, just as in locate. Do not return needs_recovery to replay the same
cached observations or insert another identical recovery node. Preserve the
original identity reference. If no checked motion can help, return needs_planning
with the refused action, concrete missing capability or exhausted search evidence.
End with verify_recovery(target_ref=...) for target evidence, or the acceptance's
actual effect verifier. Its evidence must follow the last motion. Output fresh target_ref.
Unsupported recovery capability: needs_planning; do not hide the blocker.
"""
TERMINATE="""TERMINATE policy:
Gather final effect evidence and call check_success AFTER the final action.
Return done only when check_success().ok; otherwise blocked/needs_planning with evidence.
No motion merely to manufacture a success result.
"""

def build(task,world,feedback,graph,effects,api,candidates,routes):
    snapshot=graph.snapshot()
    ready=[n for n in snapshot['nodes'] if n['id'] not in graph.completed
           and all(d in graph.completed for d in n['depends_on'])]
    recent=snapshot.get('last_result',{})
    revision=bool(feedback and recent.get('reason_code') not in {'search_views_ready','local_search_incomplete','target_search_continuation','policy_api_contract_error'} and (recent.get('status') in {'needs_planning','needs_recovery'}
                              or not ready))
    mode='plan' if not graph.nodes else 'revise' if revision else 'node_policy'
    instruction=(
        "Create an initial typed DAG and code for its first ready node." if mode=='plan' else
        "Use measured failure to revise only pending nodes, then write a ready node policy." if mode=='revise' else
        "The task graph is ALREADY supplied. Preserve ALL nodes EXACTLY. Select its first ready node and write only its policy. Do not redo decomposition."
    )
    from embodied_cap_harness.planning.task_graph import node_type
    templates={'locate':LOCATE,'act':ACT,'recover':RECOVER,'terminate':TERMINATE}
    policy_rules=templates[node_type(ready[0])] if mode=='node_policy' and ready else '\n'.join(templates.values())
    prompt=(COMMON+'\n'+NODE_SCHEMA+'\n'+instruction+
        '\nTask: '+task+'\nCurrent world:\n'+world+
        '\nTask graph: '+json.dumps(snapshot,ensure_ascii=False)+
        ('\nVALID active_node choices for this unchanged graph: '+json.dumps([n['id'] for n in ready])
         +'. Select one of these IDs; recovery success alone does not complete downstream dependencies.' if mode=='node_policy' else '')+
        '\nFeedback: '+feedback+'\nRuntime API contract:\n'+render()+
        '\n'+policy_rules+
        '\nReturn ONE strict JSON OBJECT with task_nodes, active_node, policy_python, '
        'decision_summary, revision_summary, deferred=false. Never return a list. '
        'Summaries are brief public explanations, not hidden reasoning.')
    return mode,prompt
