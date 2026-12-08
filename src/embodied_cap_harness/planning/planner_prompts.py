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
VLM+SAM localization uses a PINNED complete current observation bundle. resolve_target blocks for its
result; request_target + wait_target is the optional asynchronous path.
localized means a 3-D measurement exists; association may still be unassociated
or ambiguous. Do not invent part_id or discard valid measurement merely because
persistent association failed. Only interaction_ready authorizes using a target_ref;
a geometry-only localized record is insufficient. Do not copy coordinates.
Target refs expire or become unsupported; obtain fresh evidence then replan remaining motion.
Do not infer attachment from gripper closure or task completion from EEF position.
A backend error is not object absence. Stop/replan on unavailable backend.
Each search policy executes one contextual observation/localization cycle.
At most 24 primitive calls and 6 recognition requests per policy. Exploration may
choose one evidence-directed checked observation action per contextual decision.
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

VISUAL_SEARCH="""CONTEXTUAL THREE-STATE SEARCH (locate and recover):
You alone choose/maintain current_goal using the task, current ALL-camera images,
prior observations, execution receipts, search memory and grounding feedback.
Do not let a visible similar object silently replace the task object/part.
Return top-level search_decision with:
current_goal={id,revision,object,part,purpose,object_category,part_category};
situation=visible|inferred_direction|unknown; reason; evidence_ids;
evaluated_observation_ids=[ALL CURRENT image IDs]; groundings=[];
direction_hypothesis=null; observation_need=null; mask_review=null.
Use stable goal ID within this node and positive revision. Keep semantics/revision
unchanged while searching. A semantic correction requires revision+1 AND explicit
goal_change_reason. Category names describe task semantics, never simulator IDs.

1 visible: The requested object AND needed PART are visible, not just contents.
Supply groundings=[{observation_id,object_box,part_box,evidence},...] for each
supported CURRENT view. Box coordinates are [xmin,ymin,xmax,ymax] in 0..1000
on BOTH axes. Do not choose one camera before reasoning; evaluate all current
views and ground the SAME target wherever supported. Do not invent hidden parts.
The policy calls api.resolve_target(goal_id,goal_revision,observation_ids) with
the COMPLETE evaluated bundle. SAM returns candidate, NOT success. Return
needs_planning/search_mask_feedback so actual masks go back to THIS contextual
planner. Never claim success from a box, SAM mask, low residual or geometry alone.
No observation motion in this visible decision; unresolved localization returns
feedback before choosing a different branch.
If actual mask/depth feedback is insufficient despite a visible target, retain
situation=visible, supply mask_review.verdict=insufficient, groundings=[], and
one observation_need to improve the evidence. Do not pretend the target vanished.

2 inferred_direction: The needed target/part is NOT visible, but scene/history
supports a direction hypothesis. No groundings. Supply direction_hypothesis=
{direction,basis,evidence_ids:[known IDs]} and observation_need={expected_evidence,
rationale,action:{operation,arguments}}. It is a hypothesis, never a target pose.

3 unknown: No visible target and no defensible direction. No groundings and
no direction_hypothesis. Supply observation_need with one exploration action,
its expected information and a reason based on unobserved areas/search history.
Do not repeat a refused or uninformative action without new evidence.

For 2/3 issue EXACTLY the declared checked observation action through existing
move_base/move_torso/move_arm/set_eef_orientation. No target_ref/candidate_id or
contact. After ONE attempt, return needs_planning/search_observation_complete.
The runtime returns actual receipts and new ALL-camera images before another
motion. A recognition obligation is satisfied by fresh contextual evaluation,
NOT by automatically rerunning an old query on a selected camera.
Camera mounts describe which joints move each camera. Use actual observed
base_pose=[x,y,yaw_rad] for base motion; xyz height is not yaw. A refused action
must be reported. Never infer the intended view was reached from a command alone.
Budgets persist across rounds and goal revisions. Observe() does not move.
Historical images guide search; only current evidence certifies current geometry.

When GROUNDING_FEEDBACK images are provided, inspect the actual SAM masks with
raw context and close-ups. If accepting, supply mask_review={candidate_id,
verdict:"accepted",observation_id,mask_index,object_matches_task:true,
part_belongs_to_object:true,mask_matches_part:true,evidence:"observed facts"}.
Select only an actual mask from the labelled candidate measurements in context.
For rejected/insufficient masks give that verdict and evidence, then supply a
new three-state decision. A package inside a drawer is not its front panel;
a toaster oven is not a microwave; a faucet spout is not its water-control lever.
This contextual judgement is model evidence, NOT ground truth. Current geometric
support is checked separately; do not force acceptance merely to advance.
"""
LOCATE=VISUAL_SEARCH+"""LOCATE policy:
Read progress.current_goal and progress.decision from api.search_state().
For visible: r=api.resolve_target(goal_id=goal.id,goal_revision=goal.revision,
observation_ids=decision.evaluated_observation_ids). A candidate requires another
contextual decision with displayed masks; return needs_planning, not done.
Only localized AND interaction_ready can complete this node with target_ref.
Optional request_target uses the SAME three arguments; wait on the SAME request.
Pending is unfinished, not absence. Invisible branches must not call grounding.
Backend failure stops the attempt with diagnostic feedback, never an absence claim.
No default image-centre box, task-name-to-part mapping or guessed coordinates.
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
Use the same three-state loop to reacquire evidence for the SAME prior object/part.
Preserve the prior target reference in recovery context. A different semantic
identity requires an explicit goal revision and reason, never silent substitution.
End with verify_recovery(target_ref,condition) matching the acceptance contract;
a current target alone does not prove an approach path is executable.
"""
TERMINATE="""TERMINATE policy:
Gather final effect evidence and call check_success AFTER the final action.
Return done only when check_success().ok; otherwise blocked/needs_planning with evidence.
No motion merely to manufacture a success result.
"""

def build(task,world,feedback,graph,effects,api,candidates,routes):
    from embodied_cap_harness.contracts.search_decision import CONTINUATIONS
    snapshot=graph.snapshot()
    ready=[n for n in snapshot['nodes'] if n['id'] not in graph.completed
           and all(d in graph.completed for d in n['depends_on'])]
    recent=snapshot.get('last_result',{})
    revision=bool(feedback and recent.get('reason_code') not in CONTINUATIONS and (recent.get('status') in {'needs_planning','needs_recovery'}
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
    scope=('LOCALIZATION-ONLY SCOPE: preserve the supplied locate/recover graph. No act/terminate '
           'nodes, approach, contact, gripper control or full-task checks. Stop at supported target localization.\n'
           if getattr(graph,'localization_only',False) else '')
    prompt=(COMMON+'\n'+NODE_SCHEMA+'\n'+scope+instruction+
        '\nTask: '+task+'\nCurrent world:\n'+world+
        '\nTask graph: '+json.dumps(snapshot,ensure_ascii=False)+
        ('\nVALID active_node choices for this unchanged graph: '+json.dumps([n['id'] for n in ready])
         +'. Select one of these IDs; recovery success alone does not complete downstream dependencies.' if mode=='node_policy' else '')+
        '\nFeedback: '+feedback+'\nRuntime API contract:\n'+render()+
        '\n'+policy_rules+
        '\nReturn ONE strict JSON OBJECT with task_nodes, active_node, policy_python, '
        'decision_summary, revision_summary, deferred=false; locate/recover also requires search_decision. Never return a list. '
        'Summaries are brief public explanations, not hidden reasoning.')
    return mode,prompt
