"""One runtime-derived API contract shared by all planning prompts."""
import inspect

DESCRIPTIONS={
 'capture_view':'Capture ONE current RGB keyframe into bounded active-node visual search memory, updating ordinary world sensing first. Returns ok, observation_id, camera position/optical axis, heading_rad, base_pose. No inference or motion. Use after successful viewpoint motion.',
 'search_state':'Read current-node captured views and sampled directions. Bounded memory, no inference or motion. Historical IDs guide VLM planning; request_target still requires CURRENT observation IDs.',
 'target_state':'Read current support and identity of target_ref. No inference or motion.',
 'find_target':'Read valid world records only; no inference or motion.',
 'resolve_target':'Blocking VLM+SAM recognition of ONE CURRENT view. Prefer this when the node must obtain a conclusive result before moving. Pass query, camera_id=view.camera_id, observation_id=view.observation_id; do not supply fallback_box. Returns localized/not_found/ambiguous/geometry_insufficient/stale_evidence/backend_error/invalid_input; no pending polling loop required. Counts against the recognition budget and reuses cached results for unchanged query+observation.',
 'request_target':'Start deduplicated asynchronous VLM+SAM recognition on the specified CURRENT observation ID, never a camera name. Use view.observation_id from api.observe().observations. Accepted submission returns ok=true, accepted=true, status=pending, request_id; this does NOT mean a target was localized. Refused requests return invalid_input/stale_evidence/backend_error with reason, NOT object absence. Pass request.request_id or the request object to wait_target; wait_target pending means ok=false and requires more bounded waiting.',
 'target_result':'Poll recognition once; returns pending/localized/not_found/ambiguous/geometry_insufficient/stale_evidence/backend_error.',
 'wait_target':'Bounded wait for the SAME request (0..60 seconds); never resubmit merely to wait.',
 'verify_recovery':'Revalidate a target_ref against current observations, logging a recovery verifier.',
 'move_arm':'Translation servo, preserves orientation. Pass target_ref for a checked preapproach, or position/delta in world metres.',
 'set_eef_orientation':'Orientation servo, preserves position. target_ref or local delta_rotvec radians.',
 'compliant_contact':'Force-limited engage/push/pull; target_ref must be revalidated; distance in (0,.20] metres.',
 'move_base':'Planar base servo; target_pose=[world_x,world_y,yaw_radians] of the ACTUAL yaw-joint axis. Read observe().base_pose, not raw base_position (an offset support sensor site). Requires checked current geometry.',
 'move_torso':'Torso servo, target_position is a joint position, not a Cartesian height.',
 'set_gripper':'Aperture only; closure is not attachment.',
 'verify_effect':'Check actual contact/follow/release/drawer_motion; accepts only kind.',
 'check_success':'Final simulator task evaluator; only this can certify the full task.',
}

def render():
    from embodied_cap_harness.runtime.harness import HarnessApi
    from embodied_cap_harness.runtime.python_policy import POLICY_BUILTINS
    rows=['api.observe(camera_id=None): returns ok, reason, robot state, observations [{camera_id,observation_id,step}], observation_ids, world_memory, search_history. Successful observe is not a viewpoint-changing motion.',
          'api.node_inputs(): declared input fields resolved from verified upstream outputs.',
          'api.node_output(node_id): {ok, outputs:{target_ref,...}, target_ref,...}; direct fields and .outputs both expose verified outputs. Check .ok before using.',
          'For declared inputs prefer ref=api.node_inputs()["target_ref"], which returns the input value directly.']
    for name,description in DESCRIPTIONS.items():
        method=getattr(HarnessApi,name,None)
        if method is None:continue
        signature=str(inspect.signature(method)).replace('(self, ','(').replace('(self)','()')
        if name in {'move_arm','set_eef_orientation','compliant_contact'}:
            # PolicyAPI routes opaque refs to execute_for_target; plans stay internal.
            signature=signature.replace('candidate_id=None','target_ref=None').replace('candidate_id,','target_ref,')
        rows.append('api.'+name+signature+': '+description)
    rows.append('Action results: ok, reason, residual, checks, steps, partial_execution, final_state, observation_ids, world_after. Failed actions may have partial effects.')
    rows.append('Supported Python builtins: '+', '.join(sorted(POLICY_BUILTINS))+'. Define local helpers for other computations; imports/private attributes remain forbidden.')
    return '\n'.join(rows)
