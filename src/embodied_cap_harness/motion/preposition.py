"""Checked Cartesian prefixes. Planning never mutates the live robot state.

Collision checks currently use the simulator robot/environment adapter; visual
corridor evidence remains a separate required gate. This is not continuous CCD.
"""
import numpy as np
from embodied_cap_harness.motion.reachability import can_reach_pose, joint_path_clear


def plan_prefix(env, start, target, quaternion, check_corridor, step,
                waypoint_spacing=.18, sample_spacing=.02):
    start, target = np.asarray(start, float), np.asarray(target, float)
    report = dict(status='blocked', reason='', start=start.tolist(),
                  target=target.tolist(), based_on_step=step, waypoints=[],
                  samples=[], collision_source='simulator_adapter',
                  motion_executed=False)
    if (start.shape != (3,) or target.shape != (3,) or
            not np.all(np.isfinite(np.r_[start, target]))):
        report['reason'] = 'invalid_goal'; return report
    ctrl = env.robots[0].part_controllers['right']
    indices = ctrl.qpos_index
    model = env.sim.model
    joints = [model.joint_name2id(n) for n in env.robots[0].robot_model.arm_joints]
    limits = np.asarray(model.jnt_range[joints])
    full = np.asarray(env.sim.data.qpos).copy()
    seed = full[indices].copy()
    count = max(1, int(np.ceil(np.linalg.norm(target-start)/waypoint_spacing)))
    previous = start.copy()
    for segment, f in enumerate(np.linspace(0, 1, count+1)[1:]):
        waypoint = start + f*(target-start)
        evidence = check_corridor(previous, waypoint, step)
        if evidence['state'] != 'clear':
            report.update(reason='remaining_corridor_'+evidence['state'],
                          remaining_corridor=dict(start=previous.tolist(),
                              target=target.tolist(), evidence=evidence))
            break
        sample_count = max(2, int(np.ceil(np.linalg.norm(waypoint-previous)/sample_spacing))+1)
        segment_samples = []
        failed = False
        for fraction in np.linspace(0, 1, sample_count)[1:]:
            point = previous + fraction*(waypoint-previous)
            q = can_reach_pose(env, point, quaternion, position_tolerance=.005,
                orientation_tolerance=.025, return_solution=True, seed=seed)
            if not isinstance(q, np.ndarray):
                report.update(reason='sequential_pose_ik_not_found',
                              failed_point=point.tolist()); failed=True; break
            margin = float(np.min(np.minimum(q-limits[:,0], limits[:,1]-q)))
            change = float(np.max(np.abs(q-seed)))
            proposed = full.copy(); proposed[indices] = q
            if margin < .015 or change > .20 or not joint_path_clear(env, full, proposed):
                report.update(reason='configuration_path_rejected',
                              failed_point=point.tolist(), margin_rad=margin,
                              max_joint_increment_rad=change); failed=True; break
            segment_samples.append(dict(segment=segment, point=point.tolist(),
                                        min_margin_rad=margin))
            full, seed = proposed, q
        if failed:
            break
        report['samples'].extend(segment_samples)
        report['waypoints'].append(waypoint.tolist())
        previous = waypoint
    else:
        report.update(status='complete_plan', reason='checked_route')
        return report
    if report['waypoints']:
        report['status'] = 'checked_prefix'
    return report


def restore_goal_orientation(ctx, quaternion, target_check, max_steps):
    from scipy.spatial.transform import Rotation,Slerp
    obs=ctx.observe_now(force=True);position=ctx.eef_pos(obs)
    q0=ctx.eef_quat(obs);ctrl=ctx.env.robots[0].part_controllers['right']
    model=ctx.env.sim.model
    joints=[model.joint_name2id(n) for n in ctx.env.robots[0].robot_model.arm_joints]
    limits=np.asarray(model.jnt_range[joints])
    full=np.asarray(ctx.env.sim.data.qpos).copy();seed=full[ctrl.qpos_index].copy()
    checks=[]
    for fraction in np.linspace(.2,1,5):
        q=Slerp([0,1],Rotation.from_quat([q0,quaternion]))([fraction]).as_quat()[0]
        arm=can_reach_pose(ctx.env,position,q,return_solution=True,seed=seed,
                          position_tolerance=.005,orientation_tolerance=.025)
        if not isinstance(arm,np.ndarray):return dict(ok=False,reason='restoration_ik_not_found',steps=0)
        margin=float(np.min(np.minimum(arm-limits[:,0],limits[:,1]-arm)))
        proposed=full.copy();proposed[ctrl.qpos_index]=arm
        if margin<.015 or np.max(np.abs(arm-seed))>.20 or not joint_path_clear(ctx.env,full,proposed):
            return dict(ok=False,reason='restoration_configuration_rejected',steps=0)
        checks.append(dict(fraction=float(fraction),margin_rad=margin));full,seed=proposed,arm
    saved=ctrl.initial_joint.copy()
    try:
        ctrl.initial_joint=seed.copy()
        result=ctx.set_eef_orientation(quaternion,target_check=target_check,max_steps=max_steps)
    finally:
        ctrl.initial_joint=saved
    return dict(ok=result.ok,reason=result.reason,steps=result.steps,preflight=checks,
                checks=result.checks)


def execute_prefix(ctx, target_provider, target_check, max_legs=4, max_recoveries=2,
                   goal_quaternion=None):
    """Replan from actual state after EVERY leg; never resume cached waypoints.

    Caller must supply a persistent same-part reference and its validity check.
    This helper only translates the arm, never moves the base or changes target.
    """
    history = []
    recoveries = []
    before_recovery = None
    legs = 0
    motion_steps = 0
    motion_step_budget = max_legs*180
    def completed(obs):
        nonlocal motion_steps
        from embodied_cap_harness.motion.motion_loop import quaternion_error
        residual=float(np.linalg.norm(np.asarray(target_provider())-ctx.eef_pos(obs)))
        if residual>.012:return None
        angle=0.
        if goal_quaternion is not None:
            angle=float(np.linalg.norm(quaternion_error(goal_quaternion,ctx.eef_quat(obs))))
            if angle>.035:
                if motion_steps>=motion_step_budget:
                    return dict(status='blocked',reason='orientation_completion_budget',history=history)
                restored=restore_goal_orientation(ctx,goal_quaternion,target_check,
                    min(100,motion_step_budget-motion_steps))
                motion_steps+=restored['steps'];history.append({'orientation_restoration':restored})
                if not restored['ok']:
                    return dict(status='blocked',reason=restored['reason'],history=history)
                obs=ctx.observe_now(force=True)
                angle=float(np.linalg.norm(quaternion_error(goal_quaternion,ctx.eef_quat(obs))))
                residual=float(np.linalg.norm(np.asarray(target_provider())-ctx.eef_pos(obs)))
        reason=target_check()
        if reason:return dict(status='blocked',reason=reason,history=history)
        if residual>.012 or angle>.035:return None
        return dict(status='achieved',reason='pose_reached',history=history,
            completion={'position_error_m':residual,'orientation_error_rad':angle,
                        'target_check':'valid','step':ctx.step_count},motion_steps=motion_steps)
    while legs < max_legs:
        obs = ctx.observe_now(force=True)
        reason = target_check()
        if reason:
            return dict(status='blocked', reason=reason, history=history)
        start = ctx.eef_pos(obs)
        target = np.asarray(target_provider(), float)
        done=completed(obs)
        if done is not None:return done
        report = plan_prefix(ctx.env, start, target, ctx.eef_quat(obs),
                             ctx.check_corridor, ctx.step_count)
        history.append(report)
        if not report['waypoints']:
            audit_map = getattr(ctx,'visibility_map',None)
            if audit_map is not None:
                report['corridor_audit'] = audit_map.audit_corridor(start,target,ctx.step_count)
                if before_recovery is not None:
                    suspect=report['corridor_audit']['occupied_points']+report['corridor_audit']['unknown_points']
                    if suspect:
                        points=np.array([p['point'] for p in suspect])
                        report['same_points_before_recovery']=before_recovery.audit_points(
                            points,max(v.step for v in before_recovery.views),include_free=True)
                        report['same_points_after_recovery']=audit_map.audit_points(points,ctx.step_count,include_free=True)
            if report['reason']=='remaining_corridor_unknown':
                local_map = getattr(ctx,'visibility_map',None)
                if local_map is None:
                    return dict(status='blocked',reason='observation_map_unavailable',history=history)
                report['unknown_audit'] = local_map.audit_corridor(start,target,ctx.step_count)
                if len(recoveries) >= max_recoveries:
                    return dict(status='blocked',reason='local_observation_budget_exhausted',
                                history=history,recoveries=recoveries)
                from embodied_cap_harness.motion.active_view import recover
                before_recovery = getattr(local_map,'evidence_snapshot',lambda:None)()
                recovered = recover(ctx,local_map,start,target,max_attempts=2,
                                    target_check=target_check)
                recoveries.append(recovered)
                report['observation_recovery'] = recovered
                # Even a successful fixed-corridor observation only permits
                # replanning from the new robot pose, never execution of cache.
                if not recovered['success']:
                    return dict(status='blocked',reason=recovered['reason'],
                                history=history,recoveries=recoveries)
                continue
            return dict(status='blocked', reason=report['reason'], history=history)
        # A plan is only evidence for the current snapshot. Execute one leg,
        # then check actual geometry and regenerate the rest.
        if motion_steps>=motion_step_budget:
            return dict(status='blocked',reason='local_translation_step_budget',history=history)
        result = ctx.move_arm(np.asarray(report['waypoints'][0]),
                              target_check=target_check,
                              max_steps=min(180,motion_step_budget-motion_steps))
        motion_steps += result.steps
        # Interrupted attempts consume the shared step budget, not a completed
        # waypoint. Do not exhaust the leg count on successful local recovery.
        legs += int(result.ok)
        report['execution'] = dict(ok=result.ok, reason=result.reason,
                                   residual=result.residual, steps=result.steps,
                                   checks=getattr(result,'checks',{}))
        if not result.ok:
            # Do not infer an obstacle from the servo's generic replan budget.
            # Re-measure the actual remaining corridor to select recovery.
            ctx.observe_now(force=True)
            local_map = getattr(ctx,'visibility_map',None)
            if local_map is not None:
                actual_start = ctx.eef_pos(ctx.env._get_observations())
                request = getattr(result,'checks',{}).get('recovery_request',{})
                actual_target = np.asarray(request.get('target',target_provider()),float)
                report['recovery_scope'] = {'kind':'failed_segment' if request else 'remaining_goal',
                                           'start':actual_start.tolist(),
                                           'target':actual_target.tolist()}
                audit = local_map.audit_corridor(actual_start,actual_target,ctx.step_count)
                report['post_motion_audit'] = audit
                if audit['summary']['state']=='unknown' and len(recoveries)>=max_recoveries:
                    return dict(status='blocked',reason='local_observation_budget_exhausted',
                                underlying_reason=result.reason,
                                history=history,recoveries=recoveries)
                if (audit['summary']['state']=='unknown' and
                        len(recoveries)<max_recoveries and not target_check()):
                    from embodied_cap_harness.motion.active_view import recover
                    before_recovery = getattr(local_map,'evidence_snapshot',lambda:None)()
                    recovered = recover(ctx,local_map,actual_start,actual_target,
                                        max_attempts=2,target_check=target_check)
                    recoveries.append(recovered)
                    report['observation_recovery'] = recovered
                    if recovered['success']:
                        continue
                    return dict(status='blocked',reason=recovered['reason'],
                                history=history,recoveries=recoveries)
            return dict(status='blocked', reason=result.reason, history=history)
    obs=ctx.observe_now(force=True)
    reason=target_check()
    residual=float(np.linalg.norm(np.asarray(target_provider())-ctx.eef_pos(obs)))
    done=completed(obs) if not reason else None
    if done is not None:return done
    return dict(status='blocked', reason=reason or 'local_preposition_budget_exhausted',
                residual=residual,history=history,motion_steps=motion_steps,recoveries=recoveries)
