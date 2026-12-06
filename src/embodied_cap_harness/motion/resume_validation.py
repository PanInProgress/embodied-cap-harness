"""Revalidate live geometry and construct a new remaining motion plan."""
import numpy as np
from embodied_cap_harness.motion.reachability import can_reach_pose,joint_path_clear
from embodied_cap_harness.motion.motion_loop import quaternion_error


def revalidate(ctx,local_map,part,previous_geometry):
    obs=ctx.observe_now(force=True)
    part.update(local_map.views)
    geometry=part.geometry_snapshot()
    report=dict(world_version=ctx.perception_frame(obs)['world_version'],
        geometry_revision=geometry['revision'],previous_revision=previous_geometry['revision'],
        observed_step=geometry['observed_step'],current_step=ctx.step_count,
        geometry_ready=geometry['ready'],visible=geometry['visible'],
        point=geometry['point'].tolist(),
        normal=None if geometry['normal'] is None else geometry['normal'].tolist(),
        covariance_trace=float(np.trace(geometry['covariance'])),
        old_trajectory_reused=False,passed=False)
    point_change=float(np.linalg.norm(geometry['point']-previous_geometry['point']))
    report['point_change_m']=point_change
    if not geometry['ready'] or ctx.step_count-geometry['observed_step']>1:
        return dict(report,reason='fresh_geometry_unavailable')
    if point_change>.02 or 3*np.sqrt(np.max(np.linalg.eigvalsh(geometry['covariance'])))>.03:
        return dict(report,reason='geometry_identity_or_uncertainty_unresolved')
    if previous_geometry['normal'] is not None:
        angle=float(np.degrees(np.arccos(np.clip(geometry['normal']@previous_geometry['normal'],-1,1))))
        report['normal_change_deg']=angle
        if angle>20:return dict(report,reason='surface_orientation_changed')
    start=ctx.eef_pos(obs).copy();goal=geometry['preapproach'].copy()
    report.update(start=start.tolist(),new_goal=goal.tolist(),
                  requested_distance_m=float(np.linalg.norm(goal-start)))
    if np.linalg.norm(goal-start)>.40:return dict(report,reason='new_plan_requires_preposition')
    evidence=ctx.check_corridor(start,goal,ctx.step_count)
    report['current_corridor']=evidence
    if evidence['state']!='clear':return dict(report,reason='new_corridor_not_verified')
    ctrl=ctx.env.robots[0].part_controllers['right'];model=ctx.env.sim.model
    full=np.asarray(ctx.env.sim.data.qpos).copy();seed=full[ctrl.qpos_index].copy()
    joints=[model.joint_name2id(n) for n in ctx.env.robots[0].robot_model.arm_joints]
    limits=np.asarray(model.jnt_range[joints]);checks=[]
    for f in np.linspace(0,1,max(2,int(np.ceil(np.linalg.norm(goal-start)/.02))+1))[1:]:
        point=start+f*(goal-start)
        q=can_reach_pose(ctx.env,point,ctx.eef_quat(obs),position_tolerance=.005,
            orientation_tolerance=.025,return_solution=True,seed=seed)
        if not isinstance(q,np.ndarray):return dict(report,reason='new_path_ik_failed',fraction=float(f))
        margin=float(np.min(np.minimum(q-limits[:,0],limits[:,1]-q)))
        proposed=full.copy();proposed[ctrl.qpos_index]=q
        if margin<.015 or np.max(np.abs(q-seed))>.20 or not joint_path_clear(ctx.env,full,proposed):
            return dict(report,reason='new_path_configuration_failed',fraction=float(f),min_margin_rad=margin)
        checks.append(dict(fraction=float(f),min_margin_rad=margin));full,seed=proposed,q
    return dict(report,passed=True,reason='new_remaining_approach_verified',path_checks=checks,
                note='Only remaining preapproach translation is validated; orientation/contact require separate checks.')
