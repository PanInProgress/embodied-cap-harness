"""Local next-view proposals for a fixed unknown corridor.

Scores are visibility opportunities, not free-space certificates. Only new
RGB-D measurements can validate the corridor after a checked camera motion.
"""
import numpy as np
from embodied_cap_harness.world.world_queries import corridor_samples as corridor_points,state_summary as summarize
from embodied_cap_harness.motion.reachability import can_reach_pose,joint_path_clear


def evidence(local_map,points):
    step=local_map.snapshot().step
    # Observation gain uses fresh measurements, not remembered support.
    return local_map.classify_points(points,step,use_history=False,use_self_memory=False)[0]


def propose(ctx,local_map,start,end,camera_name='robot0_eye_in_hand'):
    import robosuite.utils.transform_utils as T
    from embodied_cap_harness.motion.observation_path import visibility,visibility_contract
    obs=ctx.observe_now(force=True)
    local_map.observation_rejections=[]
    points=corridor_points(np.asarray(start),np.asarray(end))
    current_states=evidence(local_map,points)
    targets=points[current_states==0]
    if not len(targets):return [],points
    position,quat=ctx.eef_pos(obs),ctx.eef_quat(obs)
    rotation=T.quat2mat(quat)
    # Body-aligned offsets plus wrist rotations provide parallax / FOV changes.
    trials=[(position+delta,quat,'translate') for delta in
            ([.06,0,0],[-.06,0,0],[0,.06,0],[0,-.06,0],[0,0,.06])]
    for axis in ([1,0,0],[0,1,0],[0,0,1]):
        for angle in (-.5,-.25,.25,.5):
            trials.append((position.copy(),T.mat2quat(T.quat2mat(
                T.axisangle2quat(np.asarray(axis)*angle))@rotation),'rotate'))
    sim=ctx.env.sim
    # Sparse measured world surfaces approximate known external occlusion.
    cloud=[]
    for v in local_map.views:
        yy,xx=np.mgrid[0:v.depth.shape[0]:2,0:v.depth.shape[1]:2]
        zz=v.depth[yy,xx].ravel();xx=xx.ravel();yy=yy.ravel()
        valid=np.isfinite(zz)&(zz>.05)&(zz<5)
        if hasattr(v,'self_mask'):
            valid &= ~v.self_mask[yy,xx].ravel() & ~v.uncertain_mask[yy,xx].ravel()
        zz=zz[valid]
        world=np.c_[xx[valid]*zz,yy[valid]*zz,zz,np.ones(len(zz))]@np.linalg.inv(v.world_to_pixel).T
        keep=np.ones(len(world),bool)
        for center,radius in local_map.robot_spheres:
            keep &= np.sum((world[:,:3]-center)**2,axis=1)>radius**2
        cloud.append(world[keep])
    cloud=np.concatenate(cloud) if cloud else np.empty((0,4))
    ctrl=ctx.env.robots[0].part_controllers['right']
    q0=np.asarray(sim.data.qpos).copy()
    joints=[sim.model.joint_name2id(n) for n in ctx.env.robots[0].robot_model.arm_joints]
    limits=np.asarray(sim.model.jnt_range[joints]);results=[]
    for pos,q,kind in trials:
        if kind=='translate' and ctx.check_corridor(position,pos,ctx.step_count)['state']!='clear':
            local_map.observation_rejections.append(dict(kind=kind,position=pos.tolist(),reason='translation_corridor_not_clear'))
            continue
        seed=q0[ctrl.qpos_index].copy();full=q0.copy();ok=True
        checkpoints=[];profile=[dict(visibility(ctx,local_map,targets,q0,cloud),fraction=0.)]
        last_position=position.copy();failure=''
        for fraction in np.linspace(.2,1,5):
            # Slerp intermediate orientations to validate the entire turn.
            from scipy.spatial.transform import Rotation,Slerp
            intermediate=Slerp([0,1],Rotation.from_quat([quat,q]))([fraction]).as_quat()[0]
            solution=can_reach_pose(ctx.env,position+fraction*(pos-position),intermediate,
                position_tolerance=.005,orientation_tolerance=.025,return_solution=True,seed=seed)
            if not isinstance(solution,np.ndarray):ok=False;failure='intermediate_ik_not_found';break
            margin=float(np.min(np.minimum(solution-limits[:,0],limits[:,1]-solution)))
            if margin<.015:ok=False;failure='intermediate_joint_margin';break
            if np.max(np.abs(solution-seed))>.20:ok=False;failure='intermediate_joint_jump';break
            proposed=full.copy();proposed[ctrl.qpos_index]=solution
            if not joint_path_clear(ctx.env,full,proposed):ok=False;failure='intermediate_collision';break
            point=position+fraction*(pos-position)
            if kind=='translate' and ctx.check_corridor(last_position,point,ctx.step_count)['state']!='clear':
                ok=False;failure='intermediate_corridor_not_clear';break
            row=visibility(ctx,local_map,targets,proposed,cloud)
            row.update(fraction=float(fraction),joint_margin_rad=margin)
            profile.append(row)
            checkpoints.append(dict(position=point.tolist(),quaternion=intermediate.tolist(),
                                    arm_configuration=solution.tolist()))
            last_position=point
            full,seed=proposed,solution
        failure=failure or visibility_contract(profile)
        if not ok or failure:
            local_map.observation_rejections.append(dict(kind=kind,position=pos.tolist(),
                                                        reason=failure,profile=profile))
            continue
        # Use the same calibrated multi-camera contract for selection and
        # execution. The previous endpoint-only wrist/bounding-sphere filter
        # contradicted it and could veto CAD-checked multi-camera paths.
        opportunity=profile[-1]['opportunities']
        score=opportunity-.5*np.linalg.norm(pos-position)*100
        results.append(dict(kind=kind,position=pos.tolist(),quaternion=np.asarray(q).tolist(),
                            score=float(score),opportunity_points=opportunity,
                            prediction='unverified_visibility_opportunity',
                            checkpoints=checkpoints,trajectory_visibility=profile,
                            trajectory_contract='sampled_fov_acquisition_then_retention'))
    return sorted(results,key=lambda r:-r['score']),points


def execute_checked_view(ctx,local_map,proposal,targets,target_check=None):
    from embodied_cap_harness.motion.observation_path import visibility
    checks=[];steps=0;acquired=False
    ctrl=ctx.env.robots[0].part_controllers['right']
    joints=[ctx.env.sim.model.joint_name2id(n) for n in ctx.env.robots[0].robot_model.arm_joints]
    limits=np.asarray(ctx.env.sim.model.jnt_range[joints])
    def guard():
        nonlocal acquired
        reason=target_check() if target_check else ''
        if reason:return reason
        ctx.observe_now(force=True)
        arm=np.asarray(ctx.env.sim.data.qpos)[ctrl.qpos_index]
        margin=float(np.min(np.minimum(arm-limits[:,0],limits[:,1]-arm)))
        if margin<.015:return 'observation_actual_joint_margin'
        row=visibility(ctx,local_map,targets,np.asarray(ctx.env.sim.data.qpos).copy())
        row['actual_joint_margin_rad']=margin
        row['step']=ctx.step_count;checks.append(row)
        if row['in_fov']==0:return 'observation_region_outside_fov'
        if acquired and row['opportunities']==0:return 'observation_visibility_lost'
        acquired |= row['opportunities']>0
        return ''
    for checkpoint in proposal['checkpoints']:
        reason=guard()
        if reason:return dict(ok=False,reason=reason,steps=steps,checks=checks)
        if steps>=100:return dict(ok=False,reason='observation_motion_budget',steps=steps,checks=checks)
        saved_posture=ctrl.initial_joint.copy()
        try:
            if 'arm_configuration' in checkpoint:
                ctrl.initial_joint=np.asarray(checkpoint['arm_configuration']).copy()
            result=(ctx.move_arm(checkpoint['position'],max_steps=100-steps,target_check=guard)
                if proposal['kind']=='translate' else
                ctx.set_eef_orientation(checkpoint['quaternion'],max_steps=100-steps,target_check=guard))
        finally:
            ctrl.initial_joint=saved_posture
        steps+=result.steps
        if not result.ok:return dict(ok=False,reason=result.reason,steps=steps,checks=checks)
    reason=guard()
    if not reason and (not acquired or checks[-1]['opportunities']==0):
        reason='observation_endpoint_not_visible'
    return dict(ok=not bool(reason),reason=reason,steps=steps,checks=checks)


def recover(ctx,local_map,start,end,max_attempts=2,target_check=None):
    initial_points=corridor_points(np.asarray(start),np.asarray(end))
    initial=summarize(evidence(local_map,initial_points));attempts=[]
    transitions=['ASSESS','ACTIVE_OBSERVATION']
    tried=set()
    for _ in range(max_attempts):
        if target_check and target_check():
            return dict(success=False,reason='target_invalid_during_observation',
                        before=initial,attempts=attempts,transitions=transitions+['HOLD'])
        proposals,points=propose(ctx,local_map,start,end)
        proposals=[p for p in proposals if str((p['position'],p['quaternion'])) not in tried]
        if not proposals:return dict(success=False,reason='no_checked_viewpoint',before=initial,attempts=attempts,
                                     rejected=getattr(local_map,'observation_rejections',[]),
                                     transitions=transitions+['HOLD'])
        p=proposals[0];tried.add(str((p['position'],p['quaternion'])))
        before=summarize(evidence(local_map,initial_points))
        targets=initial_points[evidence(local_map,initial_points)==0]
        result=execute_checked_view(ctx,local_map,p,targets,target_check)
        ctx.observe_now(force=True)
        after=summarize(evidence(local_map,initial_points))
        transitions.append('VERIFY_OBSERVATION')
        attempts.append(dict(proposal=p,motion_ok=result['ok'],motion_reason=result['reason'],
                             execution=result,
                             candidate_rejections=getattr(local_map,'observation_rejections',[]),
                             before=before,after=after,actual_gain=before['unknown']-after['unknown']))
        if result['ok'] and after['state']=='clear' and not (target_check and target_check()):
            return dict(success=True,reason='corridor_observed_clear',before=initial,after=after,attempts=attempts,
                        transitions=transitions+['REPLAN_REQUIRED'])
        if not result['ok']:break
    return dict(success=False,reason='visibility_not_recovered',before=initial,
                after=summarize(evidence(local_map,initial_points)),attempts=attempts,
                transitions=transitions+['HOLD'])
