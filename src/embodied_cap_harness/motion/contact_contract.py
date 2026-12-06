"""Contact geometry and sampled configuration feasibility contracts."""
import numpy as np


def geometry(position, point, normal, approach_axis, max_angle_deg=15.):
    position, point, normal, approach_axis = map(
        lambda x:np.asarray(x,dtype=float), (position,point,normal,approach_axis))
    delta = point-position
    distance = float(np.linalg.norm(delta))
    if distance < 1e-8 or np.linalg.norm(normal)<1e-8:
        return dict(ok=False,reason='invalid_contact_geometry')
    inward = -normal/np.linalg.norm(normal)
    cosine = float(np.clip(delta@inward/distance,-1,1))
    angle = float(np.degrees(np.arccos(cosine)))
    orientation_angle = float(np.degrees(np.arccos(np.clip(
        approach_axis@inward/max(np.linalg.norm(approach_axis),1e-9),-1,1))))
    return dict(ok=angle<=max_angle_deg and orientation_angle<=max_angle_deg,
                reason='' if angle<=max_angle_deg and orientation_angle<=max_angle_deg
                else 'contact_geometry_inconsistent', distance_m=distance,
                normal_alignment_deg=angle,tool_alignment_deg=orientation_angle,
                max_angle_deg=max_angle_deg,
                suggested_preapproach=(point+.12*normal/np.linalg.norm(normal)).tolist())


def configuration_path(env, start, end, quaternion, margin=.015):
    from embodied_cap_harness.motion.reachability import can_reach_pose, joint_path_clear
    model=env.sim.model
    ctrl=env.robots[0].part_controllers['right']
    joints=[model.joint_name2id(n) for n in env.robots[0].robot_model.arm_joints]
    limits=np.asarray(model.jnt_range[joints])
    seed=np.asarray(env.sim.data.qpos)[ctrl.qpos_index].copy()
    full=np.asarray(env.sim.data.qpos).copy()
    samples=[]
    count=max(2,int(np.ceil(np.linalg.norm(end-start)/.01))+1)
    for f in np.linspace(0,1,count)[1:]:
        point=start+f*(end-start)
        q=can_reach_pose(env,point,quaternion,position_tolerance=.004,
                        orientation_tolerance=.025,return_solution=True,seed=seed)
        if not isinstance(q,np.ndarray):
            return dict(ok=False,reason='contact_path_ik_failed',fraction=float(f),samples=samples)
        minimum=float(np.min(np.minimum(q-limits[:,0],limits[:,1]-q)))
        if minimum<margin or np.max(np.abs(q-seed))>.20:
            return dict(ok=False,reason='contact_path_joint_margin',fraction=float(f),
                        min_margin_rad=minimum,required_margin_rad=margin,samples=samples)
        proposed=full.copy();proposed[ctrl.qpos_index]=q
        # Terminal 30 mm is checked by designated contact/force constraints.
        if np.linalg.norm(end-point)>.03 and not joint_path_clear(env,full,proposed):
            return dict(ok=False,reason='contact_path_robot_collision',fraction=float(f),samples=samples)
        samples.append(dict(fraction=float(f),min_margin_rad=minimum))
        full,seed=proposed,q
    return dict(ok=True,samples=samples)
