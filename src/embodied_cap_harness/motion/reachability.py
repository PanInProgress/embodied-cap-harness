"""Check translational reachability in a scratch MuJoCo state."""
import mujoco
import numpy as np


def can_reach(env, target, tolerance=0.012):
    sim=env.sim
    robot=env.robots[0]
    model=sim.model._model
    scratch=mujoco.MjData(model)
    scratch.qpos[:]=sim.data.qpos
    scratch.qvel[:]=sim.data.qvel
    site=robot.eef_site_id["right"] if isinstance(robot.eef_site_id,dict) else robot.eef_site_id
    joints=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,j) for j in robot.robot_model.arm_joints]
    if not joints or min(joints)<0:
        return False
    qadr=model.jnt_qposadr[joints]
    dadr=model.jnt_dofadr[joints]
    low,high=model.jnt_range[joints].T
    jac=np.zeros((3,model.nv))
    initial_q = scratch.qpos.copy()
    for _ in range(36):
        mujoco.mj_forward(model,scratch)
        error=target-scratch.site_xpos[site]
        if np.linalg.norm(error)<=tolerance:
            return joint_path_clear(env, initial_q, scratch.qpos)
        mujoco.mj_jacSite(model,scratch,jac,None,site)
        arm=jac[:,dadr]
        dq=arm.T@np.linalg.solve(arm@arm.T+0.0025*np.eye(3),error)
        scratch.qpos[qadr]=np.clip(scratch.qpos[qadr]+np.clip(dq,-.14,.14),low,high)
    return False


def joint_path_clear(env, start, goal, spacing=.04):
    """Sample the complete robot in scratch FK; retain baseline contacts only.

    This is a simulator-backed collision adapter, not visual occupancy proof.
    Samples bound joint increments; continuous collision detection is not claimed.
    """
    model = env.sim.model._model
    data = mujoco.MjData(model)
    robot = {i for i, body in enumerate(model.geom_bodyid)
             if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY,
                                  int(body)) or '').startswith(
                                      ('robot0_', 'gripper0_', 'mobilebase0_'))}
    def pairs():
        return {tuple(sorted((int(c.geom1), int(c.geom2))))
                for c in data.contact[:data.ncon]
                if c.dist < -.001 and
                (int(c.geom1) in robot or int(c.geom2) in robot)}
    data.qpos[:] = start
    mujoco.mj_forward(model, data)
    baseline = pairs()
    count = max(2, int(np.ceil(np.max(np.abs(goal-start))/spacing))+1)
    for fraction in np.linspace(0, 1, count):
        data.qpos[:] = start + fraction*(goal-start)
        mujoco.mj_forward(model, data)
        if pairs() - baseline:
            return False
    return True


def planar_base_pose(env,obs):
    """SE(2) origin is the yaw-joint axis, not an offset support site."""
    model=env.sim.model._model;data=getattr(env.sim.data,'_data',env.sim.data)
    indices=np.asarray(env.robots[0].part_controllers['base'].qpos_index,int)
    if len(indices)!=3:raise ValueError('unsupported_base_joint_model')
    matches=np.flatnonzero(model.jnt_qposadr==indices[2])
    if len(matches)!=1 or model.jnt_type[matches[0]]!=3:raise ValueError('unsupported_base_yaw_axis')
    axis=data.xaxis[int(matches[0])]
    if abs(axis[2])<.999:raise ValueError('nonplanar_base_yaw_axis')
    center=data.xanchor[int(matches[0])]
    x,y,z,w=obs['robot0_base_quat'];yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    return np.r_[center[:2],yaw]


def base_configuration_path(env,target):
    """Actual planar-joint base sweep, no environment state mutation."""
    model=env.sim.model._model;data=getattr(env.sim.data,'_data',env.sim.data)
    indices=np.asarray(env.robots[0].part_controllers['base'].qpos_index,int)
    if len(indices)!=3:return dict(state='unknown',reason='unsupported_base_joint_model')
    joints=[int(np.where(model.jnt_qposadr==i)[0][0]) for i in indices]
    if list(model.jnt_type[joints])!=[2,2,3]:
        return dict(state='unknown',reason='unsupported_base_joint_model')
    obs=env._get_observations()
    try:base=planar_base_pose(env,obs)
    except ValueError as error:return dict(state='unknown',reason=str(error))
    yaw=base[2]
    axes=np.asarray(data.xaxis)[joints[:2],:2].T
    if abs(np.linalg.det(axes))<.5:return dict(state='unknown',reason='nonplanar_base_axes')
    start=np.asarray(env.sim.data.qpos).copy();goal=start.copy()
    goal[indices[:2]]+=np.linalg.solve(axes,np.asarray(target)[:2]-base[:2])
    goal[indices[2]]+=np.arctan2(np.sin(target[2]-yaw),np.cos(target[2]-yaw))
    clear=joint_path_clear(env,start,goal)
    return dict(state='clear' if clear else 'blocked',reason='' if clear else 'base_configuration_sweep_collision',
        source='simulation_full_robot_collision_adapter',sample_spacing_rad_m=.04)


def _quat_to_matrix_xyzw(quaternion):
    """Convert the observation's xyzw quaternion to a rotation matrix."""
    x, y, z, w = np.asarray(quaternion, dtype=float)
    n = np.linalg.norm([x, y, z, w])
    if n < 1e-12:
        return None
    x, y, z, w = np.array([x, y, z, w]) / n
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def _rotation_error(target, current):
    matrix = target @ current.T
    vector = .5 * np.array([
        matrix[2, 1] - matrix[1, 2],
        matrix[0, 2] - matrix[2, 0],
        matrix[1, 0] - matrix[0, 1]])
    cosine = np.clip((np.trace(matrix) - 1) * .5, -1, 1)
    angle = np.arccos(cosine)
    sine = np.sin(angle)
    return vector if abs(sine) < 1e-6 else vector * angle / sine


def can_reach_pose(env, position, quaternion, position_tolerance=.012,
                   orientation_tolerance=.06, return_solution=False, seed=None):
    """Scratch-state damped least-squares reachability for a full EEF pose."""
    target_rotation = _quat_to_matrix_xyzw(quaternion)
    if target_rotation is None:
        return False
    sim, robot = env.sim, env.robots[0]
    model = sim.model._model
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = sim.data.qpos
    scratch.qvel[:] = sim.data.qvel
    site = (robot.eef_site_id["right"] if isinstance(robot.eef_site_id, dict)
            else robot.eef_site_id)
    joints = [mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, name)
        for name in robot.robot_model.arm_joints]
    if not joints or min(joints) < 0:
        return False
    qadr = model.jnt_qposadr[joints]
    dadr = model.jnt_dofadr[joints]
    if seed is not None:
        scratch.qpos[qadr] = seed
    low, high = model.jnt_range[joints].T
    cache=getattr(env,'_harness_pose_cache',None)
    if cache is None:cache={};env._harness_pose_cache=cache
    key=(tuple(np.asarray(position,float)),tuple(np.asarray(quaternion,float)),position_tolerance,orientation_tolerance)
    saved=cache.get(key)
    nonarm=np.ones(model.nq,dtype=bool);nonarm[qadr]=False
    original=scratch.qpos.copy()
    if saved is not None and np.array_equal(saved[1],original[nonarm]):
        solution=saved[0]
        if seed is None or np.max(np.abs(solution-np.asarray(seed)))<=.05:
            scratch.qpos[qadr]=solution;mujoco.mj_forward(model,scratch)
            if (np.all(solution>=low)&np.all(solution<=high) and
                np.linalg.norm(np.asarray(position)-scratch.site_xpos[site])<=position_tolerance and
                np.linalg.norm(_rotation_error(target_rotation,scratch.site_xmat[site].reshape(3,3)))<=orientation_tolerance):
                env._harness_pose_cache_hits=getattr(env,'_harness_pose_cache_hits',0)+1
                return solution.copy() if return_solution else True
    scratch.qpos[:]=original
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    for _ in range(60):
        mujoco.mj_forward(model, scratch)
        position_error = np.asarray(position) - scratch.site_xpos[site]
        rotation_error = _rotation_error(
            target_rotation, scratch.site_xmat[site].reshape(3, 3))
        if (np.linalg.norm(position_error) <= position_tolerance and
                np.linalg.norm(rotation_error) <= orientation_tolerance):
            cache[key]=(scratch.qpos[qadr].copy(),original[nonarm].copy())
            while len(cache)>128:cache.pop(next(iter(cache)))
            if return_solution:
                return scratch.qpos[qadr].copy()
            return True
        mujoco.mj_jacSite(model, scratch, jacp, jacr, site)
        jacobian = np.vstack((jacp[:, dadr], jacr[:, dadr]))
        error = np.r_[position_error, rotation_error]
        dq = jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + .004 * np.eye(6), error)
        scratch.qpos[qadr] = np.clip(
            scratch.qpos[qadr] + np.clip(dq, -.12, .12), low, high)
    return False


def pose_configuration(env, position, quaternion):
    """Return a full-pose IK seed for the OSC nullspace posture objective."""
    result = can_reach_pose(env, position, quaternion,
                            position_tolerance=.005,
                            orientation_tolerance=.025, return_solution=True)
    return result if isinstance(result, np.ndarray) else None


def validate_cartesian_path(env, start, waypoints, quaternion, spacing=.02):
    """Sequential full-pose configurations for the complete proposed polyline."""
    ctrl=env.robots[0].part_controllers['right']
    full=np.asarray(env.sim.data.qpos).copy();seed=full[ctrl.qpos_index].copy()
    joints=[env.sim.model.joint_name2id(n) for n in env.robots[0].robot_model.arm_joints]
    limits=np.asarray(env.sim.model.jnt_range[joints]);previous=np.asarray(start)
    samples=0;minimum=float('inf')
    for waypoint in waypoints:
        waypoint=np.asarray(waypoint)
        count=max(2,int(np.ceil(np.linalg.norm(waypoint-previous)/spacing))+1)
        for f in np.linspace(0,1,count)[1:]:
            point=previous+f*(waypoint-previous)
            q=can_reach_pose(env,point,quaternion,return_solution=True,seed=seed,
                             position_tolerance=.005,orientation_tolerance=.025)
            if not isinstance(q,np.ndarray):return dict(ok=False,reason='sequential_ik_not_found',samples=samples)
            margin=float(np.min(np.minimum(q-limits[:,0],limits[:,1]-q)))
            proposed=full.copy();proposed[ctrl.qpos_index]=q
            if margin<.015 or np.max(np.abs(q-seed))>.20 or not joint_path_clear(env,full,proposed):
                return dict(ok=False,reason='configuration_segment_rejected',samples=samples,margin_rad=margin)
            samples+=1;minimum=min(minimum,margin);seed=q;full=proposed
        previous=waypoint
    return dict(ok=True,samples=samples,min_margin_rad=minimum,collision_source='simulator_adapter')
