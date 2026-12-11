"""Perception-driven servo loops for orthogonal motion primitives."""
from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import math
import time

import numpy as np


@dataclass
class MotionReport:
    success: bool = False
    reason: str = ""
    residual: float = float("inf")
    replans: int = 0
    waits: int = 0
    trace: list = field(default_factory=list)
    checks: dict = field(default_factory=dict)


def _clear(evidence):
    return isinstance(evidence, dict) and evidence.get("state") == "clear"


def route(start, goal, check, reachable, step, radius=.10,
          deadline=float("inf")):
    """Rebuild a small visibility graph from the latest perception."""
    direct = check(start, goal, step)
    if _clear(direct) and reachable(goal):
        return [goal], direct
    direction = goal - start
    length = float(np.linalg.norm(direction))
    if length < 1e-8:
        return [], direct
    direction /= length
    basis = np.eye(3)[int(np.argmin(np.abs(direction)))]
    side = np.cross(direction, basis)
    side /= max(float(np.linalg.norm(side)), 1e-9)
    other_axis = np.cross(direction, side)
    nodes = [start, goal]
    for fraction in (.20, .40, .60, .80):
        center = start + fraction * (goal - start)
        for scale in (.65, 1.0):
            for offset in (side, -side, other_axis, -other_axis):
                if time.monotonic() >= deadline:
                    return None, direct
                point = center + radius * scale * offset
                if reachable(point):
                    nodes.append(point)
    queue = [(0.0, 0)]
    cost = {0: 0.0}
    previous, edges = {}, {}
    while queue:
        if time.monotonic() >= deadline:
            return None, direct
        score, index = heapq.heappop(queue)
        if score > cost[index]:
            continue
        if index == 1:
            path = []
            while index:
                path.append(nodes[index])
                index = previous[index]
            return path[::-1], direct
        for destination in range(1, len(nodes)):
            if destination == index:
                continue
            pair = (index, destination)
            if pair not in edges:
                edges[pair] = check(nodes[index], nodes[destination], step)
            if not _clear(edges[pair]):
                continue
            candidate = score + float(np.linalg.norm(
                nodes[destination] - nodes[index]))
            if candidate < cost.get(destination, float("inf")):
                cost[destination] = candidate
                previous[destination] = index
                heapq.heappush(queue, (candidate, destination))
    return None, direct


def _clear_prefix(start, target, check_corridor, step, reachable=None):
    if check_corridor is None:
        return None
    start = np.asarray(start, dtype=float)
    target = np.asarray(target, dtype=float)
    dist = float(np.linalg.norm(target - start))
    if dist < 0.03:
        return None
    for alpha in (0.75, 0.5, 0.35, 0.25, 0.15):
        if dist * alpha < 0.025:
            continue
        point = start + alpha * (target - start)
        if reachable is not None and not reachable(point):
            continue
        ev = check_corridor(start, point, step)
        if _clear(ev):
            return point.tolist()
    return None


def _arm_diagnostic(reason, start, target, evidence, check_corridor, step, reachable=None):
    samples = max(1, int(evidence.get("samples", 0))) if isinstance(evidence, dict) else 1
    unknown = int(evidence.get("unknown", 0)) if isinstance(evidence, dict) else 0
    occupied = int(evidence.get("occupied", 0)) if isinstance(evidence, dict) else 0
    prefix = _clear_prefix(start, target, check_corridor, step, reachable)
    hint = (
        "Use world.check_arm_path to test clear side/up/prefix moves, or rotate wrist with "
        "api.set_eef_orientation to scan unknown space before translating."
        if reason == "path_evidence_insufficient"
        else "Inspect obstacles or test alternative waypoints with world.check_arm_path."
    )
    return {
        "reason": reason,
        "state": evidence.get("state") if isinstance(evidence, dict) else None,
        "unknown": unknown,
        "occupied": occupied,
        "samples": samples,
        "unknown_fraction": round(unknown / samples, 3),
        "start": np.asarray(start, dtype=float).tolist(),
        "target": np.asarray(target, dtype=float).tolist(),
        "clear_prefix_point": prefix,
        "recovery_hint": hint,
    }


def execute_translation(ctx, target, reachable, target_check=None,
                        tolerance=.012, max_steps=180, max_seconds=90,
                        max_replans=10, wait_budget=15, target_provider=None):
    """Revalidate a route, execute a guarded short segment, then fuse again."""
    import os
    max_seconds=float(os.environ.get('HARNESS_TRANSLATION_MAX_SECONDS',max_seconds))
    if math.isnan(max_seconds) or max_seconds<=0:raise ValueError('invalid translation wall-clock budget')
    deadline = time.monotonic() + max_seconds
    report = MotionReport()
    start_step=ctx.step_count
    segment_limit=max(1,min(12,int(os.environ.get('HARNESS_TRANSLATION_SEGMENT_STEPS','12'))))
    # No unchecked batching on adapters without a current-observation gate.
    if not callable(getattr(ctx,'fast_motion_check',None)):segment_limit=1
    obs = ctx.observe_now(force=True)
    initial = ctx.capture_invariants(obs)
    path, settled = [], 0
    best, no_progress = float("inf"), 0
    progress_step=ctx.step_count
    unknown_reroute_residual = None
    for iteration in range(max_steps + 1):
        frame = ctx.perception_frame(obs)
        if target_provider is not None:
            updated = np.asarray(target_provider(), dtype=float)
            if updated.shape != (3,) or not np.all(np.isfinite(updated)):
                report.reason = "invalid_live_target"
                break
            if np.linalg.norm(updated-target) > .003:
                # Tracking updates are servo setpoint changes, not recovery
                # searches. Retarget the terminal segment and recheck it below.
                if path:
                    path[-1] = updated.copy()
                settled = 0
                report.trace.append({"step":ctx.step_count,
                                     "event":"target_updated",
                                     "target":updated.tolist()})
            target = updated.copy()
            if path:
                path[-1] = target.copy()
        position = ctx.eef_pos(obs)
        residual = float(np.linalg.norm(target - position))
        report.residual = residual
        invariant = ctx.check_invariants(
            obs, initial, preserve=("base", "torso", "gripper", "orientation"))
        reference = target_check() if target_check else ""
        health = ctx.perception_health(frame)
        report.checks.update(
            world_version=frame["world_version"], world_step=frame["world_step"],
            final_target_check=reference or "fresh",
            perception_health=health or "healthy")
        if invariant:
            report.reason = invariant
            break
        if time.monotonic() >= deadline or ctx.step_count-start_step >= max_steps or iteration == max_steps:
            report.reason = "motion_budget_exhausted"
            break
        if reference or health:
            reason = reference or health
            if report.waits >= wait_budget:
                report.reason = reason
                break
            report.waits += 1
            path = []
            obs = ctx.step(arm6=np.zeros(6))
            report.trace.append({"step": ctx.step_count,
                                 "event": "wait_for_evidence",
                                 "reason": reason,
                                 "world": frame["world_version"]})
            continue
        if residual <= tolerance and frame.get("eef_speed_m_s", 0.) <= .025:
            settled += 1
            if settled >= 3:
                report.success = True
                break
            obs = ctx.step(arm6=np.zeros(6))
            continue
        settled = 0
        if path and np.linalg.norm(path[0] - position) <= tolerance:
            path.pop(0)
        if path:
            evidence = ctx.check_corridor(position, path[0], ctx.step_count)
            report.checks["latest_path_evidence"] = evidence
            if not _clear(evidence):
                invalidated_target = path[0].copy()
                report.trace.append({"step": ctx.step_count,
                                     "event": "path_invalidated",
                                     "evidence": evidence})
                path = []
                if evidence.get('state') == 'unknown':
                    # First attempt a known-clear alternative using the same
                    # world. Repeated invalidation without measured progress
                    # must yield for observation rather than spin searches.
                    if unknown_reroute_residual is None or residual < unknown_reroute_residual-.02:
                        unknown_reroute_residual = residual
                        report.trace.append({'step':ctx.step_count,
                            'event':'try_clear_alternative','residual':residual})
                    else:
                        report.reason = 'path_evidence_insufficient'
                        report.checks['recovery_request'] = {
                            'kind':'active_observation','condition':'unknown_without_progress',
                            'start':position.tolist(),'target':invalidated_target.tolist(),
                            'observed_step':ctx.step_count,'evidence':evidence}
                        report.checks['motion_diagnostic'] = _arm_diagnostic(
                            report.reason, position, invalidated_target, evidence,
                            ctx.check_corridor, ctx.step_count, reachable)
                        break
        if not path:
            if report.replans >= max_replans:
                report.reason = "motion_replan_budget_exhausted"
                break
            plan_started=time.monotonic()
            path, direct = route(position, target, ctx.check_corridor,
                                 reachable, ctx.step_count, deadline=deadline)
            report.replans += 1
            report.checks["latest_direct_evidence"] = direct
            report.checks['last_planning_seconds']=time.monotonic()-plan_started
            report.trace.append({
                "step": ctx.step_count, "event": "plan",
                "world": frame["world_version"],
                "path": None if path is None else [p.tolist() for p in path],
                "direct": direct})
            if path is None:
                if time.monotonic()>=deadline:
                    report.reason='motion_planning_timeout'
                    report.checks['blocking_condition']=direct
                    break
                if direct.get('state') == 'unknown':
                    report.reason = 'path_evidence_insufficient'
                    report.checks['recovery_request'] = {
                        'kind':'active_observation', 'condition':'no_checked_route',
                        'start':position.tolist(), 'target':target.tolist(),
                        'observed_step':ctx.step_count, 'evidence':direct}
                    report.checks['motion_diagnostic'] = _arm_diagnostic(
                        report.reason, position, target, direct,
                        ctx.check_corridor, ctx.step_count, reachable)
                    break
                if report.waits >= wait_budget:
                    report.reason = ("path_occluded"
                                     if direct.get("state") == "blocked"
                                     else "path_evidence_insufficient")
                    report.checks['motion_diagnostic'] = _arm_diagnostic(
                        report.reason, position, target, direct,
                        ctx.check_corridor, ctx.step_count, reachable)
                    break
                report.waits += 1
                obs = ctx.step(arm6=np.zeros(6))
                continue
            from embodied_cap_harness.motion.reachability import validate_cartesian_path
            configuration = validate_cartesian_path(ctx.env,position,path,initial['orientation'])
            report.checks['route_configuration'] = configuration
            if not configuration['ok']:
                report.reason = 'route_configuration_rejected'
                break
        waypoint = path[0]
        error = waypoint - position
        waypoint_distance = float(np.linalg.norm(error))
        if residual < best - .002:
            best, no_progress,progress_step = residual, 0,ctx.step_count
        else:
            no_progress=ctx.step_count-progress_step
        if no_progress >= 25:
            controller = ctx.env.robots[0].part_controllers['right']
            q = np.asarray(ctx.env.sim.data.qpos)[controller.qpos_index]
            limits = []
            for name in ctx.env.robots[0].robot_model.arm_joints:
                joint_id = ctx.env.sim.model.joint_name2id(name)
                limits.append(ctx.env.sim.model.jnt_range[joint_id])
            limits = np.asarray(limits)
            margins = np.minimum(q-limits[:,0],limits[:,1]-q)
            report.checks['joint_limit_margins_rad'] = margins.tolist()
            if np.min(margins) < .01:
                report.reason = 'joint_limit_stall'
                report.checks['limiting_joint_index'] = int(np.argmin(margins))
                break
            report.trace.append({"step": ctx.step_count,
                                 "event": "stagnation_replan",
                                 "residual": residual})
            path, no_progress,progress_step = [], 0,ctx.step_count
            continue
        controller = ctx.env.robots[0].part_controllers["right"]
        # A zero OSC delta reanchors to the achieved pose at every step.
        # Keep the primitive's original orientation as an explicit feedback
        # objective instead of accumulating the achieved orientation drift.
        # The fast loop detects arrival every control tick; do not impose a
        # fixed-distance heuristic that degenerates into repeated full fusion.
        segment_steps=min(segment_limit,
            max_steps-(ctx.step_count-start_step),max(1,int(ctx.env.control_freq*.6)))
        executed=0
        try:
            for micro in range(segment_steps):
                position=ctx.eef_pos(obs)
                error=waypoint-position
                distance=float(np.linalg.norm(error))
                if micro and time.monotonic()>=deadline:break
                final_error=float(np.linalg.norm(target-position))
                robot=getattr(getattr(ctx,'robot_estimator',None),'latest',None)
                speed=getattr(robot,'eef_speed',0.)
                inside=final_error<=tolerance and speed<=.025
                settled=settled+1 if inside else 0
                if settled>=3 or (distance<=tolerance and final_error>tolerance):break
                if micro:
                    invariant=ctx.check_invariants(obs,initial,
                        preserve=('base','torso','gripper','orientation'))
                    if invariant:
                        report.reason=invariant;break
                    gate=ctx.fast_motion_check(obs,ctx.step_count,position,waypoint)
                    report.checks['latest_fast_evidence']=gate
                    if not _clear(gate):
                        report.trace.append({'step':ctx.step_count,'event':'segment_interrupted','evidence':gate})
                        # Publish the current evidence; the outer loop must
                        # revalidate target and remaining route before moving.
                        # Unknown can be temporary
                        # self-occlusion, so it requests fusion, not a route
                        # failure. The outer loop checks the remaining path
                        # against the newly published world before any action.
                        break
                local=controller.origin_ori.T@error if controller.input_ref_frame=='base' else error
                gain=12. if distance>.025 else 7.
                command=np.clip(local*gain,-.35,.35)
                orientation_error=quaternion_error(initial['orientation'],ctx.eef_quat(obs))
                angular=controller.origin_ori.T@orientation_error if controller.input_ref_frame=='base' else orientation_error
                action=np.zeros(6) if inside else np.r_[command,np.clip(angular*2.5,-.25,.25)]
                if segment_steps==1:
                    obs=ctx.step(arm6=action)
                else:
                    obs=ctx.step(arm6=action,update_world=False)
                executed+=1
        finally:
            if segment_steps>1 and executed:ctx.flush_world(obs)
        report.checks['segment_step_limit']=segment_limit
        report.checks['last_segment_steps']=executed
        if report.reason:break
        report.trace.append({"step": ctx.step_count, "event": "servo_step",
                             "residual": residual,
                             "waypoint_residual": waypoint_distance,
                             "orientation_error_rad": float(np.linalg.norm(orientation_error)),
                             "world": frame["world_version"]})
    return report


def quaternion_error(target, current):
    """Shortest axis-angle error for xyzw quaternions."""
    target = np.asarray(target, dtype=float)
    current = np.asarray(current, dtype=float)
    target /= max(np.linalg.norm(target), 1e-12)
    current /= max(np.linalg.norm(current), 1e-12)
    x1, y1, z1, w1 = target
    x2, y2, z2, w2 = -current[0], -current[1], -current[2], current[3]
    q = np.array([w1*x2 + x1*w2 + y1*z2 - z1*y2,
                  w1*y2 - x1*z2 + y1*w2 + z1*x2,
                  w1*z2 + x1*y2 - y1*x2 + z1*w2,
                  w1*w2 - x1*x2 - y1*y2 - z1*z2])
    if q[3] < 0:
        q = -q
    norm = float(np.linalg.norm(q[:3]))
    if norm < 1e-9:
        return np.zeros(3)
    angle = 2.0 * math.atan2(norm, float(np.clip(q[3], -1, 1)))
    return q[:3] * angle / norm


def execute_orientation(ctx, target_quat, pose_reachable, target_check=None,
                        tolerance=.035, max_steps=120):
    report = MotionReport()
    obs = ctx.observe_now(force=True)
    initial = ctx.capture_invariants(obs)
    settled = 0
    for iteration in range(max_steps + 1):
        frame = ctx.perception_frame(obs)
        error = quaternion_error(target_quat, ctx.eef_quat(obs))
        report.residual = float(np.linalg.norm(error))
        invariant = ctx.check_invariants(
            obs, initial, preserve=("base", "torso", "gripper"))
        position_drift = float(np.linalg.norm(
            ctx.eef_pos(obs) - initial["position"]))
        report.checks["position_drift_m"] = position_drift
        if position_drift > .08:
            invariant = "unexpected_eef_translation"
        reference = target_check() if target_check else ""
        health=ctx.perception_health(frame)
        if invariant or reference or health:
            report.reason = invariant or reference or health
            break
        if iteration == max_steps:
            report.reason = "orientation_budget_exhausted"
            break
        # Full-pose reachability was validated on the loop precondition.  A
        # scratch IK solve from every intermediate state is discontinuous and
        # can reject a valid trajectory near a different IK branch.  Runtime
        # safety is instead enforced by measured pose invariants and controller
        # / joint limits.
        if report.residual <= tolerance and position_drift <= .012:
            settled += 1
            if settled >= 3:
                report.success = True
                break
            obs = ctx.step(arm6=np.zeros(6))
            continue
        settled = 0
        controller = ctx.env.robots[0].part_controllers["right"]
        position_error = initial["position"] - ctx.eef_pos(obs)
        if controller.input_ref_frame == "base":
            local = controller.origin_ori.T @ error
            local_position = controller.origin_ori.T @ position_error
        else:
            local, local_position = error, position_error
        command = np.clip(local * 2.5, -.35, .35)
        translation = np.clip(local_position * 12.0, -.25, .25)
        obs = ctx.step(arm6=np.r_[translation, command])
        report.trace.append({"step": ctx.step_count,
                             "event": "orientation_servo",
                             "residual_rad": report.residual,
                             "world": frame["world_version"]})
    return report


def _yaw(quaternion):
    x, y, z, w = np.asarray(quaternion, dtype=float)
    return math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))


def _wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def execute_base(ctx, target, tolerance_xy=.012, tolerance_yaw=.035,
                 max_steps=240):
    report = MotionReport()
    obs = ctx.observe_now(force=True)
    initial = ctx.capture_invariants(obs)
    settled, waypoints = 0, []
    wait_budget, replan_budget = 12, 6
    for iteration in range(max_steps + 1):
        frame = ctx.perception_frame(obs)
        pose=ctx.base_pose(obs) if callable(getattr(ctx,'base_pose',None)) else np.r_[obs['robot0_base_pos'][:2],_yaw(obs['robot0_base_quat'])]
        position = np.r_[pose[:2],obs['robot0_base_pos'][2]]
        yaw = float(pose[2])
        delta = target[:2] - position[:2]
        yaw_error = _wrap(target[2] - yaw)
        residual_xy = float(np.linalg.norm(delta))
        report.residual = max(residual_xy, abs(yaw_error))
        invariant = ctx.check_invariants(
            obs, initial, preserve=("torso", "gripper"),
            arm_joint_tolerance=.08)
        health = ctx.perception_health(frame)
        if invariant or health:
            report.reason = invariant or health
            break
        if iteration == max_steps:
            report.reason = "base_budget_exhausted"
            break
        final_xy = float(np.linalg.norm(target[:2] - position[:2]))
        final_yaw = abs(_wrap(target[2] - yaw))
        if final_xy <= tolerance_xy and final_yaw <= tolerance_yaw:
            settled += 1
            if settled >= 3:
                report.success = True
                report.residual = max(final_xy, final_yaw)
                break
            obs = ctx.step(base=np.zeros(3), arm6=np.zeros(6))
            continue
        settled = 0
        if waypoints and np.linalg.norm(waypoints[0][:2] - position[:2]) <= tolerance_xy:
            waypoints.pop(0)
        destination = waypoints[0] if waypoints else target
        # A yaw goal already inside the XY acceptance region does not request
        # translation back through the robot's self-occluded interior. Check
        # rotation at the CURRENT centre; drift beyond tolerance still requires
        # an independently checked translational path.
        if not waypoints and residual_xy<=tolerance_xy:
            destination=np.r_[position[:2],target[2]]
        evidence = ctx.check_base_path(position, destination, ctx.step_count)
        report.checks["latest_path_evidence"] = evidence
        if evidence.get("state") == "unknown":
            if report.waits >= wait_budget:
                report.reason = "base_path_evidence_insufficient"
                report.checks["motion_diagnostic"] = {
                    "reason": report.reason,
                    "blocking_source": evidence.get("reason") or "visual_corridor_unknown",
                    "current_base_pose": [float(position[0]), float(position[1]), float(yaw)],
                    "target_pose": [float(target[0]), float(target[1]), float(target[2])],
                    "recovery_hint": "Use world.check_base_path to test shorter or rotated poses; move away from obstacles or rotate in place to observe.",
                }
                break
            report.waits += 1
            obs = ctx.step(base=np.zeros(3), arm6=np.zeros(6))
            report.trace.append({"step": ctx.step_count,
                                 "event": "base_wait_for_evidence",
                                 "evidence": evidence})
            continue
        if evidence.get("state") == "blocked":
            if report.replans >= replan_budget:
                report.reason = "base_route_not_found"
                report.checks["motion_diagnostic"] = {
                    "reason": report.reason,
                    "blocking_source": evidence.get("reason") or "visual_corridor_blocked",
                    "current_base_pose": [float(position[0]), float(position[1]), float(yaw)],
                    "target_pose": [float(target[0]), float(target[1]), float(target[2])],
                    "recovery_hint": "Use world.robot()['base_forward_xy'] and world.check_base_path to find a collision-free retreat or lateral offset.",
                }
                break
            report.replans += 1
            direct = target[:2] - position[:2]
            length = float(np.linalg.norm(direct))
            candidates = []
            tried = 0
            forward = np.array([math.cos(yaw), math.sin(yaw)])
            left = np.array([-math.sin(yaw), math.cos(yaw)])
            probe_points = []
            if length > 1e-6:
                side = np.array([-direct[1], direct[0]]) / length
                center = position[:2] + .5 * direct
                for offset in (.25, -.25, .40, -.40):
                    probe_points.append(center + offset * side)
                # Bounded retreat-then-shift waypoints for tight kitchen aisles.
                for back in (.15, .25):
                    probe_points.append(position[:2] - back * forward)
                    for lat in (.20, -.20):
                        probe_points.append(position[:2] - back * forward + lat * left)
            for point in probe_points:
                tried += 1
                waypoint = np.array([point[0], point[1], yaw])
                first = ctx.check_base_path(position, waypoint, ctx.step_count)
                second = ctx.check_base_path(waypoint, target, ctx.step_count)
                if _clear(first) and _clear(second):
                    candidates.append(waypoint)
            if not candidates:
                report.reason = "base_route_not_found"
                report.checks["motion_diagnostic"] = {
                    "reason": report.reason,
                    "blocking_source": evidence.get("reason") or "visual_corridor_blocked",
                    "tried_candidates": tried,
                    "current_base_pose": [float(position[0]), float(position[1]), float(yaw)],
                    "target_pose": [float(target[0]), float(target[1]), float(target[2])],
                    "recovery_hint": "Target or path collides with furniture/obstacles. Use world.check_base_path with retreat (-base_forward_xy) or lateral (base_left_xy) offsets.",
                }
                break
            waypoint = min(candidates, key=lambda p: np.linalg.norm(p[:2]-position[:2]))
            waypoints = [waypoint, target.copy()]
            destination = waypoints[0]
            report.trace.append({"step": ctx.step_count,
                                 "event": "base_replan",
                                 "waypoint": waypoint.tolist()})
        delta = destination[:2] - position[:2]
        destination_yaw = target[2] if len(waypoints) <= 1 else yaw
        yaw_error = _wrap(destination_yaw - yaw)
        residual_xy = float(np.linalg.norm(delta))
        report.residual = max(float(np.linalg.norm(target[:2]-position[:2])),
                              abs(_wrap(target[2]-yaw)))
        c, s = math.cos(yaw), math.sin(yaw)
        local = np.array([[c, s], [-s, c]]) @ delta
        # PandaMobile's base action is a normalized joint-velocity request;
        # small Cartesian gains barely overcome wheel / contact damping.
        linear = np.zeros(2) if residual_xy<=tolerance_xy else np.clip(local * 20.0, -.80, .80)
        angular = float(np.clip(yaw_error * 3.0, -.50, .50))
        obs = ctx.step(base=np.r_[linear, angular], arm6=np.zeros(6))
        report.trace.append({"step": ctx.step_count, "event": "base_servo",
                             "xy_residual": residual_xy,
                             "yaw_residual": abs(yaw_error),
                             "world": frame["world_version"]})
    return report
