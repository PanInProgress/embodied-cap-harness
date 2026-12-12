"""Orthogonal perception-driven robot primitives."""
from __future__ import annotations

import enum
from dataclasses import dataclass, field
import numpy as np

from embodied_cap_harness.contracts.types import VerdictState


class FailureLayer(enum.IntEnum):
    NONE = 0
    PERCEPTION = 1
    PARAM = 2
    CONTROL = 3
    PHYSICS = 4
    CONSTRAINT = 5
    PLANNING = 6


@dataclass
class PrimitiveResult:
    name: str
    state: VerdictState
    residual: float = 0.0
    failure_layer: FailureLayer = FailureLayer.NONE
    reason: str = ""
    fallback: str = ""
    steps: int = 0
    world_before: int = -1
    world_after: int = -1
    slot_id: int | None = None
    events_diff: tuple = ()
    checks: dict = field(default_factory=dict)
    final_state: dict = field(default_factory=dict)
    observation_ids: tuple = ()
    observation_step: int = -1
    partial_execution: bool = False
    command_id: str | None = None
    episode_id: str | None = None

    @property
    def assessment(self):
        from embodied_cap_harness.contracts.execution_contract import execution_assessment
        return self.checks.get('execution_assessment') or execution_assessment(self.ok,self.reason,self.failure_layer.name)

    @property
    def ok(self):
        return self.state == VerdictState.HOLDS

    def get(self, key, default=None):
        """Read-only mapping compatibility for generated Python policies."""
        if key.startswith('_'):
            return default
        return getattr(self, key, default)

    def __getitem__(self, key):
        if not isinstance(key, str) or key.startswith('_') or not hasattr(self, key):
            raise KeyError(key)
        return getattr(self, key)


class PrimitiveContext:
    """Owns sensing, constraint checks and the six orthogonal control APIs."""
    def __init__(self, env, world=None, updater=None, segment_fn=None,
                 on_step=None, observe=None, check_corridor=None,
                 check_base_path=None, visibility_map=None, fast_motion_check=None):
        self.env, self.world, self.updater = env, world, updater
        from embodied_cap_harness.backends.robocasa import RoboCasaBackend
        self.backend = RoboCasaBackend(env)
        self.segment_fn, self.on_step, self.observe = segment_fn, on_step, observe
        self.check_corridor, self.check_base_path = check_corridor, check_base_path
        self.visibility_map=visibility_map
        self.fast_motion_check=fast_motion_check
        self._servo_cadence=None
        self.step_count = 0
        self.gripper_closed = False
        self.motion_events = []
        from embodied_cap_harness.motion.servo_state import RobotStateEstimator
        self.robot_estimator = RobotStateEstimator(env)

    def _action(self, arm6=None, gripper=None, base=None, torso=None):
        # Legacy tests construct contexts without __init__; keep that path usable.
        from embodied_cap_harness.backends.robocasa import RoboCasaBackend
        backend = getattr(self, 'backend', None) or RoboCasaBackend(self.env)
        return backend.action(arm6, gripper, base, torso)

    def _gripper(self, close):
        return np.array([1.0 if close else -1.0])

    def step(self, arm6=None, gripper=None, base=None, torso=None, update_world=True):
        from embodied_cap_harness.runtime.command_executor import command_checkpoint
        command_checkpoint()
        if gripper is None:
            gripper = self._gripper(self.gripper_closed)
        before = self.backend.observe()
        obs, _, _, _ = self.backend.step(self._action(
            arm6=arm6, gripper=gripper, base=base, torso=torso))
        self.step_count += 1
        self.robot_estimator.update(obs, self.step_count)
        self.motion_events.append({
            "step": self.step_count,
            "eef_before": self.eef_pos(before).tolist(),
            "eef_after": self.eef_pos(obs).tolist(),
            "arm_command": None if arm6 is None else np.asarray(arm6).tolist(),
            "gripper_command": np.asarray(gripper).tolist(),
            "base_command": None if base is None else np.asarray(base).tolist(),
            "torso_command": None if torso is None else np.atleast_1d(torso).tolist(),
        })
        if update_world:
            if self._servo_cadence is not None:self._servo_cadence.publish(obs)
            elif self.segment_fn is not None:self.segment_fn(obs, self.step_count, force=True)
        if self.on_step is not None:
            self.on_step(obs, self.step_count)
        return obs

    def flush_world(self,obs):
        if self.segment_fn is not None:self.segment_fn(obs,self.step_count,force=True)

    def _configuration_guard(self,indices,goal):
        """Fresh full-robot simulation collision adapter plus visual evidence.

        Unknown visual support falls back to per-tick fusion; it is never
        represented as a new visual clearance certificate.
        """
        def check(obs):
            from embodied_cap_harness.motion.reachability import joint_path_clear
            import mujoco
            full=np.asarray(self.env.sim.data.qpos).copy();proposed=full.copy()
            proposed[np.asarray(indices)]=goal
            if not joint_path_clear(self.env,full,proposed):
                return dict(state='blocked',reason='configuration_path_occluded',
                    source='simulation_full_robot_collision_adapter')
            if not callable(self.fast_motion_check):return dict(state='unknown',reason='no_fast_visual_adapter')
            model=self.env.sim.model._model;data=mujoco.MjData(model);data.qpos[:]=proposed
            mujoco.mj_forward(model,data)
            site=self.env.robots[0].eef_site_id
            site=site['right'] if isinstance(site,dict) else site
            gate=dict(self.fast_motion_check(obs,self.step_count,self.eef_pos(obs),data.site_xpos[site]))
            gate['configuration_source']='simulation_full_robot_collision_adapter'
            return gate
        return check

    def _finish_cadence(self,result,cadence,start):
        result.steps=self.step_count-start
        if self.world is not None:
            snap=self.world.snapshot();result.world_after=snap.version
            result.observation_ids=tuple(f.observation_id for f in snap.current)
            result.observation_step=snap.step
        result.partial_execution=bool(result.steps and not result.ok)
        if result.reason=='configuration_path_occluded':result.failure_layer=FailureLayer.CONSTRAINT
        result.checks.update(segment_step_limit=cadence.period,world_fusion_updates=cadence.flushes,
            fast_feedback_step=self.step_count,latest_fast_evidence=cadence.evidence)
        return result

    def observe_now(self, force=False):
        obs = self.backend.observe(fresh=force)
        self.robot_estimator.update(obs, self.step_count)
        if self.segment_fn is not None:
            self.segment_fn(obs, self.step_count, force=force)
        return obs

    def eef_pos(self, obs):
        return np.asarray(obs["robot0_eef_pos"], dtype=float)

    def eef_quat(self, obs):
        # robosuite 1.5 retains legacy BODY orientation in eef_quat, while
        # eef_pos, OSC ref_ori_mat and scratch IK all use the grip SITE.
        return np.asarray(obs["robot0_eef_quat_site"], dtype=float)

    @staticmethod
    def _aperture(obs):
        return float(np.ptp(np.asarray(obs["robot0_gripper_qpos"], dtype=float)))

    def _torso_qpos(self):
        controller = self.env.robots[0].part_controllers["torso"]
        return float(self.env.sim.data.qpos[np.asarray(controller.qpos_index)][0])

    def _torso_limits(self):
        controller = self.env.robots[0].part_controllers["torso"]
        joint_id = int(controller.joint_indexes["joints"][0])
        low, high = self.env.sim.model.jnt_range[joint_id]
        return [float(low), float(high)]

    def base_pose(self,obs):
        from embodied_cap_harness.motion.reachability import planar_base_pose
        return planar_base_pose(self.env,obs)

    def perception_frame(self, obs):
        snap = self.world.snapshot() if self.world is not None else None
        robot = self.robot_estimator.update(obs, self.step_count)
        base = self.base_pose(obs)
        yaw = float(base[2])
        return {
            "robot_step": robot.step,
            "robot_source": robot.source,
            "eef_speed_m_s": robot.eef_speed,
            "contacts": robot.contacts,
            "world_version": -1 if snap is None else snap.version,
            "world_step": -1 if snap is None else snap.step,
            "slot_count": 0 if snap is None else len(snap.slots),
            "eef_position": self.eef_pos(obs).copy(),
            "eef_quaternion": self.eef_quat(obs).copy(),
            "base_position": np.asarray(obs["robot0_base_pos"]).copy(),
            "base_pose": base.tolist(),
            "base_pose_reference": "yaw_joint_axis_world_xy_and_base_yaw",
            "base_forward_xy": [float(np.cos(yaw)), float(np.sin(yaw))],
            "base_left_xy": [float(-np.sin(yaw)), float(np.cos(yaw))],
            "gripper_aperture": self._aperture(obs),
            "torso_position": self._torso_qpos(),
            "torso_limits": self._torso_limits(),
            "arm_translation_budget_m": 0.45,
            "base_translation_budget_m": 1.0,
        }

    def perception_health(self, frame):
        if self.check_corridor is None:
            return "no_motion_evidence"
        cadence=self._servo_cadence
        allowed=1 if cadence is None or cadence.checked!=self.step_count or cadence.evidence.get('state')!='clear' else cadence.period
        if frame["world_step"] >= 0 and self.step_count - frame["world_step"] > allowed:
            return "perception_stale"
        return ""

    def capture_invariants(self, obs):
        return {
            "base": np.asarray(obs["robot0_base_pos"]).copy(),
            "base_quaternion": np.asarray(obs['robot0_base_quat']).copy(),
            "torso": self._torso_qpos(),
            "gripper": self._aperture(obs),
            "gripper_command": self.gripper_closed,
            "position": self.eef_pos(obs).copy(),
            "orientation": self.eef_quat(obs).copy(),
            "arm_joints": np.asarray(obs["robot0_joint_pos"]).copy(),
        }

    def check_invariants(self, obs, initial, preserve=(),
                         arm_joint_tolerance=None):
        from embodied_cap_harness.motion.motion_loop import quaternion_error
        if self._servo_cadence is not None:
            reason=self._servo_cadence.reason(obs)
            if reason:return reason
        if not np.all(np.isfinite(self.eef_pos(obs))) or not np.all(
                np.isfinite(np.asarray(obs['robot0_joint_pos']))):
            return 'invalid_robot_observation'
        if "base" in preserve and np.linalg.norm(
                np.asarray(obs["robot0_base_pos"]) - initial["base"]) > .015:
            return "unexpected_base_motion"
        if "base" in preserve and 'base_quaternion' in initial:
            if np.linalg.norm(quaternion_error(initial['base_quaternion'],
                    np.asarray(obs['robot0_base_quat']))) > .05:
                return 'unexpected_base_rotation'
        if "torso" in preserve and abs(self._torso_qpos() - initial["torso"]) > .012:
            return "unexpected_torso_motion"
        # Orthogonality preserves the commanded gripper mode.  Its measured
        # aperture may still settle or change under contact; set_gripper owns
        # aperture convergence and grasp verification owns object attachment.
        if ("gripper" in preserve and
                self.gripper_closed != initial["gripper_command"]):
            return "unexpected_gripper_command"
        if "position" in preserve and np.linalg.norm(
                self.eef_pos(obs) - initial["position"]) > .025:
            return "unexpected_eef_translation"
        if "orientation" in preserve and np.linalg.norm(quaternion_error(
                initial["orientation"], self.eef_quat(obs))) > .14:
            return "unexpected_eef_rotation"
        if arm_joint_tolerance is not None and np.linalg.norm(
                np.asarray(obs["robot0_joint_pos"]) - initial["arm_joints"],
                ord=np.inf) > arm_joint_tolerance:
            return "unexpected_arm_motion"
        return ""

    def _before(self):
        return self.world.snapshot().version if self.world is not None else -1

    def _invalid(self, name, before, reason, layer=FailureLayer.PARAM,
                 checks=None):
        result = self._result(name, before, 0.0, False, layer, reason)
        result.checks = checks or {}
        return result

    def _from_report(self, name, before, start, report):
        layer = FailureLayer.CONTROL
        if report.reason in {
                "no_motion_evidence", "perception_stale", "part_occluded",
                "slot_stale", "path_evidence_insufficient",
                "base_path_evidence_insufficient"}:
            layer = FailureLayer.PERCEPTION
        elif report.reason in {
                "path_occluded", "base_path_occluded", "pose_unreachable",
                "target_unreachable"}:
            layer = FailureLayer.CONSTRAINT
        elif report.reason in {"motion_replan_budget_exhausted",
                               "motion_planning_timeout", "base_route_not_found"}:
            layer = FailureLayer.PLANNING
        elif report.reason.startswith("unexpected") or report.reason == "force_limit_exceeded":
            layer = FailureLayer.PHYSICS
        result = self._result(
            name, before, report.residual, report.success,
            FailureLayer.NONE if report.success else layer, report.reason,
            "reobserve" if layer == FailureLayer.PERCEPTION else "replan")
        result.steps = self.step_count - start
        result.checks = {
            **report.checks, "internal_replans": report.replans,
            "internal_waits": report.waits, "loop_trace": report.trace}
        return result

    def move_arm(self, target, target_check=None, tol=.012, max_steps=180,
                 target_provider=None):
        """Free-space end-effector translation; orientation is invariant."""
        from embodied_cap_harness.motion.motion_loop import execute_translation
        from embodied_cap_harness.motion.reachability import can_reach_pose
        before, start = self._before(), self.step_count
        target = np.asarray(target, dtype=float)
        checks = {"target_shape": list(target.shape),
                  "target_finite": bool(np.all(np.isfinite(target)))}
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            return self._invalid("move_arm", before, "invalid_target", checks=checks)
        obs = self.observe_now(force=True)
        distance = float(np.linalg.norm(target - self.eef_pos(obs)))
        checks["requested_distance_m"] = distance
        if distance > .45:
            return self._invalid("move_arm", before, "translation_budget_exceeded",
                                 FailureLayer.CONSTRAINT, checks)
        if self.check_corridor is None:
            return self._invalid("move_arm", before, "no_motion_evidence",
                                 FailureLayer.PERCEPTION, checks)
        reason = target_check() if target_check else ""
        if reason:
            return self._invalid("move_arm", before, reason,
                                 FailureLayer.PERCEPTION, checks)
        hold_quaternion = self.eef_quat(obs).copy()
        from embodied_cap_harness.motion.reachability import pose_configuration
        posture = pose_configuration(self.env,target,hold_quaternion)
        if posture is None and not can_reach_pose(self.env, target, hold_quaternion):
            return self._invalid("move_arm", before, "target_pose_unreachable",
                                 FailureLayer.CONSTRAINT, checks)
        # OSC has an explicit nullspace posture objective. Its default home
        # posture can oppose the task near joint limits. Bias toward a valid
        # full-pose IK configuration while keeping Cartesian feedback active.
        from embodied_cap_harness.motion.reachability import pose_configuration
        controller = self.env.robots[0].part_controllers['right']
        saved_posture = controller.initial_joint.copy()
        try:
            if posture is not None:
                controller.initial_joint = posture.copy()
            report = execute_translation(
                self, target, lambda p: pose_configuration(self.env,p,hold_quaternion) is not None
                    or can_reach_pose(self.env,p,hold_quaternion),
                target_check=target_check, tolerance=tol, max_steps=max_steps,
                target_provider=target_provider)
            report.checks['ik_posture_bias'] = None if posture is None else posture.tolist()
        finally:
            controller.initial_joint = saved_posture
        report.checks.update(checks)
        return self._from_report("move_arm", before, start, report)

    def set_eef_orientation(self, quaternion, target_check=None,
                            tol=.035, max_steps=120):
        """Rotate the end effector while preserving translation."""
        from embodied_cap_harness.motion.motion_loop import execute_orientation
        from embodied_cap_harness.motion.reachability import can_reach_pose
        before, start = self._before(), self.step_count
        target = np.asarray(quaternion, dtype=float)
        if target.shape != (4,) or not np.all(np.isfinite(target)) or np.linalg.norm(target) < 1e-8:
            return self._invalid("set_eef_orientation", before, "invalid_orientation")
        target /= np.linalg.norm(target)
        obs = self.observe_now(force=True)
        solution=can_reach_pose(self.env,self.eef_pos(obs),target,return_solution=True)
        if not isinstance(solution,np.ndarray):
            return self._invalid("set_eef_orientation", before, "pose_unreachable",
                                 FailureLayer.CONSTRAINT)
        from embodied_cap_harness.motion.servo_cadence import servo_cadence
        indices=self.env.robots[0].part_controllers['right'].qpos_index
        with servo_cadence(self,'orientation',5,self._configuration_guard(indices,solution)) as cadence:
            report=execute_orientation(self,target,lambda p,q:can_reach_pose(self.env,p,q),
                target_check=target_check,tolerance=tol,max_steps=max_steps)
        if report.success and target_check:
            reason=target_check()
            if reason:report.success=False;report.reason=reason
        result=self._from_report('set_eef_orientation',before,start,report)
        return self._finish_cadence(result,cadence,start)

    def set_gripper(self,closed,settle_steps=35):
        from embodied_cap_harness.motion.servo_cadence import servo_cadence
        start=self.step_count
        with servo_cadence(self,'gripper',5) as cadence:
            result=self._set_gripper_servo(closed,settle_steps)
        result.checks.update(segment_step_limit=cadence.period,world_fusion_updates=cadence.flushes,
            feedback='aperture+robot_state_every_control_step')
        return self._finish_cadence(result,cadence,start)

    def _set_gripper_servo(self, closed, settle_steps=35):
        """Servo finger aperture; this does not assert grasp success."""
        before, start = self._before(), self.step_count
        if type(settle_steps) is not int or not 3 <= settle_steps <= 200:
            return self._invalid('set_gripper', before, 'invalid_step_budget')
        if type(closed) is not bool:
            return self._invalid("set_gripper", before, "invalid_gripper_command")
        obs = self.observe_now(force=True)
        initial = self.capture_invariants(obs)
        self.gripper_closed = closed
        stable, previous, trace = 0, self._aperture(obs), []
        for _ in range(settle_steps):
            reason = self.check_invariants(
                obs, initial, preserve=("base", "torso", "position", "orientation"))
            if reason:
                return self._invalid("set_gripper", before, reason,
                                     FailureLayer.PHYSICS, {"loop_trace": trace})
            obs = self.step(arm6=np.zeros(6))
            aperture = self._aperture(obs)
            stable = stable + 1 if abs(aperture - previous) <= .0008 else 0
            previous = aperture
            reached = aperture <= .008 if closed else aperture >= .065
            # Closing on an object may stop above the empty-hand aperture.
            # This confirms the actuator settled, not that attachment holds.
            if closed and stable >= 3 and aperture < initial['gripper']-.002:
                reached = True
            trace.append({"step": self.step_count, "aperture_m": aperture,
                          "stable_frames": stable,
                          "world": self.perception_frame(obs)["world_version"]})
            if reached and stable >= 3:
                result = self._result("set_gripper", before, 0.0, True)
                result.steps = self.step_count - start
                result.checks = {"aperture_m": aperture,
                                 "stable_frames": stable, "loop_trace": trace}
                return result
        residual = max(0.0, aperture - .008 if closed else .065 - aperture)
        result = self._result("set_gripper", before, residual, False,
                              FailureLayer.CONTROL, "aperture_not_confirmed",
                              "reobserve")
        result.steps = self.step_count - start
        result.checks = {"aperture_m": aperture,
                         "stable_frames": stable, "loop_trace": trace}
        return result

    def move_base(self, target_pose, max_steps=240):
        """Servo planar base world x, world y and yaw."""
        from embodied_cap_harness.motion.motion_loop import execute_base
        before, start = self._before(), self.step_count
        target = np.asarray(target_pose, dtype=float)
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            return self._invalid("move_base", before, "invalid_base_target")
        if self.check_base_path is None:
            return self._invalid("move_base", before, "no_base_motion_evidence",
                                 FailureLayer.PERCEPTION)
        obs = self.observe_now(force=True)
        if np.linalg.norm(target[:2] - self.base_pose(obs)[:2]) > 1.0:
            return self._invalid("move_base", before, "base_motion_budget_exceeded",
                                 FailureLayer.CONSTRAINT)
        return self._from_report(
            "move_base", before, start,
            execute_base(self, target, max_steps=max_steps))

    def move_torso(self,target_position,tol=.006,max_steps=100):
        # Let the existing input contract reject malformed targets before
        # constructing a CAD goal or entering a fusion cadence.
        if (type(target_position) not in (int,float) or not np.isfinite(target_position)
                or not np.isfinite(tol) or tol<=0 or type(max_steps) is not int or not 3<=max_steps<=1000):
            return self._move_torso_servo(target_position,tol,max_steps)
        from embodied_cap_harness.motion.servo_cadence import servo_cadence
        controller=self.env.robots[0].part_controllers['torso']
        start=self.step_count
        with servo_cadence(self,'torso',3,self._configuration_guard(controller.qpos_index,[target_position])) as cadence:
            result=self._move_torso_servo(target_position,tol,max_steps)
        return self._finish_cadence(result,cadence,start)

    def _move_torso_servo(self, target_position, tol=.006, max_steps=100):
        """Servo the torso joint while preserving base and gripper."""
        before, start = self._before(), self.step_count
        if not np.isfinite(tol) or tol <= 0 or type(max_steps) is not int or not 3 <= max_steps <= 1000:
            return self._invalid('move_torso', before, 'invalid_servo_budget')
        if type(target_position) not in (int, float) or not np.isfinite(target_position):
            return self._invalid("move_torso", before, "invalid_torso_target")
        controller = self.env.robots[0].part_controllers["torso"]
        joint_id = int(controller.joint_indexes["joints"][0])
        low, high = self.env.sim.model.jnt_range[joint_id]
        if not low <= target_position <= high:
            current = self._torso_qpos()
            diag = {
                "reason": "torso_limit_exceeded",
                "requested": float(target_position),
                "current": current,
                "limits": [float(low), float(high)],
            }
            return self._invalid("move_torso", before, "torso_limit_exceeded",
                                 FailureLayer.CONSTRAINT,
                                 checks={"requested": float(target_position), "current": current,
                                         "limits": [float(low), float(high)], "motion_diagnostic": diag})
        obs, initial = self.observe_now(force=True), None
        initial = self.capture_invariants(obs)
        settled, trace, residual = 0, [], float("inf")
        for _ in range(max_steps):
            current = self._torso_qpos()
            residual = abs(float(target_position - current))
            reason = self.check_invariants(obs, initial, preserve=("base", "gripper"))
            reason=reason or self.perception_health(self.perception_frame(obs))
            if reason:
                return self._invalid("move_torso", before, reason,
                                     FailureLayer.PHYSICS, {"loop_trace": trace})
            settled = settled + 1 if residual <= tol else 0
            if settled >= 3:
                result = self._result("move_torso", before, residual, True)
                result.steps = self.step_count - start
                result.checks = {"joint_position": current, "loop_trace": trace}
                return result
            command = float(np.clip((target_position - current) * 8.0, -.5, .5))
            obs = self.step(torso=[command], arm6=np.zeros(6))
            trace.append({"step": self.step_count, "residual": residual,
                          "world": self.perception_frame(obs)["world_version"]})
        result = self._result("move_torso", before, residual, False,
                              FailureLayer.CONTROL, "torso_budget_exhausted")
        result.steps = self.step_count - start
        result.checks = {"loop_trace": trace}
        return result

    def compliant_contact(self, target, direction, contact_check,
                          target_check=None, max_force=25.0,
                          min_force=.2, tol=.006, max_steps=80,
                          stop_on_contact=True):
        """Force-limited arm contact mode, mutually exclusive with move_arm."""
        from embodied_cap_harness.motion.reachability import can_reach_pose
        before, start = self._before(), self.step_count
        target, direction = np.asarray(target, float), np.asarray(direction, float)
        if target.shape != (3,) or direction.shape != (3,) or not np.all(np.isfinite(target)) or not np.all(np.isfinite(direction)):
            return self._invalid("compliant_contact", before, "invalid_contact_target")
        norm = float(np.linalg.norm(direction))
        if norm < 1e-8:
            return self._invalid("compliant_contact", before, "invalid_contact_direction")
        direction /= norm
        if (not np.isfinite(max_force) or not np.isfinite(min_force)
                or not 0 <= min_force < max_force or max_force > 25):
            return self._invalid("compliant_contact", before, "invalid_force_bounds")
        if self.check_corridor is None:
            return self._invalid("compliant_contact", before, "no_motion_evidence",
                                 FailureLayer.PERCEPTION)
        obs = self.observe_now(force=True)
        initial = self.capture_invariants(obs)
        travel = float(np.linalg.norm(target - self.eef_pos(obs)))
        checks = {"requested_travel_m": travel, "max_force_n": max_force}
        from embodied_cap_harness.motion.contact_contract import configuration_path
        configuration_evidence=configuration_path(
            self.env,self.eef_pos(obs),target,self.eef_quat(obs))
        checks['configuration_path']=configuration_evidence
        if not configuration_evidence['ok']:
            result=self._invalid('compliant_contact',before,
                configuration_evidence['reason'],FailureLayer.PLANNING,checks)
            result.fallback='reposition_for_joint_margin'
            return result
        # Free-space collision rejection includes the designated terminal
        # contact itself. Check pose feasibility here; the non-contact corridor
        # and per-step force/contact checks below enforce the contact contract.
        if travel > .20 or not can_reach_pose(self.env, target, self.eef_quat(obs)):
            return self._invalid("compliant_contact", before,
                                 "contact_target_unreachable",
                                 FailureLayer.CONSTRAINT, checks)
        free_end = target - direction * min(.03, travel)
        preflight_trace = []
        evidence = self.check_corridor(
            self.eef_pos(obs), free_end, self.step_count)
        for _ in range(12):
            if evidence.get("state") != "unknown":
                break
            reference = target_check() if target_check else ""
            if reference:
                return self._invalid(
                    "compliant_contact", before, reference,
                    FailureLayer.PERCEPTION,
                    {**checks, "preflight_trace": preflight_trace})
            obs = self.step(arm6=np.zeros(6))
            evidence = self.check_corridor(
                self.eef_pos(obs), free_end, self.step_count)
            preflight_trace.append({
                "step": self.step_count, "event": "wait_for_contact_path",
                "evidence": evidence,
                "world": self.perception_frame(obs)["world_version"]})
        checks["approach_evidence"] = evidence
        checks["preflight_trace"] = preflight_trace
        if evidence.get("state") != "clear":
            blocked = evidence.get("state") == "blocked"
            return self._invalid(
                "compliant_contact", before,
                "contact_path_occluded" if blocked else "contact_path_evidence_insufficient",
                FailureLayer.CONSTRAINT if blocked else FailureLayer.PERCEPTION,
                checks)
        stable, trace, residual = 0, [], travel
        from embodied_cap_harness.motion.servo_state import Admittance
        admittance = Admittance()
        progress_origin=self.eef_pos(obs).copy()
        progress_window=[]
        for _ in range(max_steps):
            frame = self.perception_frame(obs)
            current = self.eef_pos(obs)
            displacement=current-progress_origin
            forward=float(displacement@direction)
            lateral=float(np.linalg.norm(displacement-forward*direction))
            progress_window.append(forward)
            controller=self.env.robots[0].part_controllers['right']
            q=np.asarray(self.env.sim.data.qpos)[controller.qpos_index]
            joint_ids=[self.env.sim.model.joint_name2id(n)
                       for n in self.env.robots[0].robot_model.arm_joints]
            limits=np.asarray(self.env.sim.model.jnt_range[joint_ids])
            margins=np.minimum(q-limits[:,0],limits[:,1]-q)
            failure=('contact_joint_limit' if float(np.min(margins))<.005 else
                     'contact_lateral_deviation' if lateral>.015 else
                     'contact_reverse_motion' if forward<-.003 else
                     'contact_no_progress' if len(progress_window)>=10 and
                     progress_window[-1]-progress_window[-10]<.001 else '')
            if failure:
                # Stop advancing. Reposition requires a separately checked
                # free-space plan; never blindly reverse a loaded contact.
                result=self._invalid('compliant_contact',before,failure,
                    FailureLayer.CONTROL,{**checks,'forward_progress_m':forward,
                    'lateral_deviation_m':lateral,'joint_margins_rad':margins.tolist(),
                    'loop_trace':trace})
                result.steps=self.step_count-start
                result.fallback='refresh_geometry_and_preposition'
                return result
            remaining = float(np.dot(target - current, direction))
            if remaining < -.006:
                return self._invalid("compliant_contact", before,
                                     "contact_travel_limit_exceeded",
                                     FailureLayer.CONSTRAINT,
                                     {**checks, "loop_trace": trace})
            if remaining > .03:
                runtime_path = self.check_corridor(
                    current, target - direction * .03, self.step_count)
                if runtime_path.get("state") != "clear":
                    return self._invalid(
                        "compliant_contact", before,
                        "contact_path_changed", FailureLayer.PERCEPTION,
                        {**checks, "runtime_path": runtime_path,
                         "loop_trace": trace})
            contact = contact_check()
            force = float(contact.get("force_n", 0.0))
            residual = float(np.linalg.norm(target - self.eef_pos(obs)))
            reference = target_check() if target_check else ""
            if reference:
                return self._invalid("compliant_contact", before, reference,
                                     FailureLayer.PERCEPTION,
                                     {**checks, "loop_trace": trace})
            invariant = self.check_invariants(
                obs, initial, preserve=("base", "torso", "gripper", "orientation"))
            if invariant:
                return self._invalid("compliant_contact", before, invariant,
                                     FailureLayer.PHYSICS,
                                     {**checks, "loop_trace": trace})
            if contact.get("state") == "unexpected" or force > max_force:
                reason = "force_limit_exceeded" if force > max_force else "unexpected_contact"
                return self._invalid("compliant_contact", before, reason,
                                     FailureLayer.PHYSICS,
                                     {**checks, "contact": contact,
                                      "loop_trace": trace})
            expected = contact.get("state") == "expected" and min_force <= force <= max_force
            stable = stable + 1 if expected else 0
            trace.append({"step": self.step_count, "residual": residual,
                          "contact": contact, "world": frame["world_version"]})
            if stable >= 3 and (stop_on_contact or residual <= tol):
                result = self._result("compliant_contact", before, residual, True)
                result.steps = self.step_count - start
                result.checks = {**checks, "contact": contact,
                                 "stable_frames": stable, "loop_trace": trace}
                return result
            # Hold after measured contact; never advance beyond the target
            # merely because no force has yet been observed.
            velocity = admittance.update(min(3., max_force*.25), force,
                                         1./self.env.control_freq)
            if expected:
                command_world = direction * velocity / self.env.control_freq
            else:
                command_world = (np.zeros(3) if remaining <= 0
                                 else target - self.eef_pos(obs))
            controller = self.env.robots[0].part_controllers["right"]
            local = controller.origin_ori.T @ command_world if controller.input_ref_frame == "base" else command_world
            from embodied_cap_harness.motion.motion_loop import quaternion_error
            angular = quaternion_error(initial['orientation'], self.eef_quat(obs))
            if controller.input_ref_frame == 'base':
                angular = controller.origin_ori.T @ angular
            obs = self.step(arm6=np.r_[np.clip(local * 5.0, -.10, .10),
                                       np.clip(angular*2.5, -.25, .25)])
        result = self._result("compliant_contact", before, residual, False,
                              FailureLayer.CONTROL, "contact_not_confirmed",
                              "reobserve")
        result.steps = self.step_count - start
        result.checks = {**checks, "loop_trace": trace}
        return result

    def _result(self, name, before, residual, ok,
                fail_layer=FailureLayer.NONE, reason="", fallback=""):
        if self.world is not None:
            snap = self.world.snapshot()
            after = snap.version
            diff = tuple(e for e in snap.events if e.version > before)
        else:
            after, diff = -1, ()
        return PrimitiveResult(
            name=name,
            state=VerdictState.HOLDS if ok else VerdictState.VIOLATED,
            residual=float(residual),
            failure_layer=FailureLayer.NONE if ok else fail_layer,
            reason=reason, fallback=fallback,
            world_before=before, world_after=after, events_diff=diff)
