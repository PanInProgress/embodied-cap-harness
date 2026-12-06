"""Deterministic checks for the perception-driven primitive contract."""
import ast
import inspect
import numpy as np

from embodied_cap_harness.motion import motion_loop
from embodied_cap_harness.planning.llm_planner import compile_policy, validate_session
from embodied_cap_harness.motion.primitives import PrimitiveContext


class Controller:
    origin_ori = np.eye(3)
    input_ref_frame = "world"


class Robot:
    part_controllers = {"right": Controller()}


class Environment:
    robots = [Robot()]


class MockContext:
    def __init__(self, blocked=False, unavailable=0):
        self.env = Environment()
        self.step_count = 0
        self.position = np.zeros(3)
        self.blocked = blocked
        self.unavailable = unavailable

    def observe_now(self, force=False):
        return {"position": self.position.copy()}

    def capture_invariants(self, obs):
        return {}

    def perception_frame(self, obs):
        return {"world_version": self.step_count,
                "world_step": self.step_count}

    def perception_health(self, frame):
        return ""

    def check_invariants(self, obs, initial, preserve=()):
        return ""

    def eef_pos(self, obs):
        return obs["position"]

    def check_corridor(self, start, end, step):
        # A thin slab blocks the direct x-axis, but y-offset visibility-graph
        # waypoints remain available.
        crosses = min(start[0], end[0]) <= .04 <= max(start[0], end[0])
        near_axis = max(abs(start[1]), abs(end[1])) < .025
        return {"state": "blocked" if self.blocked and crosses and near_axis
                else "clear"}

    def step(self, arm6=None):
        self.step_count += 1
        if arm6 is not None:
            self.position += np.asarray(arm6[:3]) * .02
        return {"position": self.position.copy()}


def test_translation_and_internal_recovery():
    context = MockContext(blocked=True)
    report = motion_loop.execute_translation(
        context, np.array([.08, 0., 0.]), lambda point: True,
        tolerance=.006, max_steps=100)
    assert report.success, report
    assert report.replans >= 1
    assert any(row["event"] == "plan" for row in report.trace)


def test_target_evidence_wait_is_inside_primitive():
    context = MockContext()
    def target_check():
        return "part_occluded" if context.step_count < 3 else ""
    report = motion_loop.execute_translation(
        context, np.array([.03, 0., 0.]), lambda point: True,
        target_check=target_check, tolerance=.006, max_steps=60)
    assert report.success, report
    assert report.waits == 3


def test_old_motion_functions_are_absent():
    methods = {node.name for node in ast.parse(
        inspect.getsource(PrimitiveContext)).body[0].body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    assert {"move_eef", "grasp", "release", "lift"}.isdisjoint(methods)
    assert {"move_arm", "set_eef_orientation", "set_gripper", "move_base",
            "move_torso", "compliant_contact"} <= methods


def test_policy_uses_atomic_api():
    cfg = {"nodes": [
        {"id": "approach", "op": "move_arm",
         "args": {"candidate_id": "p1"}},
        {"id": "engage", "op": "compliant_contact",
         "args": {"candidate_id": "p1", "intent": "engage"}},
        {"id": "close", "op": "set_gripper",
         "args": {"closed": True}},
    ]}
    validate_session(cfg, {"p1"}, set())
    source = compile_policy(cfg)
    assert "api.move_arm" in source
    assert "api.compliant_contact" in source
    assert "move_candidate" not in source


if __name__ == "__main__":
    test_translation_and_internal_recovery()
    test_target_evidence_wait_is_inside_primitive()
    test_old_motion_functions_are_absent()
    test_policy_uses_atomic_api()
    print("orthogonal primitive tests: PASS")
