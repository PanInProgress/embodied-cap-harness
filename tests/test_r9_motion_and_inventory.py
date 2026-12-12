"""Unit tests for r9_dev02 motion diagnostics, read-only path prechecks, and neutral inventory gates."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
import numpy as np

from embodied_cap_harness.motion.motion_loop import _arm_diagnostic, _clear_prefix
from embodied_cap_harness.runtime.context_projection import record_summary
from embodied_cap_harness.runtime.workbench import Workbench
from embodied_cap_harness.world.episode_records import EpisodeRecords
from embodied_cap_harness.world.world_types import Observation


class TestR9MotionAndInventory(unittest.TestCase):
    def test_clear_prefix_and_arm_diagnostic(self):
        start = np.array([0.0, 0.0, 1.0])
        target = np.array([0.20, 0.0, 1.0])

        def check_corridor(a, b, step):
            # Clear up to x=0.11, unknown beyond
            if float(b[0]) <= 0.11:
                return {"state": "clear", "samples": 10, "unknown": 0, "occupied": 0}
            return {"state": "unknown", "samples": 10, "unknown": 4, "occupied": 0}

        prefix = _clear_prefix(start, target, check_corridor, step=5)
        self.assertIsNotNone(prefix)
        self.assertAlmostEqual(prefix[0], 0.10, places=4)

        diag = _arm_diagnostic(
            "path_evidence_insufficient",
            start,
            target,
            {"state": "unknown", "samples": 10, "unknown": 4, "occupied": 0},
            check_corridor,
            step=5,
        )
        self.assertEqual(diag["reason"], "path_evidence_insufficient")
        self.assertAlmostEqual(diag["unknown_fraction"], 0.4, places=3)
        self.assertIsNotNone(diag["clear_prefix_point"])
        self.assertIn("check_arm_path", diag["recovery_hint"])

    def test_record_summary_keeps_compact_motion_diagnostic_not_heavy_checks(self):
        rows = [
            {
                "id": 7,
                "kind": "ActionRecord",
                "observation_ids": ["ob-1"],
                "valid": True,
                "payload": {
                    "operation": "move_torso",
                    "arguments": {"args": [], "kwargs": {"target_position": 0.6}},
                    "before": ["ob-1"],
                    "after": ["ob-1"],
                    "result": {
                        "ok": False,
                        "name": "move_torso",
                        "state": "violated",
                        "reason": "torso_limit_exceeded",
                        "steps": 0,
                        "checks": {
                            "loop_trace": [{"step": i} for i in range(50)],
                            "motion_diagnostic": {
                                "reason": "torso_limit_exceeded",
                                "requested": 0.6,
                                "current": 0.0,
                                "limits": [-0.2, 0.25],
                            },
                        },
                        "final_state": {
                            "torso_position": 0.0,
                            "torso_limits": [-0.2, 0.25],
                            "base_forward_xy": [0.0, 1.0],
                            "base_left_xy": [-1.0, 0.0],
                        },
                    },
                },
            }
        ]
        summary = record_summary(rows)
        self.assertEqual(len(summary), 1)
        pl = summary[0]["payload"]
        self.assertNotIn("checks", pl["result"])
        self.assertEqual(pl["motion_diagnostic"]["limits"], [-0.2, 0.25])
        self.assertEqual(pl["measured_final_state"]["torso_limits"], [-0.2, 0.25])
        self.assertEqual(pl["measured_final_state"]["base_forward_xy"], [0.0, 1.0])

    def test_check_base_path_local_delta_and_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            records = EpisodeRecords(lambda oid: True)
            world = SimpleNamespace(
                episode_records=records,
                _raw={},
                _observations={},
                target_measurements={},
                latest_observations=lambda: [],
            )

            def fake_check_base_path(start, target, step):
                dist = float(np.linalg.norm(np.asarray(target[:2]) - np.asarray(start[:2])))
                if dist > 0.20:
                    return {"state": "blocked", "reason": "base_configuration_sweep_collision"}
                return {"state": "clear", "reason": ""}

            ctx = SimpleNamespace(
                step_count=9,
                observe_now=lambda force=True: {},
                base_pose=lambda obs: np.array([1.0, 2.0, np.pi / 2]),
                check_base_path=fake_check_base_path,
            )
            api = SimpleNamespace(world=world, ctx=ctx)
            wb = Workbench(api, Path(tmp))
            wb.require_scene_inventory = True

            # local_delta=[-0.30, 0.0, 0.0] with yaw=pi/2 -> forward is (0, 1), so retreat is (0, -0.30)
            res = wb.call("world", "check_base_path", local_delta=[-0.30, 0.0, 0.0])
            self.assertEqual(res["state"], "blocked")
            self.assertEqual(res["blocking_source"], "base_configuration_sweep_collision")
            self.assertAlmostEqual(res["target"][0], 1.0, places=4)
            self.assertAlmostEqual(res["target"][1], 1.7, places=4)
            self.assertIsNotNone(res["clear_prefix_pose"])
            self.assertAlmostEqual(res["clear_prefix_pose"][1], 1.85, places=4)

    def test_bind_target_requires_scene_inventory_and_nontrivial_alternatives(self):
        with tempfile.TemporaryDirectory() as tmp:
            h, w = 64, 64
            rgb = np.full((h, w, 3), 120, dtype=np.uint8)
            depth = np.full((h, w), 1.0, dtype=np.float32)
            self_mask = np.zeros((h, w), dtype=bool)
            uncertain = np.zeros((h, w), dtype=bool)
            # Simple pinhole projection: u = fx*x/z + cx, v = fy*y/z + cy
            proj = np.array(
                [
                    [64.0, 0.0, 32.0, 0.0],
                    [0.0, 64.0, 32.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=float,
            )
            frame = Observation("ob-1-cam", "cam", 1, 0.1, depth, proj, self_mask, uncertain, rgb)
            records = EpisodeRecords(lambda oid: True)
            world = SimpleNamespace(
                episode_records=records,
                _raw={"ob-1-cam": frame},
                _observations={"ob-1-cam": {"camera_id": "cam", "step": 1, "timestamp": 0.1}},
                target_measurements={},
                _next_measurement=1,
                latest_observations=lambda: [frame],
            )
            api = SimpleNamespace(world=world, ctx=SimpleNamespace(step_count=1), require_stage_contract=True)
            wb = Workbench(api, Path(tmp))
            wb.require_scene_inventory = True
            wb.semantic_client = lambda msgs: json.dumps(
                {
                    "objects": [
                        {
                            "label": "wall microwave",
                            "mounting_location": "wall-mounted",
                            "description": "above stove with numeric keypad",
                            "visible_features": ["numeric keypad"],
                            "camera_id": "cam",
                        },
                        {
                            "label": "countertop toaster oven",
                            "mounting_location": "countertop",
                            "description": "two rotary dials",
                            "visible_features": ["two rotary dials"],
                            "camera_id": "cam",
                        },
                    ]
                }
            )

            # Set up region, hypothesis, plan roles
            mask = np.zeros((h, w), dtype=bool)
            mask[20:44, 20:44] = True
            wb.regions["reg-1"] = (frame, mask)
            wb.presented_regions.add("reg-1")
            records.append("Measurement", {"method": "sam3_box", "region_id": "reg-1"}, ["ob-1-cam"])
            hyp = records.append(
                "ObjectHypothesis",
                {"name": "mw", "object": "microwave", "part": "door_handle"},
                ["ob-1-cam"],
            )
            records.append(
                "PlanRecord",
                {
                    "definitions": {
                        "locate": {
                            "roles": {
                                "object": "microwave",
                                "part": "door_handle",
                                "hypothesis_id": hyp["id"],
                                "interaction": "pull handle",
                                "purpose": "open door",
                            }
                        }
                    }
                },
                ["ob-1-cam"],
            )

            # 1) Trivial alternatives='none' must be rejected
            with self.assertRaises(ValueError) as ctx1:
                wb.call(
                    "perception",
                    "bind_target",
                    region_id="reg-1",
                    hypothesis_id=hyp["id"],
                    subgoal_id="locate",
                    part_role="door_handle",
                    position=[0.0, 0.0, 1.0],
                    review={
                        "verdict": "accepted",
                        "evidence": "checked",
                        "object_matches_task": True,
                        "part_belongs_to_object": True,
                        "mask_matches_part": True,
                        "identity_evidence": "wall mounted",
                        "part_relationship": "handle on door",
                        "alternatives": "none",
                        "remaining_uncertainties": [],
                    },
                )
            self.assertIn("alternatives", str(ctx1.exception))

            # 2) Non-trivial alternatives but missing describe_scene() must be rejected
            with self.assertRaises(ValueError) as ctx2:
                wb.call(
                    "perception",
                    "bind_target",
                    region_id="reg-1",
                    hypothesis_id=hyp["id"],
                    subgoal_id="locate",
                    part_role="door_handle",
                    position=[0.0, 0.0, 1.0],
                    review={
                        "verdict": "accepted",
                        "evidence": "checked",
                        "object_matches_task": True,
                        "part_belongs_to_object": True,
                        "mask_matches_part": True,
                        "identity_evidence": "wall mounted",
                        "part_relationship": "handle on door",
                        "alternatives": "excluded countertop toaster oven with two dials",
                        "remaining_uncertainties": [],
                    },
                )
            self.assertIn("describe_scene", str(ctx2.exception))

            # 3) After calling describe_scene(), scene_inventory_missing no longer triggers
            inv = wb.call("perception", "describe_scene")
            self.assertEqual(len(inv["hypotheses"]), 2)
            self.assertEqual(inv["hypotheses"][0]["payload"]["mounting_location"], "wall-mounted")

    def test_project_messages_code_summary_never_emits_json_placeholder(self):
        from embodied_cap_harness.runtime.context_projection import project_messages
        archive = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": [{"type": "text", "text": '{"task":"t"}'}]},
        ]
        # Add many long fenced-Python assistant turns to force budget compaction
        big_code = "SUMMARY: step\n```python\n" + ("x = 1\n" * 600) + "```"
        for r in range(1, 22):
            archive.append({"role": "assistant", "content": big_code})
            archive.append({"role": "user", "content": [{"type": "text", "text": json.dumps({"ok": True, "cell_id": r, "stdout": "ok"})}]})
        archive.append({"role": "user", "content": [{"type": "text", "text": '{"task":"t","round":22}'}]})
        projected, meta = project_messages(archive)
        for msg in projected:
            if msg.get("role") == "assistant":
                self.assertNotIn("[whole cell omitted", msg.get("content", ""))

    def test_current_payload_compaction_keeps_18_round_dialogue_under_budget(self):
        from embodied_cap_harness.runtime.context_projection import project_messages
        archive = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": [{"type": "text", "text": '{"task":"OpenMicrowave"}'}]},
        ]
        for r in range(1, 18):
            archive.append({"role": "assistant", "content": f"SUMMARY: round {r}\n```python\nx = {r}\n```"})
            archive.append({"role": "user", "content": [{"type": "text", "text": json.dumps({"ok": True, "cell_id": r, "stdout": "ok " * 40})}]})
        hyps = [
            {
                "id": i,
                "kind": "ObjectHypothesis",
                "valid": True,
                "observation_ids": ["ob-1"],
                "payload": {
                    "name": f"scene_candidate_{i}",
                    "label": f"appliance_{i}",
                    "mounting_location": "countertop",
                    "camera_id": "agentview_right",
                    "origin": "neutral_scene_description_v1",
                    "description": "verbose description " * 120,
                    "visible_features": ["knob_feature_detail"] * 60,
                    "coordinate_transform": {"box": [1, 2, 3, 4], "extra": "x" * 1000},
                },
                "full_record_query": {"kind": "ObjectHypothesis", "record_id": i},
            }
            for i in range(15)
        ]
        hyps.append({"id": 20, "kind": "ObjectHypothesis", "valid": False, "invalid_reason": "superseded", "payload": {"name": "old", "description": "y" * 500}, "full_record_query": {"kind": "ObjectHypothesis", "record_id": 20}})
        meas = [
            {
                "id": 100 + i,
                "kind": "Measurement",
                "valid": i >= 8,
                "invalid_reason": None if i >= 8 else "stale",
                "payload": {"method": "sam3_box", "region_id": f"reg-{i}", "quality": {"crossview_support": [{"camera_id": "c", "classification": "depth_consistent", "extra": "z" * 300}]}},
                "full_record_query": {"kind": "Measurement", "record_id": 100 + i},
            }
            for i in range(12)
        ]
        current_payload = {
            "task": "OpenMicrowave",
            "round": 18,
            "target_hypotheses": hyps,
            "measurements": meas,
            "execution_history": [{"id": 200 + i, "kind": "ActionRecord", "valid": True, "payload": {"operation": "move_arm", "result": {"ok": False, "reason": "path_evidence_insufficient", "steps": 0}, "blob": "a" * 400}, "full_record_query": {"kind": "ActionRecord", "record_id": 200 + i}} for i in range(8)],
            "search_memory": [],
            "stage_plans": [],
            "recent_python_cells": [{"round": r, "ok": True, "summary": "s", "code": "c" * 300, "stdout": "o" * 300} for r in range(1, 18)],
        }
        archive.append({"role": "user", "content": [{"type": "text", "text": json.dumps(current_payload)}]})
        projected, meta = project_messages(archive)
        self.assertLess(meta["estimated_tokens"], 25000)
        final_payload = json.loads(projected[-1]["content"][0]["text"])
        # Latest valid measurement retained with quality; older invalid ones compacted
        self.assertIn("quality", final_payload["measurements"][-1]["payload"])
        self.assertNotIn("quality", final_payload["measurements"][0]["payload"])
        # Scene inventory hypotheses compacted to essential fields
        self.assertNotIn("visible_features", final_payload["target_hypotheses"][0]["payload"])
        self.assertEqual(final_payload["target_hypotheses"][0]["payload"]["mounting_location"], "countertop")

    def test_mask_connected_components_and_bbox_fill_ratio(self):
        from embodied_cap_harness.runtime.workbench import _mask_connected_components
        m = np.zeros((20, 20), dtype=bool)
        m[2:5, 2:5] = True   # component 1 (9 px)
        m[12:15, 12:15] = True  # component 2 (9 px)
        self.assertEqual(_mask_connected_components(m), 2)
        single = np.zeros((20, 20), dtype=bool)
        single[4:10, 4:10] = True
        self.assertEqual(_mask_connected_components(single), 1)


if __name__ == "__main__":
    unittest.main()
