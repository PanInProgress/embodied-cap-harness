"""Tests for context de-bloating, projection diagnostics, prompt-box clipping, and retry behavior."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from embodied_cap_harness.runtime.coding_agent import record_summary, run_coding
from embodied_cap_harness.runtime.workbench import Workbench
from embodied_cap_harness.world.world_model import Observation, WorldService


class ContextAndDiagnosticsTests(unittest.TestCase):
    def test_record_summary_strips_huge_nested_action_receipt(self):
        huge_checks = {'dense_grid': list(range(5000)), 'events_diff': [{'step': i} for i in range(500)]}
        rows = [{
            'id': 1,
            'kind': 'ActionRecord',
            'valid': True,
            'observation_ids': ['ob-1'],
            'payload': {
                'operation': 'move_base',
                'status': 'failed',
                'result': {
                    'name': 'move_base',
                    'state': 'FAILED',
                    'reason': 'base_path_blocked',
                    'failure_layer': 'CONSTRAINT',
                    'steps': 0,
                    'residual': 0.5,
                    'partial_execution': False,
                    'checks': huge_checks,
                    'events_diff': huge_checks['events_diff'],
                    'final_state': {'huge': 'x' * 50000},
                },
            },
        }]
        summarized = record_summary(rows)
        serialized = json.dumps(summarized)
        self.assertLess(len(serialized), 600)
        self.assertEqual(summarized[0]['payload']['result']['reason'], 'base_path_blocked')
        self.assertNotIn('checks', summarized[0]['payload']['result'])

    def test_static_observation_deduplication_and_no_duplicate_records(self):
        world = WorldService()
        world.ingest([Observation('ob-1', 'head', 0, 0., np.ones((8, 8)) * 2, np.eye(4),
            np.zeros((8, 8), bool), np.zeros((8, 8), bool), np.zeros((8, 8, 3), np.uint8))])
        world.episode_records.append('ActionRecord', {'operation': 'move_arm', 'result': {'reason': 'ok', 'checks': {'x': 'y' * 20000}}})
        calls = []

        def model(messages):
            calls.append(list(messages))
            if len(calls) == 1:
                return {'code': 'x = 1', 'summary': 'turn1'}
            if len(calls) == 2:
                world.ingest([Observation('ob-2', 'head', 1, 0.5, np.ones((8, 8)) * 2, np.eye(4),
                    np.zeros((8, 8), bool), np.zeros((8, 8), bool), np.zeros((8, 8, 3), np.uint8))])
                return {'code': 'x = 2', 'summary': 'turn2'}
            return {'code': '', 'summary': 'done'}

        with tempfile.TemporaryDirectory() as root:
            harness = SimpleNamespace(world=world, instruction='locate', max_rounds=3,
                localization_only=True, frame_count=0, _camera_mounts=lambda: {},
                _round_observation=lambda ctx, n: None, coding_model_client=model,
                _json=lambda p, d: None)
            ctx = SimpleNamespace(observe_now=lambda **kw: {}, perception_frame=lambda obs: {'robot_step': 0})
            final = {'scope': 'localization_only', 'rounds': [], 'success': False}
            run_coding(harness, SimpleNamespace(world=world, ctx=ctx), final, Path(root))
            # Turn 1 sends image; Turn 2 (unchanged) does not; Turn 3 (new ob-2) sends image again.
            t1_imgs = [m for m in calls[0] if isinstance(m.get('content'), list) and any(p.get('type') == 'image_url' for p in m['content'])]
            t2_imgs = [m for m in calls[1] if isinstance(m.get('content'), list) and any(p.get('type') == 'image_url' for p in m['content'])]
            t3_imgs = [m for m in calls[2] if isinstance(m.get('content'), list) and any(p.get('type') == 'image_url' for p in m['content'])]
            self.assertEqual(len(t1_imgs), 1)
            self.assertEqual(len(t2_imgs), 1)
            self.assertEqual(len(t3_imgs), 1)
            self.assertIn('ob-2',calls[2][-1]['content'][0]['text'])
            # No duplicate 'records' key and huge checks stripped.
            ctx_json = json.loads(calls[0][-1]['content'][0]['text'])
            self.assertNotIn('records', ctx_json)
            self.assertLess(len(calls[0][-1]['content'][0]['text']), 2000)
            # Localization-only prompt excludes assess_geometry instructions.
            self.assertNotIn('perception.assess_geometry(', calls[0][0]['content'])
            self.assertIn('Scope is localization_only', calls[0][0]['content'])

    def test_bind_target_projection_failure_reports_diagnostics(self):
        world = WorldService()
        h, w = 24, 24
        depth = np.full((h, w), 1.0, float)
        proj = np.eye(4)
        proj[0, 0] = proj[1, 1] = 500.0
        proj[0, 2] = proj[1, 2] = 12.0
        self_mask = np.zeros((h, w), bool)
        self_mask[12, 12] = True
        frame = Observation('ob-1', 'head', 0, 0., depth, proj, self_mask,
            np.zeros((h, w), bool), np.zeros((h, w, 3), np.uint8))
        world.ingest([frame])
        with tempfile.TemporaryDirectory() as root:
            bench = Workbench(SimpleNamespace(world=world), root)
            hyp = bench.call('world', 'append', kind='ObjectHypothesis',
                payload={'name': 'handle', 'object': 'microwave', 'part': 'handle'}, observation_ids=['ob-1'])
            # Ring mask around (12, 12): centroid projects onto (12, 12) which is outside_mask & robot_self_mask.
            mask = np.zeros((h, w), bool)
            mask[10:15, 10:15] = True
            mask[12, 12] = False
            bench.regions['reg-ring'] = (frame, mask)
            bench.presented_regions.add('reg-ring')
            world.episode_records.append('Measurement', {'method': 'sam3_box', 'region_id': 'reg-ring'}, ['ob-1'])
            measured = bench.call('perception', 'measure', region_id='reg-ring')
            review = {'verdict': 'accepted', 'evidence': 'inspected',
                      'object_matches_task': True, 'part_belongs_to_object': True, 'mask_matches_part': True}
            with self.assertRaises(ValueError) as fault:
                bench.call('perception', 'bind_target', region_id='reg-ring', hypothesis_id=hyp['id'],
                    position=measured['centroid'], review=review)
            self.assertEqual(fault.exception.diagnostic['failure_code'],'outside_mask')
            self.assertEqual(fault.exception.diagnostic['pixel'],[12,12])
            self.assertTrue(fault.exception.diagnostic['robot_self_mask'])

    def test_repeated_error_emits_warning(self):
        world = WorldService()
        world.ingest([Observation('ob-1', 'head', 0, 0., np.ones((8, 8)) * 2, np.eye(4),
            np.zeros((8, 8), bool), np.zeros((8, 8), bool), np.zeros((8, 8, 3), np.uint8))])
        calls = []
        saved = {}

        def model(messages):
            calls.append(list(messages))
            return {'code': 'raise ValueError("same failure")', 'summary': 'retry'}

        with tempfile.TemporaryDirectory() as root:
            harness = SimpleNamespace(world=world, instruction='locate', max_rounds=2,
                localization_only=True, frame_count=0, _camera_mounts=lambda: {},
                _round_observation=lambda ctx, n: None, coding_model_client=model,
                _json=lambda p, d: saved.update({str(p): d}))
            ctx = SimpleNamespace(observe_now=lambda **kw: {}, perception_frame=lambda obs: {'robot_step': 0})
            final = {'scope': 'localization_only', 'rounds': [], 'success': False}
            run_coding(harness, SimpleNamespace(world=world, ctx=ctx), final, Path(root))
            # Check round 2 feedback includes repeated_failure_warning
            fb = json.loads(calls[-1][-1]['content'][0]['text'])
            results=[value for key,value in sorted(saved.items()) if key.endswith('cell_result.json')]
            self.assertNotIn('repeated_failure_warning',results[0])
            self.assertIn('repeated_failure_warning',results[1])
            # Final messages list has round 2 feedback at the end.
            self.assertEqual(len(final['rounds']), 2)
            self.assertFalse(final['rounds'][1]['code_ok'])

    def test_segment_reports_prompt_box_clipping(self):
        world = WorldService()
        h, w = 40, 40
        frame = Observation('ob-1', 'head', 0, 0., np.ones((h, w)) * 1.0, np.eye(4),
            np.zeros((h, w), bool), np.zeros((h, w), bool), np.zeros((h, w, 3), np.uint8))
        world.ingest([frame])
        mask = np.zeros((h, w), bool)
        mask[10:20, 10:25] = True

        def fake_call(worker, payload, **kw):
            np.savez(kw['output'], masks=np.asarray([mask]), scores=np.asarray([0.9]))

        with tempfile.TemporaryDirectory() as root:
            bench = Workbench(SimpleNamespace(world=world), root)
            with patch('embodied_cap_harness.runtime.gpu_client.call', side_effect=fake_call):
                seg = bench.call('perception', 'segment', observation_id='ob-1', box=[10, 10, 25, 30], label='front')
            mq = seg['mask_quality']
            self.assertEqual(mq['mask_bbox_pixels'], [10, 10, 24, 19])
            self.assertIn('left', mq['touches_prompt_box_edges'])
            self.assertIn('right', mq['touches_prompt_box_edges'])
            self.assertIn('top', mq['touches_prompt_box_edges'])
            self.assertNotIn('bottom', mq['touches_prompt_box_edges'])

    def test_fenced_python_protocol_parsing_and_legacy_json_compatibility(self):
        from embodied_cap_harness.runtime.coding_agent import parse_agent_reply
        fenced = 'SUMMARY: Inspect microwave handle\n```python\nx = "hello"\nprint(x)\n```\n'
        parsed = parse_agent_reply(fenced)
        self.assertEqual(parsed['summary'], 'Inspect microwave handle')
        self.assertIn('print(x)', parsed['code'])
        stopped = parse_agent_reply('SUMMARY: Occluded\nSTOP_REASON: handle hidden behind arm\n```python\n```')
        self.assertEqual(stopped['code'], '')
        self.assertEqual(stopped['stop_reason'], 'handle hidden behind arm')
        legacy = parse_agent_reply('{"code": "a = 1", "summary": "legacy"}')
        self.assertEqual(legacy['code'], 'a = 1')
        with self.assertRaises(ValueError):
            parse_agent_reply('{"nodes": []}')


if __name__ == '__main__':
    unittest.main()
