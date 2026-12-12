"""Guard semantics and real world-observation integration."""
import unittest
import numpy as np
from embodied_cap_harness.world.world_model import WorldService
from embodied_cap_harness.world.world_types import Observation


class SubgoalTests(unittest.TestCase):
    def setUp(self):
        self.world = WorldService()
        frame = Observation('frame-1', 'head', 0, 0., np.ones((4, 4)),
                            np.eye(4), np.zeros((4, 4), bool), np.zeros((4, 4), bool))
        self.world.ingest([frame])
        self.world.register_subgoal('grasp', goal='Object held',
            states=['pending', 'verified'], initial='pending',
            transitions=[('pending', 'verify', 'verified')], terminal=['verified'])

    def test_unknown_and_false_do_not_complete(self):
        for verdict in ['unknown', 'false']:
            result = self.world.advance_subgoal('grasp', 'verify', verdict,
                ['frame-1'], reason='insufficient or negative contact evidence')
            self.assertFalse(result['advanced'])
        self.assertFalse(self.world.subgoal_records()['grasp']['completed'])

    def test_no_fabricated_or_missing_evidence(self):
        for ids in [[], ['invented-frame']]:
            with self.assertRaises(ValueError):
                self.world.advance_subgoal('grasp', 'verify', 'true', ids, reason='held')
        self.assertEqual(self.world.subgoal_records()['grasp']['history'], [])

    def test_verified_transition_and_defensive_records(self):
        result = self.world.advance_subgoal('grasp', 'verify', 'true',
            ['frame-1'], reason='visual and measured grip assessment')
        result['evidence_ids'].clear()
        record = self.world.subgoal_records()['grasp']
        self.assertTrue(record['completed'])
        self.assertEqual(record['history'][0]['evidence_ids'], ['frame-1'])
        with self.assertRaises(ValueError):
            self.world.advance_subgoal('grasp', 'verify', 'true', ['frame-1'], reason='repeat')
        self.assertEqual(self.world.latest_observations()[0].observation_id, 'frame-1')
