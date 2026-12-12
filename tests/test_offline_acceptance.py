import unittest
import numpy as np
from test_stream_bridge import module


class OfflineAcceptanceTests(unittest.TestCase):
    def test_correct_surface_passes_but_nearby_table_is_not_a_part(self):
        evaluator=module('offline_acceptance')
        truth=np.zeros((12,12),bool);truth[4:8,4:8]=True
        parent=truth.copy();surface=np.array([[5.,5.,1.]])
        config=dict(mask_purity_min=.95,robot_contamination_max=.05,surface_distance_max_m=.02)
        robot=np.zeros_like(truth)
        good=evaluator.assess(truth,truth,parent,surface,np.eye(4),[5,5,1],config,robot)
        self.assertEqual(good['verdict'],'pass')
        table=np.zeros_like(truth);table[0:3,0:3]=True
        bad=evaluator.assess(table,truth,parent,surface,np.eye(4),[1,1,1],config,robot)
        self.assertEqual(bad['part_review'],'fail')
        self.assertEqual(bad['verdict'],'fail')
        self.assertFalse(bad['point_inside_reference'])

    def test_missing_truth_never_becomes_pass(self):
        evaluator=module('offline_acceptance');mask=np.ones((4,4),bool)
        result=evaluator.assess(mask,~mask,~mask,np.zeros((0,3)),np.eye(4),[1,1,1],{},mask)
        self.assertEqual(result['verdict'],'unknown')

    def test_oracle_export_refuses_live_agent(self):
        evaluator=module('offline_acceptance')
        recorder=object.__new__(evaluator.Recorder)
        with self.assertRaisesRegex(RuntimeError,'before Agent'):
            recorder.finish(None,None,agent_closed=False)
