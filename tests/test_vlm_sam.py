import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from embodied_cap_harness.perception.grounding_association import select_target_masks,ground_part

class VlmSamTest(unittest.TestCase):
    def test_reject_other_instances_robot_and_duplicates(self):
        frame=SimpleNamespace(depth=np.ones((40,40)),self_mask=np.zeros((40,40),bool),
            uncertain_mask=np.zeros((40,40),bool))
        target=np.zeros((40,40),bool);target[12:18,12:18]=True
        other=np.zeros_like(target);other[30:35,30:35]=True
        selected=select_target_masks([other,target,target.copy()],[.99,.8,.9],[.25,.25,.5,.5],frame)
        self.assertEqual(len(selected),1)
        np.testing.assert_array_equal(selected[0],target)
        frame.self_mask[:]=target
        self.assertEqual(select_target_masks([target],[.99],[.25,.25,.5,.5],frame),[])
    def test_missing_target_and_backend_error_are_distinct(self):
        frame=SimpleNamespace(rgb=np.zeros((8,8,3),np.uint8),observation_id='ob')
        with patch('embodied_cap_harness.perception.visual_fallback.propose_box',return_value=(None,'no_visual_match')):
            self.assertEqual(ground_part(None,frame,'handle')['status'],'not_found')
        with patch('embodied_cap_harness.perception.visual_fallback.propose_box',return_value=(None,'vlm_timeout')):
            self.assertEqual(ground_part(None,frame,'handle')['status'],'backend_error')

if __name__=='__main__':unittest.main()
