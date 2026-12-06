"""The fast gate may reuse recent support, never an externally hidden route."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from embodied_cap_harness.runtime.harness import Harness,HarnessApi
import numpy as np
from embodied_cap_harness.world.world_model import WorldService
from tests.test_world_model import frame


class FastEvidence(unittest.TestCase):
    def gate(self,current,now=.05):
        world=WorldService();world.ingest([frame(0,2.)])
        harness=SimpleNamespace(world=world,env=SimpleNamespace(sim=SimpleNamespace(
            data=SimpleNamespace(time=now))),map_mode='multi',_camera_image=None)
        with patch('embodied_cap_harness.world.world_input.current_robot_frames',return_value=(current,)):
            return Harness._fast_motion_check(harness,{},current.step,[0,0,.8],[0,0,1.])
    def test_self_occlusion_can_use_recent_measured_support(self):
        self.assertEqual(self.gate(frame(1,.5,own=True))['state'],'clear')
    def test_external_occlusion_does_not_reuse_old_clear(self):
        self.assertEqual(self.gate(frame(1,.5))['state'],'unknown')
    def test_new_obstacle_overrides_previous_clear(self):
        self.assertEqual(self.gate(frame(1,1.))['state'],'blocked')
    def test_support_exceeding_world_uncertainty_is_not_reused(self):
        self.assertEqual(self.gate(frame(240,.5,own=True),now=12.)['state'],'unknown')
    def test_valid_world_memory_is_not_discarded_by_extra_age_rule(self):
        self.assertEqual(self.gate(frame(12,.5,own=True),now=.6)['state'],'clear')

    def candidate_api(self,reasons=('geometry_changed',)):
        api=object.__new__(HarnessApi)
        part=SimpleNamespace(part_id=1,point=np.zeros(3))
        api.candidates={'c':dict(part=part,dependency=object(),bound_point=np.zeros(3),relative_offset=np.zeros(3))}
        api.world=SimpleNamespace(validate_dependency=lambda d:dict(valid=False,reasons=list(reasons)),
            resolve_part=lambda p:dict(verdict='supported'),corridor=lambda *a:dict(state='blocked'))
        api.ctx=SimpleNamespace(eef_pos=lambda o:np.zeros(3),env=SimpleNamespace(_get_observations=lambda:{}))
        return api
    def test_reference_validity_does_not_authorize_blocked_motion(self):
        api=self.candidate_api()
        self.assertEqual(api._candidate('c',check_path=False)[2],'')
        self.assertEqual(api._candidate('c')[2],'path_blocked')
    def test_reference_only_check_still_rejects_invalid_identity(self):
        self.assertEqual(self.candidate_api(('identity_invalid',))._candidate('c',check_path=False)[2],'identity_invalid')
    def test_reference_only_check_still_rejects_shifted_target(self):
        api=self.candidate_api();api.candidates['c']['part'].point=np.array([.03,0,0])
        self.assertEqual(api._candidate('c',check_path=False)[2],'target_shifted')


if __name__=='__main__':unittest.main()
