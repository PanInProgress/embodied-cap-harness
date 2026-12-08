import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
from embodied_cap_harness.runtime.harness import HarnessApi
from embodied_cap_harness.world.world_model import WorldService
from embodied_cap_harness.perception.target_measurements import measure_mask,target_continuity
from tests.test_typed_harness import frame


class TargetContinuity(unittest.TestCase):
    def api(self,new_start):
        world=WorldService();f=frame();world.ingest([f])
        refs=[]
        for start in [7,new_start]:
            mask=np.zeros((24,24),bool);mask[start:start+3,start:start+3]=True
            refs.append(measure_mask(world,f,mask,'same handle')['target_ref'])
            world.target_measurements[refs[-1]]['semantic_evidence']=dict(source='contextual_mask_review',
                goal_id='same-handle',goal_revision=1,observation_id=f.observation_id,
                review=dict(verdict='accepted',evidence='Fixture: same handle identity supported',
                    object_matches_task=True,part_belongs_to_object=True,mask_matches_part=True))
        api=object.__new__(HarnessApi);api.world=world;api.recovery_reference=refs[0]
        api.ctx=SimpleNamespace(observe_now=Mock(return_value={}))
        api.records=[];api.record=api.records.append
        return api,refs
    def test_fresh_but_different_surface_cannot_complete_recovery(self):
        api,refs=self.api(17)
        result=api.verify_recovery(refs[1])
        self.assertEqual(result.status,'ambiguous')
        self.assertEqual(result.reason,'reidentified_target_geometry_mismatch')
        self.assertEqual(api.records[-1]['state'],'unknown')
    def test_nearby_consistent_measurement_remains_eligible(self):
        api,refs=self.api(8)
        self.assertTrue(api.verify_recovery(refs[1]).ok)
    def test_wrong_reidentified_target_refused_before_motion(self):
        api,refs=self.api(17);api.active_node_type='recover'
        result=api.execute_for_target('move_arm',refs[1])
        self.assertEqual(result.reason,'reidentified_target_geometry_mismatch')
        api.ctx.observe_now.assert_not_called()
    def test_act_cannot_replace_declared_target_with_another_ref(self):
        api,refs=self.api(8);api.active_node_type='act';api.node_inputs=lambda:{'target_ref':refs[0]}
        result=api.execute_for_target('move_arm',refs[1])
        self.assertEqual(result.reason,'target_ref_not_in_node_scope')
        api.ctx.observe_now.assert_not_called()


if __name__=='__main__':unittest.main()
