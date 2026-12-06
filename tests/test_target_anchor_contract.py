import unittest
from types import SimpleNamespace
import numpy as np
from unittest.mock import patch,Mock
from embodied_cap_harness.runtime.python_policy import execute
from embodied_cap_harness.world.world_model import WorldService
from embodied_cap_harness.world.world_types import Observation,Surface
from embodied_cap_harness.perception.target_measurements import measure_mask,resolve_measurement
from embodied_cap_harness.world.world_parts import MeasuredPartHandle
from tests.test_typed_harness import frame


class TargetAnchorContract(unittest.TestCase):
    def setup_target(self,conflict_at_measurement=False):
        world=WorldService();first=frame();world.ingest([first])
        mask=np.zeros((24,24),bool);mask[7:15,7:15]=True
        measured=measure_mask(world,first,mask,'handle');anchor=np.asarray(measured['position'])
        coarse=anchor+np.array([.01,0,0])
        surface=Surface(999,tuple(coarse),(0,0,-1),1,(first.observation_id,),0)
        world._surfaces[999]=surface
        cell=tuple(np.floor(coarse/world.resolution).astype(int));world._cells[cell].append(999)
        part=world.create_part(coarse)
        association=dict(status='unassociated',entity_id=None,part_id=part.part_id,
            measurement_offset=(anchor-part.point).tolist(),binding_normal=part.normal.tolist())
        world.target_measurements[measured['target_ref']]['association']=association
        depth=np.ones((24,24));uv,_,_=first.project([anchor if conflict_at_measurement else coarse])
        u,v=uv[0];depth[v,u]=1.1;empty=np.zeros_like(depth,bool)
        right=Observation('right-1','right',1,.05,depth,first.world_to_pixel,empty,empty)
        world.ingest([frame(1),right],update_entities=False)
        return world,measured['target_ref'],anchor
    def test_binding_does_not_replace_measured_point_with_coarse_anchor(self):
        world,ref,anchor=self.setup_target()
        result=resolve_measurement(world,ref)
        self.assertEqual(result['status'],'localized')
        np.testing.assert_allclose(result['position'],anchor)
        handle=MeasuredPartHandle(world,result['association']['part_id'],ref)
        np.testing.assert_allclose(handle.point,anchor)
        np.testing.assert_allclose(handle.geometry_snapshot()['point'],anchor)
    def test_real_conflict_at_measured_point_still_rejects(self):
        world,ref,anchor=self.setup_target(True)
        self.assertEqual(resolve_measurement(world,ref)['status'],'stale_evidence')
    def test_getattr_on_public_records_executes(self):
        api=SimpleNamespace(active_node_type='locate',ctx=SimpleNamespace(motion_events=[]),
            find_target=lambda query:dict(status='not_found',reason='no_match'))
        result=execute('def run(api):\n    r=api.find_target("handle")\n    return {"status":"blocked","reason":getattr(r,"reason","unknown")}',api)
        self.assertEqual(result['reason'],'no_match')
    def test_mapping_and_attribute_success_agree(self):
        from embodied_cap_harness.runtime.python_policy import public_record
        for status,expected in [('localized',True),('not_found',False),('stale_evidence',False),('pending',False)]:
            r=public_record(dict(status=status))
            self.assertEqual(r.ok,expected)
            self.assertEqual(r['ok'],expected)
            self.assertEqual(r.get('ok'),expected)
            self.assertEqual(r.reason,r.get('reason'))
    def test_dynamic_private_getattr_is_rejected(self):
        api=SimpleNamespace(ctx=SimpleNamespace(motion_events=[]))
        with self.assertRaisesRegex(ValueError,'public attribute'):
            execute('def run(api):\n    x=getattr(api,"_"+"api")\n    return {"status":"done"}',api)
    def test_unknown_effect_is_rejected_before_execution(self):
        from embodied_cap_harness.runtime.python_policy import validate
        from embodied_cap_harness.runtime.harness import HarnessApi
        with self.assertRaisesRegex(ValueError,'unsupported effect'):
            validate('def run(api):\n    api.verify_effect(kind="preapproach")\n    return {"status":"done"}')
        result=HarnessApi.verify_effect(object.__new__(HarnessApi),'preapproach')
        self.assertFalse(result.ok);self.assertEqual(result.reason,'unsupported_effect_kind')
    def test_repair_error_identifies_all_missing_recovery_branches(self):
        from embodied_cap_harness.runtime.python_policy import validate
        source='def run(api):\n    if True:\n        return {"status":"needs_recovery","reason_code":"first"}\n    return {"status":"needs_recovery","reason_code":"second"}'
        with self.assertRaises(ValueError) as raised:validate(source)
        self.assertIn("reason_code='first'",str(raised.exception))
        self.assertIn("reason_code='second'",str(raised.exception))
        self.assertIn('MISSING',str(raised.exception))
    def test_next_generator_and_public_builtins_execute(self):
        api=SimpleNamespace(ctx=SimpleNamespace(motion_events=[]))
        result=execute('def run(api):\n    v=next((x for x in [1,2,3] if x>1),None)\n    return {"status":"done","reason":str(v),"outputs":{"valid":all([True,True])}}',api)
        self.assertEqual(result['reason'],'2')
    def test_unknown_global_is_rejected_before_execution(self):
        from embodied_cap_harness.runtime.python_policy import validate
        with self.assertRaisesRegex(ValueError,'unsupported policy names: magic'):
            validate('def run(api):\n    x=magic()\n    return {"status":"done"}')
    def test_observe_exposes_success_in_mapping_and_attribute_form(self):
        from embodied_cap_harness.runtime.python_policy import PolicyAPI
        world=WorldService();world.ingest([frame()])
        ctx=SimpleNamespace(observe_now=lambda **kw:{},perception_frame=lambda obs:{})
        api=SimpleNamespace(ctx=ctx,world=world,search_history=[])
        observed=PolicyAPI(api).observe()
        self.assertTrue(observed.ok);self.assertTrue(observed.get('ok'))
        self.assertTrue(observed.observation_ids)
    def test_far_camera_ray_route_uses_existing_checked_prefix(self):
        from embodied_cap_harness.runtime.harness import HarnessApi
        api=object.__new__(HarnessApi)
        api.ctx=SimpleNamespace(observe_now=lambda **kw:{},eef_pos=lambda obs:np.zeros(3),
            eef_quat=lambda obs:[0,0,0,1],env=SimpleNamespace(_get_observations=lambda:{}),
            move_arm=Mock(side_effect=AssertionError('must not bypass prefix for a far goal')))
        target=lambda:np.array([.6,0,0]);check=lambda:''
        with patch('embodied_cap_harness.motion.preposition.execute_prefix',return_value=dict(status='blocked',reason='remaining_corridor_unknown')) as prefix:
            result=api._translate_checked(target(),check,target)
        self.assertEqual(result.reason,'remaining_corridor_unknown')
        self.assertIs(prefix.call_args.args[1],target)
        self.assertIs(prefix.call_args.args[2],check)


if __name__=='__main__':unittest.main()
