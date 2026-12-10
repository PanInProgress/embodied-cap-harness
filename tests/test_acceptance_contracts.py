import importlib.util
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from embodied_cap_harness.runtime.workbench import Workbench
from embodied_cap_harness.runtime.policy_worker import RemoteAPI
from embodied_cap_harness.world.world_model import WorldService
from embodied_cap_harness.world.world_types import Observation
from embodied_cap_harness.perception.geometry_workbench import crossview_support


class AcceptanceContracts(unittest.TestCase):
    def test_method_conflict_is_recorded_and_blocks_binding_until_source_rejected(self):
        world=WorldService()
        f=Observation('a','head',0,0.,np.ones((8,8))*2,np.eye(4),np.zeros((8,8),bool),np.zeros((8,8),bool),np.zeros((8,8,3),np.uint8))
        world.ingest([f])
        with tempfile.TemporaryDirectory() as root:
            bench=Workbench(SimpleNamespace(world=world),root)
            h=world.episode_records.append('ObjectHypothesis',{'name':'panel'},['a'])
            a=world.episode_records.append('Measurement',{'method':'mask_depth_svd','frame':'world','centroid':[6.,6.,2.]},['a'])
            b=world.episode_records.append('Measurement',{'method':'triangulation','frame':'world','position':[6.1,6.,2.]},['a'])
            conflict=bench.call('perception','compare_measurements',record_ids=[a['id'],b['id']],hypothesis_id=h['id'],point_description='same selected panel point')
            self.assertEqual(conflict['status'],'conflict')
            self.assertNotIn('position',conflict)
            bench.regions['r']=(f,np.ones((8,8),bool));bench.presented_regions.add('r')
            world.episode_records.append('Measurement',{'method':'sam3_box','region_id':'r'},['a'])
            review=dict(verdict='accepted',evidence='panel inspected',object_matches_task=True,part_belongs_to_object=True,mask_matches_part=True)
            with self.assertRaisesRegex(ValueError,'unresolved geometric conflict'):
                bench.call('perception','bind_target',region_id='r',hypothesis_id=h['id'],position=[6.,6.,2.],review=review)
            bench.call('world','reject',record_id=b['id'],reason='corresponding pixel was on a different surface')
            self.assertFalse(world.episode_records.query('Measurement')[2]['valid'])
            bound=bench.call('perception','bind_target',region_id='r',hypothesis_id=h['id'],position=[6.,6.,2.],review=review)
            self.assertEqual(bound['status'],'localized')
    def test_coarse_binding_needs_contact_assessment_and_motion_revokes_it(self):
        world=WorldService()
        def frame(uid,p):return Observation(uid,uid,0,0.,np.ones((8,8))*2,p,np.zeros((8,8),bool),np.zeros((8,8),bool),np.zeros((8,8,3),np.uint8))
        p=np.eye(4);other=p.copy();other[0,3]=-.1
        a=frame('a',p);world.ingest([a,frame('b',other)])
        with tempfile.TemporaryDirectory() as root:
            bench=Workbench(SimpleNamespace(world=world),root)
            bench.regions['r']=(a,np.ones((8,8),bool));bench.presented_regions.add('r')
            h=world.episode_records.append('ObjectHypothesis',{'name':'panel'},['a'])
            world.episode_records.append('Measurement',{'method':'sam3_box','region_id':'r'},['a'])
            review=dict(verdict='accepted',evidence='source panel inspected',object_matches_task=True,part_belongs_to_object=True,mask_matches_part=True)
            bound=bench.call('perception','bind_target',region_id='r',hypothesis_id=h['id'],position=[6,6,2],review=review)
            self.assertFalse(bound['contact_geometry_supported'])
            with self.assertRaisesRegex(ValueError,'coarse localization'):
                bench.handle('compliant_contact',[],{'target_ref':bound['target_ref']})
            wrong=bench.call('perception','assess_geometry',target_ref=bound['target_ref'],interaction_axis=[1,0,0])
            self.assertIn('normal_axis_mismatch_or_unknown',wrong['unresolved'])
            good=bench.call('perception','assess_geometry',target_ref=bound['target_ref'],interaction_axis=[0,0,1])
            self.assertTrue(good['geometry_supported'])
            self.assertFalse(good['contact_confirmed'])
            bench.invalidate_motion_measurements()
            status=bench.call('world','target_status',target_ref=bound['target_ref'])
            self.assertEqual(status['verdict'],'unknown')
            self.assertFalse(status['contact_geometry_supported'])
    def test_coding_sdk_lists_only_executable_operations(self):
        api=RemoteAPI('http://127.0.0.1:0','test',public_operations=Workbench.MOTION_METHODS|{'workbench'})
        self.assertEqual(set(dir(api)),Workbench.MOTION_METHODS)
        for name in ('find_target','check_success','verify_effect'):
            with self.assertRaises(AttributeError):getattr(api,name)

    def test_cached_response_survives_transfer_retry_and_restart(self):
        spec=importlib.util.spec_from_file_location('relay',Path(__file__).resolve().parents[1]/'scripts/local_model_relay.py')
        relay=importlib.util.module_from_spec(spec);spec.loader.exec_module(relay)
        calls=[]
        with tempfile.TemporaryDirectory() as root:
            def generate(payload):calls.append(payload);return {'content':'result'}
            for _ in range(3):
                self.assertEqual(relay.cached_response(root,'a'*32,{'messages':[]},generate),{'content':'result'})
            self.assertEqual(len(calls),1)
            with self.assertRaises(ValueError):relay.cached_response(root,'a'*32,{'messages':['changed']},generate)

    def test_alternative_masks_reuse_batch_but_rejected_mask_stays_rejected(self):
        world=WorldService()
        f=Observation('a','head',0,0.,np.ones((8,8)),np.eye(4),np.zeros((8,8),bool),np.zeros((8,8),bool),np.zeros((8,8,3),np.uint8))
        world.ingest([f])
        with tempfile.TemporaryDirectory() as root:
            bench=Workbench(SimpleNamespace(world=world),root)
            def infer(*args,**kwargs):
                masks=np.zeros((2,8,8),bool);masks[0,:4]=True;masks[1,4:]=True
                np.savez(kwargs['output'],masks=masks,scores=[.9,.7])
            with patch('embodied_cap_harness.runtime.gpu_client.call',side_effect=infer) as mocked:
                first=bench.call('perception','segment',observation_id='a',box=[0,0,8,8])
                self.assertEqual(first['candidate_index'],0)
                self.assertIn('candidate_gallery',first)
                bench.call('world','reject',record_id=first['record_id'],reason='wrong part')
                second=bench.call('perception','segment',observation_id='a',box=[0,0,8,8],candidate_index=1)
                self.assertNotEqual(first['region_id'],second['region_id'])
                self.assertEqual(mocked.call_count,1)
                with self.assertRaises(ValueError):bench.call('perception','segment',observation_id='a',box=[0,0,8,8],candidate_index=0,label='rename')

    def test_repeated_same_pose_is_not_independent_support(self):
        def frame(uid,p):return Observation(uid,uid,0,0.,np.ones((8,8)),p,np.zeros((8,8),bool),np.zeros((8,8),bool))
        p=np.eye(4);a=frame('a',p);b=frame('b',p.copy())
        checks=crossview_support([a,b],[2,2,1],'a')
        self.assertEqual(checks[1]['classification'],'depth_consistent')
        self.assertFalse(checks[1]['independent_view'])

    def test_export_reviews_selected_candidate_instead_of_argmax(self):
        from PIL import Image
        import json
        spec=importlib.util.spec_from_file_location('review',Path(__file__).resolve().parents[1]/'scripts/export_acceptance_review.py')
        review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)
        with tempfile.TemporaryDirectory() as root:
            run=Path(root)/'Fixture_seed3_test';world=WorldService();world.evidence_root=run/'world'
            frame=Observation('a','head',0,0.,np.ones((8,8)),np.eye(4),np.zeros((8,8),bool),np.zeros((8,8),bool),np.zeros((8,8,3),np.uint8))
            world.ingest([frame]);bench=Workbench(SimpleNamespace(world=world),run/'workbench')
            def infer(*args,**kwargs):
                masks=np.zeros((2,8,8),bool);masks[0,:4]=True;masks[1,4:]=True
                np.savez(kwargs['output'],masks=masks,scores=[.95,.4])
            with patch('embodied_cap_harness.runtime.gpu_client.call',side_effect=infer):
                region=bench.call('perception','segment',observation_id='a',box=[0,0,8,8],candidate_index=1)
            world.save(run/'world')
            review.export(root)
            rows=json.loads((Path(root)/'review_index.json').read_text())
            self.assertEqual(rows[0]['candidate_index'],1)
            pixels=np.asarray(Image.open(rows[0]['image']))
            self.assertGreater(pixels[5,2,1],100)
            self.assertEqual(pixels[2,2,1],0)
