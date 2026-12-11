import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
from embodied_cap_harness.perception.mask_components import describe_components
from embodied_cap_harness.runtime.workbench import Workbench
from embodied_cap_harness.runtime.coding_session import CodingSession
from embodied_cap_harness.world.world_model import WorldService
from embodied_cap_harness.world.world_types import Observation

class R10Evidence(unittest.TestCase):
    def test_depth_failure_explains_source_support_without_relaxation(self):
        from dataclasses import replace
        from embodied_cap_harness.perception.geometry_workbench import mask_cloud
        from embodied_cap_harness.runtime.sdk_contract import ContractDiagnostic
        f=replace(self.frame(),depth=np.full((20,20),np.nan));m=np.zeros((20,20),bool);m[1:4,1:4]=True
        with self.assertRaises(ContractDiagnostic) as caught:mask_cloud(f,m)
        d=caught.exception.diagnostic
        self.assertEqual(d['failure_code'],'insufficient_depth_support');self.assertEqual(d['area_pixels'],9)
        self.assertEqual(d['clean_depth_points'],0);self.assertEqual(d['minimum_points'],3)
    def test_budget_replay_keeps_cameras_role_reference_and_latest_error(self):
        import json
        from embodied_cap_harness.runtime.context_projection import project_messages
        from embodied_cap_harness.runtime.workbench import image_payload
        archive=[dict(role='system',content='s'*50000),dict(role='user',content='task')]
        for n in range(1,18):
            archive.extend([dict(role='assistant',content='SUMMARY: inspect\n```python\n'+'# long analysis\n'*200+'x=1\n```'),
                dict(role='user',content=[dict(type='text',text=json.dumps(dict(ok=False,cell_id=n,error='RuntimeError: actual latest evidence conflict',diagnostic={'failure_code':'source_conflict'})))])])
        payload=dict(task='inspect',stage_plans=[dict(id=50,payload={'roles':{'hypothesis_id':0}})],
            target_hypotheses=[dict(id=0,valid=True,payload={'origin':'neutral_scene_description_v1','visible_features':'required identity evidence'})],
            measurements=[],recent_python_cells=[dict(round=i,summary='inspect',error='serialized diagnostic '+'z'*2000) for i in range(13,18)])
        images=[]
        for n in range(3):
            p=image_payload(np.full((8,8,3),n,np.uint8));images.append(dict(type='image_url',image_url={'url':'data:image/png;base64,'+p['data']}))
        archive.append(dict(role='user',content=[dict(type='text',text=json.dumps(payload))]+images))
        projected,trace=project_messages(archive)
        self.assertLess(trace['estimated_tokens'],30000)
        self.assertEqual([p for p in projected[-1]['content'] if p['type']=='image_url'],images)
        current=json.loads(projected[-1]['content'][0]['text'])
        self.assertEqual(current['target_hypotheses'][0]['payload']['visible_features'],'required identity evidence')
        self.assertIn('source_conflict',json.dumps(projected))
    def frame(self):
        return Observation('now','camera',0,0.,np.ones((20,20)),np.eye(4),
            np.zeros((20,20),bool),np.zeros((20,20),bool),np.zeros((20,20,3),np.uint8))
    def test_disconnected_part_is_not_automatically_rejected_or_selected(self):
        f=self.frame();mask=np.zeros((20,20),bool);mask[2:5,2:5]=True;mask[12:15,12:15]=True
        labels,r=describe_components(f,mask,[3,3,1])
        self.assertEqual(r['component_count'],2);self.assertEqual(r['point_component_id'],1)
        self.assertAlmostEqual(r['bbox_fill_ratio'],18/169)
        self.assertEqual([c['area_pixels'] for c in r['components']],[9,9])
        self.assertNotIn('accepted',r);self.assertNotIn('selected_mask',r)
        self.assertEqual(int(mask.sum()),18)
    def test_connected_background_cannot_be_certified_by_component_count(self):
        mask=np.ones((20,20),bool);labels,r=describe_components(self.frame(),mask,[3,3,1])
        self.assertEqual(r['component_count'],1);self.assertEqual(r['bbox_fill_ratio'],1.)
        self.assertIn('unknown',r['semantic_status'])
        _,empty=describe_components(self.frame(),np.zeros_like(mask),[3,3,1])
        self.assertEqual(empty['bbox_fill_ratio'],0);self.assertIsNone(empty['point_component_id'])
    def test_component_pixels_readonly_and_derived_source_preserved_over_http(self):
        with tempfile.TemporaryDirectory() as root:
            f=self.frame();world=WorldService();world.ingest([f]);b=Workbench(SimpleNamespace(world=world),root)
            mask=np.zeros((20,20),bool);mask[1:6,1:6]=True;mask[12:17,12:17]=True
            b.regions['r']=(f,mask);world.episode_records.append('Measurement',{'method':'sam3_box','region_id':'r'},['now'])
            session=CodingSession(b.handle)
            try:
                result=session.execute("r=perception.region(region_id='r',include_components=True); print(r['component_summary']['component_count']); m=(r['component_labels']==1)&r['mask']; d=perception.derive_region(source_region_id='r',mask=m,derivation_method='fixture component subset',reason='trace test',purpose='coarse analysis',claimed_extent='partial_visible_part'); print(perception.region(region_id='r')['mask'].sum())")
                self.assertTrue(result['ok'],result.get('error'));self.assertIn('50',result['stdout'])
                self.assertFalse(session.execute("r['component_labels'][0,0]=9")['ok'])
                self.assertEqual(world.episode_records.query('Measurement')[-1]['payload']['retained_fraction'],.5)
            finally:session.close()
