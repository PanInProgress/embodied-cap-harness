import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from embodied_cap_harness.world.world_model import WorldService
from embodied_cap_harness.world.world_types import Observation
from embodied_cap_harness.world.world_types import RobotRecord
from embodied_cap_harness.runtime.workbench import Workbench
from embodied_cap_harness.runtime.coding_session import CodingSession


class WorkbenchIntegration(unittest.TestCase):
    def test_mixed_robot_mask_cannot_be_bound_after_depth_filtering(self):
        world=WorldService()
        robot=np.zeros((8,8),bool);robot[:3,:]=True
        frame=Observation('a','head',0,0.,np.ones((8,8))*2,np.eye(4),robot,
            np.zeros((8,8),bool),np.zeros((8,8,3),np.uint8))
        world.ingest([frame])
        with tempfile.TemporaryDirectory() as root:
            bench=Workbench(SimpleNamespace(world=world),root)
            bench.regions['mixed']=(frame,np.ones((8,8),bool))
            bench.presented_regions.add('mixed')
            hyp=world.episode_records.append('ObjectHypothesis',{'name':'handle'},['a'])
            world.episode_records.append('Measurement',{'region_id':'mixed'},['a'])
            review=dict(verdict='accepted',evidence='claimed correct',object_matches_task=True,
                part_belongs_to_object=True,mask_matches_part=True)
            with self.assertRaisesRegex(ValueError,'contaminated by robot'):
                bench.call('perception','bind_target',region_id='mixed',hypothesis_id=hyp['id'],
                    position=[6.,6.,2.],review=review)
            self.assertFalse(world.target_measurements)
    def test_no_execution_preserves_evidence_partial_fault_invalidates(self):
        world=WorldService()
        measured=world.episode_records.append('Measurement',{'method':'fixture'})
        world.target_measurements['target-1']={'semantic_evidence':{'source':'workbench_mask_review'}}
        api=SimpleNamespace(world=world,ctx=SimpleNamespace(step_count=0))
        with tempfile.TemporaryDirectory() as root:
            bench=Workbench(api,root)
            with patch('embodied_cap_harness.runtime.python_policy.PolicyAPI') as facade:
                facade.return_value.move_arm.return_value={'ok':False,'steps':0}
                bench.handle('move_arm',[],{'position':[0,0,0]})
                self.assertTrue(world.episode_records.query('Measurement')[0]['valid'])
                def partial(**kwargs):
                    api.ctx.step_count+=1
                    raise RuntimeError('sensor failed after motion')
                facade.return_value.move_arm.side_effect=partial
                with self.assertRaises(RuntimeError):bench.handle('move_arm',[],{'position':[0,0,0]})
                self.assertFalse(world.episode_records.query('Measurement')[0]['valid'])
                self.assertTrue(world.target_measurements['target-1']['semantic_evidence']['revoked'])
                self.assertTrue(world.episode_records.query('ActionRecord')[-1]['payload']['partial_execution'])

    def test_explicit_regrounding_preserves_target_reference_not_old_measurement(self):
        from embodied_cap_harness.perception.target_measurements import promote_measurement
        world=WorldService()
        def frame(uid,step):
            return Observation(uid,'head',step,step*.05,np.ones((8,8))*2,np.eye(4),
                np.zeros((8,8),bool),np.zeros((8,8),bool),np.zeros((8,8,3),np.uint8))
        old=frame('a',0);world.ingest([old])
        review=dict(verdict='accepted',evidence='mask and identity inspected',object_matches_task=True,
            part_belongs_to_object=True,mask_matches_part=True,same_instance_as_previous=True)
        with tempfile.TemporaryDirectory() as root:
            bench=Workbench(SimpleNamespace(world=world),root)
            h0=world.episode_records.append('ObjectHypothesis',{'name':'handle'},['a'])
            bench.regions['r0']=(old,np.ones((8,8),bool));bench.presented_regions.add('r0')
            world.episode_records.append('Measurement',{'region_id':'r0'},['a'])
            first=bench.call('perception','bind_target',region_id='r0',hypothesis_id=h0['id'],position=[6.,6.,2.],review=review)
            promoted=promote_measurement(world,first['target_ref'])
            self.assertIn('part_id',promoted)
            new=frame('b',1);world.ingest([new])
            h1=world.episode_records.append('ObjectHypothesis',{'name':'handle'},['b'],supersedes=h0['id'])
            bench.regions['r1']=(new,np.ones((8,8),bool));bench.presented_regions.add('r1')
            world.episode_records.append('Measurement',{'region_id':'r1'},['b'])
            updated=bench.call('perception','bind_target',region_id='r1',hypothesis_id=h1['id'],
                position=[6.,6.,2.],review=review,previous_target_ref=first['target_ref'])
            self.assertEqual(updated['target_ref'],first['target_ref'])
            self.assertNotEqual(updated['measurement_id'],first['measurement_id'])
            self.assertEqual(updated['association']['part_id'],promoted['part_id'])
            bench.call('world','reject',record_id=h0['id'],reason='identity lineage contradicted')
            from embodied_cap_harness.perception.target_measurements import resolve_measurement
            self.assertFalse(resolve_measurement(world,updated['target_ref'])['interaction_ready'])

    def test_rejected_sam_mask_cannot_be_retried_by_renaming_label(self):
        world=WorldService()
        frame=Observation('a','head',0,0.,np.ones((8,8)),np.eye(4),
            np.zeros((8,8),bool),np.zeros((8,8),bool),np.zeros((8,8,3),np.uint8))
        world.ingest([frame],robot_state=RobotRecord(0,0.,(('joint',(1.,),(1,)),)))
        with tempfile.TemporaryDirectory() as root:
            bench=Workbench(SimpleNamespace(world=world),root)
            def infer(*args,**kwargs):
                np.savez(kwargs['output'],masks=np.ones((1,8,8),bool),scores=[.9])
            with patch('embodied_cap_harness.runtime.gpu_client.call',side_effect=infer) as mocked:
                region=bench.call('perception','segment',observation_id='a',box=[0,0,8,8],label='handle')
                self.assertEqual(region['detail']['type'],'image')
                measured=bench.call('perception','measure',region_id=region['region_id'])
                self.assertEqual(measured['source_record_id'],region['record_id'])
                self.assertEqual(measured['region_id'],region['region_id'])
                session=CodingSession(bench.handle)
                try:
                    printed=session.execute("region=perception.segment(observation_id='a',box=[0,0,8,8],label='handle');print(region)")
                    self.assertTrue(printed['ok'],printed)
                    self.assertIn('Call display(result)',printed['stdout'])
                    self.assertLess(len(printed['stdout']),2500)
                    self.assertNotIn(region['overlay']['data'],printed['stdout'])
                    self.assertFalse(printed['displays'])
                    self.assertNotIn(region['region_id'],bench.presented_regions)
                    rendered=session.execute("display(perception.segment(observation_id='a',box=[0,0,8,8],label='handle'))")
                    self.assertTrue(rendered['ok'],rendered)
                    self.assertEqual(sum(x['type']=='image' for x in rendered['displays']),2)
                    self.assertTrue(all(len(x.get('text',''))<12000 for x in rendered['displays']))
                finally:session.close()
                world.episode_records.reject(region['record_id'],'wrong region')
                self.assertFalse(world.episode_records.query('Measurement')[-1]['valid'])
                with self.assertRaises(ValueError):
                    bench.call('perception','segment',observation_id='a',box=[0,0,8,8],label='different words')
                self.assertEqual(mocked.call_count,1)

    def test_binding_requires_explicit_current_mask_review(self):
        world=WorldService()
        f=Observation('a','head',0,0.,np.ones((8,8))*2,np.eye(4),
            np.zeros((8,8),bool),np.zeros((8,8),bool),np.zeros((8,8,3),np.uint8))
        world.ingest([f])
        with tempfile.TemporaryDirectory() as root:
            bench=Workbench(SimpleNamespace(world=world),root)
            bench.regions['r']=(f,np.ones((8,8),bool))
            hypothesis=world.episode_records.append('ObjectHypothesis',{'name':'handle'},['a'])
            world.episode_records.append('Measurement',{'region_id':'r'},['a'])
            with self.assertRaises(ValueError):
                bench.call('perception','bind_target',region_id='r',hypothesis_id=hypothesis['id'],review={})
            review=dict(verdict='accepted',evidence='explicit visual review',object_matches_task=True,
                part_belongs_to_object=True,mask_matches_part=True)
            with self.assertRaises(ValueError):
                bench.call('perception','bind_target',region_id='r',hypothesis_id=hypothesis['id'],position=[6.,6.,2.],review=review)
            bench.presented_regions.add('r')
            with self.assertRaises(ValueError):
                bench.call('perception','bind_target',region_id='r',hypothesis_id=hypothesis['id'],position=[600.,6.,2.],review=review)
            self.assertEqual(world.target_measurements,{})
            with self.assertRaises(ValueError):
                bench.call('perception','bind_target',region_id='r',hypothesis_id=hypothesis['id'],position=[6.,6.,2.],review=review,previous_target_ref='missing')
            self.assertEqual(world.target_measurements,{})
            result=bench.call('perception','bind_target',region_id='r',hypothesis_id=hypothesis['id'],position=[6.,6.,2.],review=review)
            self.assertEqual(result['status'],'localized')
            self.assertTrue(result['interaction_ready'])
            self.assertIsInstance(result['record_id'],int)
            status=bench.call('world','target_status',target_ref=result['target_ref'])
            self.assertEqual(status['verdict'],'true')
            self.assertEqual(status['evidence'],[{'kind':'measurement','value':result['record_id']}])
            self.assertEqual(bench.call('world','observation_status')['verdict'],'true')
            bench.call('world','reject',record_id=hypothesis['id'],reason='new evidence rejects identity')
            from embodied_cap_harness.perception.target_measurements import resolve_measurement
            self.assertFalse(resolve_measurement(world,result['target_ref'])['interaction_ready'])
            self.assertEqual(bench.call('world','target_status',target_ref=result['target_ref'])['verdict'],'unknown')

    def test_incremental_agent_feeds_images_and_preserves_variables(self):
        from embodied_cap_harness.runtime.coding_agent import run_coding
        world = WorldService()
        world.ingest([Observation('head-0','head',0,0.,np.ones((8,8))*2,np.eye(4),
            np.zeros((8,8),bool),np.zeros((8,8),bool),np.zeros((8,8,3),np.uint8))])
        calls = []
        def model(messages):
            calls.append(messages.copy())
            if len(calls)==1:
                return {'code':'value=41\ndisplay(perception.crop(observation_id="head-0",box=[0,0,4,4]))', 'summary':'inspect','finish':True}
            return {'code':'assert value==41\ndisplay(value+1)', 'summary':'continue'}
        with tempfile.TemporaryDirectory() as root:
            harness = SimpleNamespace(world=world,instruction='inspect',max_rounds=2,
                localization_only=True,frame_count=0,_camera_mounts=lambda:{},
                _round_observation=lambda ctx,n:None,coding_model_client=model,
                _json=lambda p,d:None)
            ctx = SimpleNamespace(observe_now=lambda **kw:{},perception_frame=lambda obs:{'eef':[0,0,0]})
            api = SimpleNamespace(world=world,ctx=ctx)
            final = {'scope':'localization_only','rounds':[],'success':False}
            run_coding(harness,api,final,Path(root))
            self.assertTrue(all(r['code_ok'] for r in final['rounds']))
            image_messages = [m for m in calls[1] if isinstance(m.get('content'),list)
                and any(p.get('type')=='image_url' for p in m['content'])]
            # Turn 1 initial observation + turn 1 displayed crop; unchanged turn 2 skips duplicate raw RGB.
            self.assertEqual(len(image_messages),2)

    def test_remote_records_pixels_and_persistence(self):
        world = WorldService()
        depth=np.ones((8,8))*2;depth[0,0]=np.nan
        frame = Observation('head-0','head',0,0.,depth,np.eye(4),
            np.zeros((8,8),bool),np.zeros((8,8),bool),np.zeros((8,8,3),np.uint8))
        world.ingest([frame],robot_state=RobotRecord(0,0.,(('joint',(1.,),(1,)),)))
        with tempfile.TemporaryDirectory() as root:
            bench = Workbench(SimpleNamespace(world=world),root)
            session = CodingSession(bench.handle)
            try:
                r = session.execute('views=world.latest_observations()\ndisplay(views[0].observation_id)')
                self.assertTrue(r['ok'], r)
                self.assertEqual(r['displays'][0]['text'], "'head-0'")
                r=session.execute("assert 'segment' in dir(perception);assert not hasattr(perception,'ground')")
                self.assertTrue(r['ok'],r)
                r=session.execute('observation=world.observation(observation_id="head-0")\nassert observation.depth[0][0] is None')
                self.assertTrue(r['ok'],r)
                self.assertIsNotNone(bench.call('world','observation',observation_id='head-0')['robot_state'])
                self.assertEqual(bench.call('world','query',kind='Observation')[0]['record_id'],'head-0')
                r = session.execute('display(perception.crop(observation_id="head-0",box=[0,0,4,4]))')
                self.assertEqual(r['displays'][0]['type'],'image')
                zoom=bench.call('perception','crop',observation_id='head-0',box=[0,0,4,4],scale=2)
                self.assertEqual(zoom['image_size'],[8,8])
                np.testing.assert_allclose(np.asarray(zoom['pixel_to_original'])@[.5,2.5,1],[0,1])
                r = session.execute('m=perception.intersect_plane(observation_id="head-0",pixel=[2,2],normal=[0,0,1],offset=-2)\ndisplay(m.position)')
                self.assertTrue(r['ok'],r)
                self.assertEqual(len(world.episode_records.query('Measurement')),1)
                code='''
done=False
def guard(verdict):
    return {'verdict':verdict,'reason':'current observation evaluated','evidence':[{'kind':'observation','value':'head-0'}]}
def sample(context):
    global done
    done=True
    return guard('true')
plan.add('inspect',Subgoal('view inspected',lambda c:guard('true'),{},
    {'inspect':sample},'inspect',lambda c:guard('true' if done else 'unknown'),
    lambda c,e:'needs_planning'))
plan.tick('inspect',{})
'''
                self.assertTrue(session.execute(code)['ok'])
                r=session.execute("display(plan.tick('inspect',{}))")
                self.assertTrue(r['ok'],r)
                plans=world.episode_records.query('PlanRecord')
                self.assertEqual(plans[-1]['payload']['records']['inspect']['status'],'completed')
                code='''
import time
plan.add('wait',Subgoal('await evidence',lambda c:guard('true'),{},
    {'wait':lambda c:guard('unknown')},'wait',lambda c:guard('unknown'),
    lambda c,e:'needs_planning',timeout=.001))
plan.tick('wait',{})
time.sleep(.02)
assert plan.tick('wait',{})['status']=='running'
'''
                r=session.execute(code)
                self.assertTrue(r['ok'],r)
            finally:
                session.close()
            world.save(Path(root)/'checkpoint')
            loaded = WorldService.load(Path(root)/'checkpoint')
            self.assertEqual(loaded.episode_records.query(),world.episode_records.query())

    def test_rejected_candidate_cannot_be_accepted_unchanged(self):
        world = WorldService()
        row = world.episode_records.append('ObjectHypothesis',{'name':'handle'})
        world.episode_records.reject(row['id'],'wrong object')
        with self.assertRaises(ValueError):
            world.episode_records.append('ObjectHypothesis',{'name':'handle'})
        with tempfile.TemporaryDirectory() as root:
            bench=Workbench(SimpleNamespace(world=world),root)
            with self.assertRaises(ValueError):
                bench.handle('check_success',[],{})

    def test_small_far_view_mask_requires_multiview_or_close_range_support(self):
        world = WorldService()
        h, w = 24, 24
        depth_far = np.full((h, w), 1.8, float)
        depth_occluded = np.full((h, w), 1.0, float)
        proj = np.eye(4)
        proj[0, 0] = proj[1, 1] = 10.0
        proj[0, 2] = proj[1, 2] = 12.0
        f_far = Observation('ob-far', 'agentview_right', 1, 0.1, depth_far, proj,
            np.zeros((h, w), bool), np.zeros((h, w), bool), np.zeros((h, w, 3), np.uint8))
        f_occ = Observation('ob-occ', 'agentview_left', 1, 0.1, depth_occluded, proj,
            np.zeros((h, w), bool), np.zeros((h, w), bool), np.zeros((h, w, 3), np.uint8))
        world.ingest([f_far, f_occ])
        with tempfile.TemporaryDirectory() as root:
            bench = Workbench(SimpleNamespace(world=world), root)
            hyp = bench.call('world', 'append', kind='ObjectHypothesis',
                payload={'name': 'lever', 'object': 'faucet', 'part': 'handle'},
                observation_ids=['ob-far'])
            mask = np.zeros((h, w), bool)
            mask[10:15, 10:15] = True  # 25 px (< 400 px) at 1.8 m (> 1.2 m)
            bench.regions['reg-far'] = (f_far, mask)
            bench.presented_regions.add('reg-far')
            world.episode_records.append('Measurement', {'method': 'sam3_box', 'region_id': 'reg-far'}, ['ob-far'])
            measured = bench.call('perception', 'measure', region_id='reg-far')
            self.assertGreater(measured['quality']['median_depth_m'], 1.2)
            other = [c for c in measured['quality']['crossview_support'] if not c['is_source']]
            self.assertEqual(other[0]['classification'], 'surface_occluded')
            review = {'verdict': 'accepted', 'evidence': 'inspected',
                      'object_matches_task': True, 'part_belongs_to_object': True, 'mask_matches_part': True}
            with self.assertRaisesRegex(ValueError, 'small far-view mask'):
                bench.call('perception', 'bind_target', region_id='reg-far', hypothesis_id=hyp['id'],
                    position=measured['centroid'], review=review)
            # When the second view confirms depth consistency, binding succeeds.
            confirm_proj=proj.copy();confirm_proj[0,3]=-1.
            f_confirm = Observation('ob-occ-2', 'agentview_left', 2, 0.2, depth_far.copy(), confirm_proj,
                np.zeros((h, w), bool), np.zeros((h, w), bool), np.zeros((h, w, 3), np.uint8))
            f_far2 = Observation('ob-far-2', 'agentview_right', 2, 0.2, depth_far.copy(), proj,
                np.zeros((h, w), bool), np.zeros((h, w), bool), np.zeros((h, w, 3), np.uint8))
            world.ingest([f_far2, f_confirm])
            hyp2 = bench.call('world', 'append', kind='ObjectHypothesis',
                payload={'name': 'lever2', 'object': 'faucet', 'part': 'handle'},
                observation_ids=['ob-far-2'])
            bench.regions['reg-far-2'] = (f_far2, mask)
            bench.presented_regions.add('reg-far-2')
            world.episode_records.append('Measurement', {'method': 'sam3_box', 'region_id': 'reg-far-2'}, ['ob-far-2'])
            bound = bench.call('perception', 'bind_target', region_id='reg-far-2', hypothesis_id=hyp2['id'],
                position=measured['centroid'], review=review)
            self.assertEqual(len(bound['crossview_support']), 2)
            self.assertTrue(any(not c['is_source'] and c['classification'] == 'depth_consistent'
                for c in bound['crossview_support']))

    def test_remote_api_discoverable_and_action_record_append_blocked(self):
        from embodied_cap_harness.runtime.policy_worker import RemoteAPI
        api = RemoteAPI('http://127.0.0.1:0', 'tok')
        names = dir(api)
        for required in ('move_arm', 'set_eef_orientation', 'set_gripper', 'move_base', 'move_torso', 'compliant_contact', 'observe'):
            self.assertIn(required, names)
        self.assertNotIn('workbench', names)
        with self.assertRaisesRegex(AttributeError, 'move_arm'):
            _ = api.push_drawer
        world = WorldService()
        with tempfile.TemporaryDirectory() as root:
            bench = Workbench(SimpleNamespace(world=world), root)
            with self.assertRaisesRegex(ValueError, 'system-authored'):
                bench.call('world', 'append', kind='ActionRecord', payload={'action': 'push'})
