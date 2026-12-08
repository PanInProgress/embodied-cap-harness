import unittest,os,json,requests
from types import SimpleNamespace
from unittest.mock import patch,Mock
import numpy as np
from embodied_cap_harness.runtime.search_session import SearchSession
from embodied_cap_harness.runtime.python_policy import execute
from embodied_cap_harness.perception.grounding_association import ground_part
from tests.test_typed_harness import frame


class SearchSessionTests(unittest.TestCase):
    def test_identity_network_retry_is_bounded_and_pinned(self):
        from embodied_cap_harness.perception.target_identity import review_identity
        response=Mock(status_code=200);response.json.return_value={'choices':[{'message':{'content':json.dumps(dict(status='verified',reason='Own front panel',view_need=''))}}]}
        audit=[];f=self.make_frame('review')
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'unit-test'}),patch(
            'embodied_cap_harness.perception.target_identity.requests.post',side_effect=[requests.ConnectionError('DNS'),response]) as post:
            result=review_identity(f,'drawer front',[.1,.1,.2,.2],[0,0,.5,.5],audit.append)
        self.assertEqual(result['status'],'verified');self.assertEqual(post.call_count,2)
        self.assertEqual(post.call_args_list[0].kwargs['json'],post.call_args_list[1].kwargs['json'])
        self.assertEqual(audit[0]['transport_errors'],['ConnectionError'])
        with patch.dict(os.environ,{'DASHSCOPE_API_KEY':'unit-test'}),patch(
            'embodied_cap_harness.perception.target_identity.requests.post',side_effect=requests.ConnectionError('DNS')) as post:
            result=review_identity(f,'drawer front',[.1,.1,.2,.2],[0,0,.5,.5])
        self.assertEqual(result['status'],'backend_error');self.assertEqual(post.call_count,2)

    def test_excessive_target_uncertainty_fails_before_part_promotion(self):
        from embodied_cap_harness.world.world_model import WorldService
        from embodied_cap_harness.perception.target_measurements import measure_mask,resolve_measurement,promote_measurement
        world=WorldService();f=self.make_frame('quality');world.ingest([f])
        try:
            mask=np.zeros_like(f.depth,bool);mask[7:15,7:15]=True
            measured=measure_mask(world,f,mask,'drawer front')
            world.target_measurements[measured['target_ref']]['uncertainty_m']=.027428282753708788
            result=resolve_measurement(world,measured['target_ref'])
            self.assertEqual(result['status'],'geometry_insufficient')
            self.assertEqual(result['max_uncertainty_m'],.02)
            self.assertNotIn('part_id',promote_measurement(world,measured['target_ref']))
            self.assertFalse(world.snapshot().parts)
        finally:world.close()

    def test_cancelled_primitive_keeps_original_interrupt_and_receipt(self):
        from embodied_cap_harness.runtime.harness import HarnessApi
        from embodied_cap_harness.world.world_model import WorldService
        world=WorldService();world.ingest([frame()]);rows=[]
        api=object.__new__(HarnessApi);api.world=world;api.candidates={};api.unknown_paths={}
        api.ctx=SimpleNamespace(step_count=0,visibility_map=None,gripper_closed=False,
            env=SimpleNamespace(_get_observations=lambda:{}),eef_pos=lambda o:np.zeros(3),
            perception_frame=lambda o:{})
        api.frame_count=lambda:0;api.record=rows.append
        def cancel():raise KeyboardInterrupt('test cancellation')
        try:
            with self.assertRaises(KeyboardInterrupt):api.invoke('rotate','move_base',{},1,cancel)
            self.assertIn('KeyboardInterrupt',rows[-1]['reason'])
        finally:world.close()

    def make_frame(self,uid):
        f=frame()
        from dataclasses import replace
        return replace(f,observation_id=uid,rgb=np.zeros((24,24,3),np.uint8))

    def test_bounded_deduplicated_node_scoped_views(self):
        s=SearchSession(capacity=2)
        for uid in ['a','a','b','c']:s.capture('find',self.make_frame(uid),{'base_pose':[1,2,.3]})
        self.assertEqual([v['observation_id'] for v in s.readout('find')['views']],['b','c'])
        self.assertEqual(s.readout('other')['views'],[])
        self.assertTrue(s.readout('other')['ok'])
        self.assertNotIn('image',s.readout('find')['views'][0])
        self.assertTrue(s.select('find')[0]['image'].startswith(b'\xff\xd8'))

    def test_handoff_requires_real_captured_evidence(self):
        s=SearchSession();s.capture('find',self.make_frame('a'),{})
        with self.assertRaises(ValueError):s.select('find',['invented'])
        with self.assertRaises(ValueError):s.select('different',['a'])
        entries=s.handoff('find',['a']);s.mark_presented('find',entries)
        with self.assertRaisesRegex(ValueError,'already shown'):s.handoff('find',['a'])
        s.capture('find',self.make_frame('b'),{})
        self.assertEqual(s.handoff('find',['b'])[0]['observation_id'],'b')

    def test_handoff_continues_same_node_without_completion(self):
        s=SearchSession();s.capture('find',self.make_frame('a'),{})
        api=SimpleNamespace(active_node_type='locate',active_node_id='find',search_session=s,
            ctx=SimpleNamespace(motion_events=[]))
        result=execute('def run(api):\n    return {"status":"needs_planning","reason_code":"search_views_ready","outputs":{"observation_ids":["a"]}}',api)
        self.assertEqual(result['node_status'],'needs_planning')
        self.assertEqual(result['search_evidence'][0]['observation_id'],'a')

    def test_search_handoff_keeps_graph(self):
        from embodied_cap_harness.planning.task_graph import TaskGraph
        from embodied_cap_harness.planning.planner_prompts import build
        g=TaskGraph();g.nodes={'find':dict(id='find',type='locate',goal='Find drawer',depends_on=[],inputs={},outputs=['target_ref'],acceptance='target_localized')}
        g.recent=dict(status='needs_planning',reason_code='search_views_ready')
        mode,prompt=build('task','world','views ready',g,{},'',set(),set())
        self.assertEqual(mode,'node_policy')
        self.assertIn('recognition obligation',prompt)
        self.assertIn('Budgets persist',prompt)
        self.assertNotIn('e.g. set_eef_orientation(delta_rotvec=[0,0,0.1])',prompt)
        from embodied_cap_harness.planning.planner_prompts import RECOVER
        self.assertIn('visible|inferred_direction|unknown',RECOVER)
        self.assertIn('recognition obligation',RECOVER)

    def test_uncaptured_handoff_is_repairable_not_execution_error(self):
        api=SimpleNamespace(active_node_type='locate',active_node_id='find',search_session=SearchSession(),
            ctx=SimpleNamespace(motion_events=[]))
        result=execute('def run(api):\n    return {"status":"needs_planning","reason_code":"search_views_ready","outputs":{"observation_ids":["not-captured"]}}',api)
        self.assertEqual(result['reason_code'],'policy_api_contract_error')
        self.assertIn('capture_view',result['reason'])

    def test_documented_positional_base_argument_is_dispatched(self):
        calls=[]
        def move_base(target_pose):return dict(ok=True)
        def invoke(uid,name,kwargs,*rest):calls.append((name,kwargs));return {'ok':True}
        api=SimpleNamespace(active_node_type='locate',ctx=SimpleNamespace(motion_events=[]),
            move_base=move_base,invoke=invoke,candidates={},unknown_paths={})
        result=execute('def run(api):\n    api.move_base([1,2,.3])\n    return {"status":"blocked"}',api)
        self.assertEqual(calls,[('move_base',{'target_pose':[1,2,.3]})])

    def test_wrong_parent_identity_rejected_before_sam_or_measurement(self):
        f=self.make_frame('a')
        def proposal(view,query,audit=None,**kw):
            audit(dict(raw_response='{"box":[.1,.2,.3,.4],"parent_box":[0,0,1,1]}'.replace('.1','0.1').replace('.2','0.2').replace('.3','0.3').replace('.4','0.4')))
            return [.1,.2,.3,.4],'proposed'
        with patch('embodied_cap_harness.perception.visual_fallback.propose_box',side_effect=proposal),patch(
            'embodied_cap_harness.perception.target_identity.review_identity',return_value=dict(status='not_target',reason='adjacent closed drawer',view_need='look lower')),patch('embodied_cap_harness.runtime.gpu_client.call') as sam:
            result=ground_part(None,f,'open drawer handle')
        self.assertEqual(result['status'],'ambiguous')
        self.assertEqual(result['reason'],'task_entity_identity_unconfirmed')
        sam.assert_not_called()

    def test_blocking_grounding_reuses_pinned_view_without_model_recall(self):
        from embodied_cap_harness.runtime.harness import HarnessApi
        from embodied_cap_harness.world.world_model import WorldService
        world=WorldService();f=self.make_frame('a');world.ingest([f])
        api=object.__new__(HarnessApi);api.world=world;api.ctx=SimpleNamespace(observe_now=lambda **kw:None)
        api.target_results={};api.target_budget=6;api.active_node_goal='Find drawer front'
        try:
            self.assertEqual(api._resolve_target('',f.camera_id,None,None,f.observation_id)['status'],'invalid_input')
            with patch('embodied_cap_harness.perception.task_grounding.ground_task_target',return_value={'status':'not_found','reason':'no_visual_match'}) as infer:
                api._resolve_target('drawer front',f.camera_id,None,None,f.observation_id)
                api._resolve_target('drawer front',f.camera_id,None,None,f.observation_id)
            self.assertEqual(infer.call_count,1)
            self.assertEqual(api.target_budget,5)
        finally:world.close()

if __name__=='__main__':unittest.main()
