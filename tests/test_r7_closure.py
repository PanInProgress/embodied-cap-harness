import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from test_stream_bridge import module
from embodied_cap_harness.runtime.coding_agent import run_coding
from embodied_cap_harness.world.world_model import WorldService
from embodied_cap_harness.world.world_types import Observation


class ClosureTests(unittest.TestCase):
    def test_wire_rgb_is_usable_as_numpy_pixels_without_mutating_source(self):
        from embodied_cap_harness.runtime.coding_session import CodingSession
        from embodied_cap_harness.runtime.workbench import image_payload
        rgb=np.arange(18,dtype=np.uint8).reshape(2,3,3);payload=image_payload(rgb)
        session=CodingSession(lambda *a:{'rgb':payload,'observation_id':'a'})
        try:
            result=session.execute("obs=world.observation(observation_id='a'); rgb=np.array(obs['rgb']).astype(np.uint8); print(rgb.shape, int(rgb.sum())); display(Image.fromarray(rgb)); rgb[0,0]=255; print(int(np.asarray(obs['rgb']).sum()))")
            self.assertTrue(result['ok'],result.get('error'))
            self.assertIn('(2, 3, 3) 153',result['stdout'])
            self.assertTrue(result['stdout'].rstrip().endswith('153'))
            self.assertEqual(result['displays'][0]['type'],'image')
        finally:session.close()
    def test_agent_can_exit_for_missing_evidence_without_fake_localization_or_success(self):
        world=WorldService();world.ingest([Observation('a','camera',0,0.,np.ones((8,8)),np.eye(4),
            np.zeros((8,8),bool),np.zeros((8,8),bool),np.zeros((8,8,3),np.uint8))])
        with tempfile.TemporaryDirectory() as root:
            harness=SimpleNamespace(world=world,instruction='locate',max_rounds=5,localization_only=True,frame_count=0,
                _camera_mounts=lambda:{},_round_observation=lambda *a:None,_json=lambda *a:None,
                coding_model_client=lambda messages:dict(code='',summary='identity unresolved',stop_reason='No view confirms the required part.'))
            ctx=SimpleNamespace(observe_now=lambda **kw:{},perception_frame=lambda obs:{'robot_step':0})
            final=dict(scope='localization_only',rounds=[],success=False)
            run_coding(harness,SimpleNamespace(world=world,ctx=ctx),final,Path(root))
            self.assertEqual(final['status'],'agent_stopped_unverified')
            self.assertEqual(len(final['rounds']),1)
            self.assertFalse(final['success'])
            self.assertTrue(final['unresolved_requirements'])
            self.assertNotIn('independent_localization_passed',final)
    def test_query_shape_error_explains_list_and_can_recover_in_same_python_session(self):
        from embodied_cap_harness.runtime.coding_session import CodingSession
        session=CodingSession(lambda *a:[{'id':3,'payload':{'label':'candidate'}}])
        try:
            bad=session.execute("rows=world.query(kind='ObjectHypothesis',record_id=3); print(rows['payload'])")
            self.assertFalse(bad['ok'])
            self.assertEqual(bad['diagnostic']['failure_code'],'record_list_indexed_as_record')
            self.assertIn('rows[0]',bad['diagnostic']['recovery'])
            recovered=session.execute("print(rows[0]['payload']['label'])")
            self.assertTrue(recovered['ok'])
            self.assertIn('candidate',recovered['stdout'])
        finally:session.close()
    def test_structured_diagnostic_survives_http_and_worker_feedback(self):
        from embodied_cap_harness.runtime.coding_session import CodingSession
        from embodied_cap_harness.perception.diagnostics import EvidenceDiagnostic
        def handler(*args):raise EvidenceDiagnostic(dict(failure_code='outside_mask',projected_uv=[4,5]))
        session=CodingSession(handler)
        try:
            result=session.execute("perception.diagnose(region_id='r',position=[0,0,1])")
            self.assertFalse(result['ok'])
            self.assertEqual(result['diagnostic']['failure_code'],'outside_mask')
            self.assertEqual(result['diagnostic']['projected_uv'],[4,5])
        finally:session.close()
    def test_last_round_verified_roles_and_geometry_end_without_extra_finish_turn(self):
        world=WorldService();world.ingest([Observation('a','camera',0,0.,np.ones((8,8))*2,np.eye(4),
            np.zeros((8,8),bool),np.zeros((8,8),bool),np.zeros((8,8,3),np.uint8))])
        code=["""plan.add('locate', Subgoal(goal='localize handle for pulling',precondition=lambda c:world.observation_status(),
roles={},states={'seek':None},initial='seek',verify=lambda c:world.target_status(target_ref=c.get('target_ref'),subgoal_id='locate'),recovery=lambda c,e:'needs_planning'))
h=world.append(kind='ObjectHypothesis',payload={'object':'fixture','part':'handle'},observation_ids=['a'])
plan.bind_roles('locate',{'object':'fixture','part':'handle','hypothesis_id':h['id'],'interaction':'pull','purpose':'open'},reason='parent and handle visible')
r=perception.segment(observation_id='a',box=[0,0,8,8],label='handle')
display(r)
""", """m=perception.measure(region_id=r['region_id'])
b=perception.bind_target(region_id=r['region_id'],hypothesis_id=h['id'],subgoal_id='locate',part_role='handle',position=m['points'][24],
review={'verdict':'accepted','evidence':'actual displayed mask inspected','object_matches_task':True,'part_belongs_to_object':True,'mask_matches_part':True,
'identity_evidence':'parent body observed','part_relationship':'handle attached to parent','alternatives':'background excluded','remaining_uncertainties':[]})
plan.tick('locate',{'target_ref':b['target_ref']})
"""]
        calls=[]
        def model(messages):
            calls.append(messages)
            self.assertNotIn('cad_geom_ids',json.dumps(messages))
            # Check actual wire context, not merely an unused prompt constant.
            self.assertIn('plan.bind_roles',messages[0]['content'])
            self.assertIn('part_relationship',messages[0]['content'])
            self.assertIn('perception.diagnose',messages[0]['content'])
            self.assertIn('subgoal_id',messages[0]['content'])
            if len(calls)==2:
                context=json.loads(messages[-1]['content'][0]['text'])
                self.assertTrue(context['recent_python_cells'][0]['ok'])
                self.assertIn("plan.add('locate'",context['recent_python_cells'][0]['code'])
            return dict(code=code[len(calls)-1],summary='analysis')
        def sam(worker,payload,**kw):np.savez(kw['output'],masks=np.ones((1,8,8),bool),scores=np.array([.9]))
        with tempfile.TemporaryDirectory() as root,patch('embodied_cap_harness.runtime.gpu_client.call',side_effect=sam):
            harness=SimpleNamespace(world=world,instruction='locate',max_rounds=2,localization_only=True,frame_count=0,
                _camera_mounts=lambda:{},_round_observation=lambda *a:None,coding_model_client=model,_json=lambda *a:None)
            ctx=SimpleNamespace(observe_now=lambda **kw:{},perception_frame=lambda obs:{'robot_step':0})
            final=dict(scope='localization_only',rounds=[],success=False)
            run_coding(harness,SimpleNamespace(world=world,ctx=ctx),final,Path(root))
            self.assertEqual(final['status'],'localization_stage_verified')
            self.assertFalse(final['success'])
            self.assertNotIn('independent_localization_passed',final)
            published=[r for r in world.episode_records.rows if r['payload'].get('method')=='reviewed_target_binding']
            self.assertEqual(published[0]['payload']['subgoal_id'],'locate')
            self.assertIn('target_snapshot',published[0]['payload'])

    def test_revoked_wrong_publication_still_closes_gate(self):
        evaluator=module('evaluate_acceptance_gate')
        with tempfile.TemporaryDirectory() as temp:
            repo=Path(temp);root=repo/'outputs/localization';root.mkdir(parents=True)
            def save(path,data):path.write_text(json.dumps(data))
            save(repo/'freeze.json',{'config':{'phase':'formal'}})
            save(repo/'freeze_verification_after.json',{'valid':True})
            save(repo/'environment_before.json',{'sam':'fixed'});save(repo/'environment_after.json',{'sam':'fixed'})
            rows=[];pubs=[];human=[]
            for task in ('CloseDrawer','OpenMicrowave','TurnOnSinkFaucet'):
                for repeat in (1,2,3):
                    name=task+str(repeat);rows.append(dict(task=task,repeat=repeat,run_dir='outputs/localization/'+name,
                        independent_localization_passed=True,token_usage_summary={'max_prompt_tokens':20000}))
                    image=root/(name+'.png');image.write_bytes(b'synthetic-image')
                    pubs.append(dict(run=name,record_id=1,image=str(image),independent_review={'verdict':'pass'}))
                    human.append(dict(run=name,binding_record_id=1,verdict='pass',reason='inspected',image_sha256=hashlib.sha256(image.read_bytes()).hexdigest()))
            save(root/'latest_summary.json',rows);save(root/'publication_index.json',pubs);save(root/'visual_reviews.json',human)
            self.assertTrue(evaluator.gate(root)['contact_unlocked'])
            pubs.append(dict(run='TurnOnSinkFaucet2',record_id=0,revoked=True,image='missing',independent_review={'verdict':'fail'}))
            save(root/'publication_index.json',pubs)
            result=evaluator.gate(root)
            self.assertFalse(result['contact_unlocked'])
            self.assertEqual(result['false_release_count'],1)

    def test_agent_cannot_forge_authoritative_binding_record(self):
        from embodied_cap_harness.runtime.workbench import Workbench
        with tempfile.TemporaryDirectory() as root:
            bench=Workbench(SimpleNamespace(world=WorldService()),root)
            with self.assertRaisesRegex(ValueError,'runtime-authored'):
                bench.call('world','append',kind='Measurement',payload={'method':'reviewed_target_binding'})
