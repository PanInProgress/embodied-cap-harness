import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
import numpy as np
import requests
from embodied_cap_harness.runtime.episode_trace import EpisodeTrace,EvidenceTraceUnavailable
from embodied_cap_harness.runtime.model_client import complete
from embodied_cap_harness.world.world_model import WorldService
from embodied_cap_harness.world.world_types import Observation


class TraceTests(unittest.TestCase):
    def test_callback_fault_still_flushes_evidence_without_poisoning_valid_recovery(self):
        with TemporaryDirectory() as root:
            trace=EpisodeTrace(root);effects=[]
            def callback():effects.append('partial');raise ValueError('ordinary evidence rejection')
            with self.assertRaises(ValueError):trace.tool('motion',[],{},callback,after=lambda:effects.append('flushed'))
            self.assertEqual(effects,['partial','flushed']);self.assertIsNone(trace.recording_failure)
            self.assertEqual(trace.tool('query',[],{},lambda:True),True)

    def test_revised_roles_must_be_explicit_before_binding(self):
        from embodied_cap_harness.runtime.stage_contract import binding_contract,latest_plan
        from embodied_cap_harness.runtime.sdk_contract import ContractDiagnostic
        world=WorldService();records=world.episode_records
        old=records.append('ObjectHypothesis',{'object':'fixture','part':'handle'})
        new=records.append('ObjectHypothesis',{'object':'fixture','part':'handle'},supersedes=old['id'])
        roles=dict(object='fixture',part='handle',interaction='pull',purpose='operate',hypothesis_id=old['id'])
        records.append('PlanRecord',{'definitions':{'locate':{'roles':roles}}})
        with self.assertRaises(ContractDiagnostic) as error:binding_contract(records,'locate',new,'handle')
        self.assertIn('BEFORE bind_target',error.exception.diagnostic['recovery'])
        self.assertEqual(latest_plan(records)['definitions']['locate']['roles']['hypothesis_id'],old['id'])
        records.append('PlanRecord',{'definitions':{'locate':{'roles':dict(roles,hypothesis_id=new['id']),'role_revision':1}}})
        self.assertEqual(binding_contract(records,'locate',new,'handle')['role_revision'],1)

    def test_historical_diagnostics_compact_but_latest_and_visuals_remain(self):
        from embodied_cap_harness.runtime.context_projection import project_messages
        from embodied_cap_harness.runtime.workbench import image_payload
        def image(n):return dict(type='image_url',image_url={'url':'data:image/png;base64,'+image_payload(np.full((8,8,3),n,np.uint8))['data']})
        archive=[dict(role='system',content='s'*20000),dict(role='user',content='task')]
        for n in range(1,17):
            feedback=dict(ok=False,cell_id=n,error='old unresolved source error',python_state={},diagnostic=dict(
                failure_code='source_conflict',observation_id='old-source',views=[{'detail':'x'*500} for _ in range(20)]))
            feedback['cell_commit']={'rolled_back':False,'action_record_ids':[99],'records':[{'id':99,'kind':'ActionRecord'}]}
            feedback['remaining_requirements']=['repeated old requirement']*10
            archive.extend([dict(role='assistant',content='SUMMARY: inspect\n```python\n'+'# old complete cell\n'*2000+'x=1\n```'),dict(role='user',content=[dict(type='text',text=json.dumps(feedback))])])
        latest=dict(ok=False,cell_id=17,error='latest complete error',python_state={},displayed_region_ids=['a','b'],diagnostic={'failure_code':'stage_role_mismatch','expected':{'hypothesis_id':2},'actual':{'hypothesis_id':3}})
        archive.append(dict(role='assistant',content='SUMMARY: current\n```python\nx=2\n```'))
        archive.append(dict(role='user',content=[dict(type='text',text=json.dumps(latest)),image(100),image(101)]))
        context=dict(task='inspect',stage_plans=[],target_hypotheses=[],measurements=[],recent_python_cells=[dict(round=17,summary='inspect',ok=False,error='latest complete error')])
        archive.append(dict(role='user',content=[dict(type='text',text=json.dumps(context))]+[image(n) for n in (1,2,3)]))
        projected,trace=project_messages(archive)
        self.assertLess(trace['estimated_tokens'],30000)
        self.assertTrue(trace['code_omissions']);self.assertTrue(all(r['method']=='world.execution' for r in trace['code_omissions']))
        self.assertEqual(trace['visible_region_ids'],['a','b'])
        feedbacks=[json.loads(m['content'][0]['text']) for m in projected if isinstance(m.get('content'),list) and m['content'] and m['content'][0].get('type')=='text' and m['content'][0]['text'].startswith('{"ok":')]
        self.assertEqual(feedbacks[-1]['diagnostic'],latest['diagnostic']);self.assertEqual(feedbacks[-1]['error'],latest['error'])
        self.assertEqual(feedbacks[0]['diagnostic']['observation_id'],'old-source');self.assertIn('full_cell_query',feedbacks[0]['diagnostic'])
        self.assertEqual(feedbacks[0]['cell_commit']['action_record_ids'],[99]);self.assertFalse(feedbacks[0]['cell_commit']['rolled_back'])
        self.assertTrue(trace['historical_feedback_omissions'])
        self.assertEqual(sum(p.get('type')=='image_url' for m in projected if isinstance(m.get('content'),list) for p in m['content']),5)

    def test_motion_enum_receipt_through_http_and_trace(self):
        from dataclasses import dataclass
        from unittest.mock import patch
        from embodied_cap_harness.runtime.workbench import Workbench
        from embodied_cap_harness.runtime.coding_session import CodingSession
        from embodied_cap_harness.contracts.types import VerdictState
        @dataclass
        class Fact:
            state: VerdictState
        world=WorldService();ctx=SimpleNamespace(step_count=0)
        with TemporaryDirectory() as root:
            bench=Workbench(SimpleNamespace(world=world,ctx=ctx),Path(root)/'workbench');bench.trace=EpisodeTrace(Path(root)/'trace')
            with patch('embodied_cap_harness.runtime.python_policy.PolicyAPI') as api:
                def motion(**kwargs):ctx.step_count+=3;return {'ok':False,'steps':3,'checks':{'verdict':VerdictState.UNKNOWN,'fact':Fact(VerdictState.INSUFFICIENT_EVIDENCE)}}
                api.return_value.move_torso.side_effect=motion
                session=CodingSession(bench.handle)
                try:
                    result=session.execute("receipt=api.move_torso(target_position=0.2); print(receipt['checks']['verdict'], receipt['steps'])")
                    self.assertTrue(result['ok'],result.get('error'));self.assertIn('unknown 3',result['stdout'])
                finally:session.close()
            self.assertEqual(ctx.step_count,3);self.assertEqual(len(world.episode_records.query('ActionRecord')),1)
            integrity=bench.trace.audit();self.assertFalse(integrity['pending_tools']);self.assertFalse(integrity['failed_tool_records'])
            tool=next((bench.trace.root/'tools').glob('*.json'));data=json.loads(tool.read_text())
            self.assertEqual(data['checks']['fact']['state'],'insufficient')

    def test_result_record_failure_is_terminal_and_never_replays_callback(self):
        with TemporaryDirectory() as root:
            trace=EpisodeTrace(root);effects=[]
            def effect():effects.append('once');return object()
            with self.assertRaises(EvidenceTraceUnavailable):trace.tool('motion',[],{},effect)
            integrity=trace.audit();self.assertFalse(integrity['pending_tools']);self.assertEqual(len(integrity['failed_tool_records']),1)
            self.assertEqual(effects,['once'])
            with self.assertRaises(EvidenceTraceUnavailable):trace.tool('motion',[],{},effect)
            with self.assertRaises(EvidenceTraceUnavailable):trace.request('later',{},'coding_agent')
            self.assertEqual(effects,['once'])

    def test_raw_sam_candidates_and_internal_binding_cloud_are_recoverable(self):
        from unittest.mock import patch
        from embodied_cap_harness.runtime.workbench import Workbench
        world=WorldService();frame=Observation('a','camera',0,0.,np.ones((8,8))*2,np.eye(4),np.zeros((8,8),bool),np.zeros((8,8),bool),np.zeros((8,8,3),np.uint8));world.ingest([frame])
        with TemporaryDirectory() as root:
            bench=Workbench(SimpleNamespace(world=world),Path(root)/'workbench');bench.trace=EpisodeTrace(Path(root)/'trace')
            def infer(*args,**kw):np.savez(kw['output'],masks=np.ones((2,8,8),bool),scores=[.9,.8])
            with patch('embodied_cap_harness.runtime.gpu_client.call',side_effect=infer):
                region=bench.call('perception','segment',observation_id='a',box=[0,0,8,8],candidate_index=1)
            pool=next((bench.trace.root/'perception').glob('*/sam_batch.json'))
            restored=bench.trace.unpack(json.loads(pool.read_text()))
            self.assertEqual(restored['masks'].shape,(2,8,8));self.assertEqual(region['candidate_index'],1)
            bench.presented_regions.add(region['region_id']);hyp=world.episode_records.append('ObjectHypothesis',{'name':'fixture'},['a'])
            bench.call('perception','bind_target',region_id=region['region_id'],hypothesis_id=hyp['id'],position=[6.,6.,2.],
                review=dict(verdict='accepted',evidence='synthetic fixture',object_matches_task=True,part_belongs_to_object=True,mask_matches_part=True))
            cloud=next((bench.trace.root/'geometry').glob('*.json'))
            result=bench.trace.unpack(json.loads(cloud.read_text()))
            self.assertEqual(result['observation_id'],'a');self.assertGreater(len(result['cloud']['points']),3)

    def test_candidate_gallery_uses_same_source_local_crop_without_selecting(self):
        from embodied_cap_harness.runtime.workbench import candidate_comparison
        rgb=np.full((480,640,3),80,np.uint8);masks=np.zeros((3,480,640),bool)
        masks[0,80:140,310:320]=True;masks[1,70:150,300:340]=True;masks[2,90:130,315:325]=True
        frame=Observation('source','camera',0,0.,np.ones((480,640)),np.eye(4),np.zeros((480,640),bool),np.zeros((480,640),bool),rgb)
        gallery,summaries=candidate_comparison(frame,masks,[.9,.7,.8],[300,70,340,150])
        self.assertEqual(gallery['original_box'],[252,22,388,198])
        self.assertEqual(gallery['observation_id'],'source');self.assertEqual(len(summaries),3)
        panel=gallery['panels'][0];left,top,right,bottom=panel['panel_box']
        original=np.asarray(panel['gallery_pixel_to_original'])@np.array([left,top,1.])
        np.testing.assert_allclose(original,[252+.5*136/(right-left)-.5,22+.5*176/(bottom-top)-.5])
        self.assertEqual([r['candidate_index'] for r in summaries],[0,1,2])
        self.assertEqual(summaries[0]['area_pixels'],600);self.assertEqual(summaries[0]['valid_depth_fraction'],1.)
        self.assertTrue(np.array_equal(rgb,np.full((480,640,3),80,np.uint8)))
        self.assertEqual(int(masks.sum()),4200)

    def test_actual_payload_roundtrip_asset_dedup_and_corruption(self):
        with TemporaryDirectory() as root:
            trace=EpisodeTrace(root);url='data:image/png;base64,'+base64.b64encode(b'png bytes').decode()
            payload={'messages':[{'content':[{'image_url':{'url':url}},{'image_url':{'url':url}}]}]}
            trace.request('r',payload,'coding_agent')
            packed=json.loads((Path(root)/'requests/r/request.json').read_text())
            self.assertEqual(trace.unpack(packed),payload)
            self.assertEqual(len(list((Path(root)/'assets').iterdir())),1)
            manifest=json.loads((Path(root)/'requests/r/input_manifest.json').read_text())
            self.assertEqual(trace.digest(payload),manifest['payload_sha256'])
            next((Path(root)/'assets').iterdir()).write_bytes(b'corrupt')
            self.assertFalse(trace.audit()['assets_complete'])

    def test_response_retry_pending_and_no_credential(self):
        with TemporaryDirectory() as root:
            trace=EpisodeTrace(root);trace.round_id=1;trace.request('r',{},'coding_agent')
            calls=[]
            def post(*args,**kwargs):
                calls.append(1)
                if len(calls)==1:raise requests.ReadTimeout()
                return SimpleNamespace(status_code=200,raise_for_status=lambda:None,
                    json=lambda:{'choices':[{'message':{'content':'SUMMARY: check\n```python\nx=1\n```'}}],'usage':{'prompt_tokens':2}})
            attempts=[]
            complete('url','synthetic-secret',{},attempts,post=post,sleep=lambda _:None,checkpoint=lambda:None,request_id='r',purpose='coding_agent',trace=trace)
            self.assertEqual(len(attempts),2);self.assertEqual(attempts[0]['cost'],'unknown_until_usage')
            self.assertEqual(trace.audit()['requests_without_response'],[])
            text=''.join(p.read_text() for p in Path(root).rglob('*') if p.is_file())
            self.assertNotIn('synthetic-secret',text)
            trace.attempt('started',{'request_id':'interrupted','attempt':1})
            self.assertEqual(trace.audit()['pending_attempts'],[('interrupted',1)])

    def test_code_and_full_explicit_decision_not_truncated(self):
        with TemporaryDirectory() as root:
            trace=EpisodeTrace(root);decision='SUMMARY: inspect\n'+'visible evidence\n'*100
            raw=decision+'```python\nx = 1\n```\nSTOP_REASON: occluded'
            trace.round_output(1,raw,{'code':'x = 1\n','summary':'inspect'})
            self.assertEqual((Path(root)/'rounds/0001/code.py').read_text(),'x = 1\n')
            self.assertIn(decision,(Path(root)/'rounds/0001/decision.md').read_text())
            trace.round_output(2,json.dumps({'summary':'explicit','code':'x=2'}),{'code':'x=2'})
            self.assertNotIn('x=2',(Path(root)/'rounds/0002/decision.md').read_text())

    def test_tool_partial_effects_and_nonfinite_geometry_are_retained(self):
        with TemporaryDirectory() as root:
            trace=EpisodeTrace(root);effects=[]
            def callback():effects.append('moved');raise ValueError('later failure')
            with self.assertRaises(ValueError):trace.tool('move_arm',[],{},callback)
            self.assertEqual(effects,['moved']);self.assertFalse(trace.audit()['pending_tools'])
            packed=trace.pack({'depth':[float('nan')],'points':np.ones((3,3))})
            self.assertTrue(np.isnan(trace.unpack(packed)['depth'][0]))

    def test_archived_frame_survives_eviction_save_and_reload(self):
        with TemporaryDirectory() as root:
            world=WorldService(evidence_root=Path(root)/'world',max_keyframes=1)
            def frame(uid,step):return Observation(uid,'camera',step,float(step),np.ones((4,4)),np.eye(4),np.zeros((4,4),bool),np.zeros((4,4),bool),np.full((4,4,3),step,np.uint8))
            world.ingest([frame('old',1)]);world.retain_episode_evidence()
            world.ingest([frame('new',2)]);world._raw.clear();world._keyframes.pop('old',None)
            world.save();world.close()
            saved=json.loads((Path(root)/'world/world.json').read_text())
            old=next(r for r in saved['observations'] if r['observation_id']=='old')
            with np.load(Path(root)/'world'/old['blob']) as a:self.assertEqual(int(a['rgb'][0,0,0]),1)
            loaded=WorldService.load(Path(root)/'world')
            self.assertIn('old',loaded._observations)

    def test_not_sent_and_interrupted_tool_are_visible(self):
        with TemporaryDirectory() as root:
            trace=EpisodeTrace(root);trace.request('over_budget',{},'coding_agent',sent=False)
            trace.event('tool_started',tool_call_id='unfinished',operation='move_arm')
            audit=trace.audit();self.assertEqual(audit['requests_without_response'],[])
            self.assertEqual(audit['pending_tools'],['unfinished'])

    def test_journal_failure_prevents_tool_side_effect(self):
        with TemporaryDirectory() as root:
            trace=EpisodeTrace(root);effects=[]
            def broken(*args,**kw):raise OSError('disk full')
            trace.event=broken
            with self.assertRaises(OSError):trace.tool('move_arm',[],{},lambda:effects.append('moved'))
            self.assertEqual(effects,[])

    def test_report_escapes_model_code_and_never_executes_it(self):
        import importlib.util
        spec=importlib.util.spec_from_file_location('trace_viewer',Path(__file__).resolve().parents[1]/'scripts/review_episode_trace.py')
        viewer=importlib.util.module_from_spec(spec);spec.loader.exec_module(viewer)
        with TemporaryDirectory() as root:
            trace=EpisodeTrace(root);trace.round_id=1
            trace.request('r',{'messages':[{'content':'<script>danger()</script>'}]},'coding_agent')
            trace.round_output(1,'SUMMARY: <script>danger()</script>\n```python\nraise Exception("must not run")\n```',{'code':'raise Exception("must not run")'})
            result=viewer.render(root);text=Path(result['report']).read_text()
            self.assertNotIn('<script>',text);self.assertIn('&lt;script&gt;',text)

    def test_real_coding_loop_records_nested_model_inputs_and_outputs(self):
        from embodied_cap_harness.runtime.coding_agent import run_coding
        with TemporaryDirectory() as root:
            world=WorldService();world.ingest([Observation('a','cam',0,0.,np.ones((8,8)),np.eye(4),np.zeros((8,8),bool),np.zeros((8,8),bool),np.zeros((8,8,3),np.uint8))])
            calls=[]
            def model(messages):
                if len(messages)==1:
                    return json.dumps({'objects':[{'label':'fixture','camera_id':'cam','uncertainties':['part unknown']}]})
                calls.append(1)
                if len(calls)==1:return 'SUMMARY: inspect scene\n```python\ninventory=perception.describe_scene()\nprint(len(inventory["hypotheses"]))\n```'
                return 'SUMMARY: insufficient evidence\n```python\n```\nSTOP_REASON: part is not confirmed'
            harness=SimpleNamespace(world=world,instruction='locate',max_rounds=2,localization_only=True,frame_count=0,
                _camera_mounts=lambda:{},_round_observation=lambda *a:None,coding_model_client=model,_json=lambda p,d:None)
            ctx=SimpleNamespace(observe_now=lambda **kw:{},perception_frame=lambda obs:{'robot_step':0})
            final={'scope':'localization_only','rounds':[],'success':False}
            run_coding(harness,SimpleNamespace(world=world,ctx=ctx),final,Path(root))
            trace=EpisodeTrace(Path(root)/'trace');audit=trace.audit()
            self.assertTrue(audit['assets_complete'],audit);self.assertEqual(audit['requests_without_response'],[])
            manifests=list((trace.root/'requests').glob('*/input_manifest.json'))
            purposes=[json.loads(p.read_text())['purpose'] for p in manifests]
            self.assertEqual(purposes.count('coding_agent'),2);self.assertEqual(purposes.count('neutral_scene_description'),1)
            self.assertTrue((trace.root/'rounds/0001/code.py').exists())
            self.assertEqual(final['status'],'agent_stopped_unverified')
            world.close()


if __name__=='__main__':unittest.main()
