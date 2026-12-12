import json
from dataclasses import replace
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import requests

from embodied_cap_harness.runtime.context_projection import record_summary,project_messages
from embodied_cap_harness.runtime.model_client import complete
from embodied_cap_harness.perception.diagnostics import diagnose,EvidenceDiagnostic
from embodied_cap_harness.perception.geometry_workbench import triangulate
from embodied_cap_harness.world.world_types import Observation
from embodied_cap_harness.world.world_model import WorldService
from embodied_cap_harness.runtime.workbench import Workbench
from embodied_cap_harness.planning.episode_plan import EpisodePlan,Subgoal
from embodied_cap_harness.runtime.stage_contract import binding_contract,current_binding


class ContextTests(unittest.TestCase):
    def test_fresh_camera_read_forwards_before_refresh_without_actuation(self):
        from embodied_cap_harness.backends.robocasa import RoboCasaBackend
        calls=[]
        env=SimpleNamespace(sim=SimpleNamespace(forward=lambda:calls.append('forward')),
            _get_observations=lambda **kw:calls.append(kw) or {'rgb':'fresh'})
        self.assertEqual(RoboCasaBackend(env).observe(fresh=True),{'rgb':'fresh'})
        self.assertEqual(calls,['forward',{'force_update':True}])
    def test_real_motion_and_observe_receipts_keep_evidence(self):
        for operation in ('move_arm','observe'):
            row=dict(id=4,kind='ActionRecord',observation_ids=['new'],payload=dict(operation=operation,
                arguments={'delta':[.01,0,0]},before=['old'],after=['new'],
                result=dict(ok=False,partial_execution=True,state='FAILED',reason='blocked',
                    final_state={'eef_position':[1,2,3]},eef_position=[1,2,3],checks={'dense':list(range(20000))})))
            out=record_summary([row])[0]
            self.assertEqual(out['payload']['arguments'],row['payload']['arguments'])
            self.assertEqual(out['payload']['before'],['old'])
            self.assertFalse(out['payload']['result']['ok'])
            self.assertTrue(out['payload']['result']['partial_execution'])
            self.assertEqual(out['payload']['measured_final_state']['eef_position'],[1,2,3])
            self.assertLess(len(json.dumps(out)),1200)
            self.assertIn('checks',row['payload']['result'])

    def test_missing_values_are_not_success(self):
        out=record_summary([dict(id=1,kind='ActionRecord',payload={'operation':'observe'})])[0]
        self.assertIn('ok',out['payload']['missing_fields'])
        self.assertNotIn('ok',out['payload']['result'])

    def test_recursive_lists_are_bounded_with_query_link(self):
        row=dict(id=1,kind='Measurement',payload={'quality':{'nested':[{'a':list(range(2000))}]*1000}})
        out=record_summary([row])[0]
        self.assertLess(len(json.dumps(out)),12000)
        self.assertEqual(out['full_record_query']['record_id'],1)

    def test_projection_pins_mask_and_all_current_cameras_without_old_snapshots(self):
        def image(label):return dict(type='image_url',image_url={'url':label})
        archive=[{'role':'system','content':'rules'},{'role':'user','content':'task'}]
        old=dict(role='user',content=[dict(type='text',text='{"task":"old"}'),image('old-camera')])
        archive.extend([old,dict(role='assistant',content='segment code'),dict(role='user',content=[
            dict(type='text',text=json.dumps({'displayed_region_ids':['region-exact']})),image('mask-exact')]),
            dict(role='user',content=[dict(type='text',text='{"task":"current"}'),image('left'),image('right'),image('wrist')])])
        out,trace=project_messages(archive)
        urls=[p['image_url']['url'] for m in out if isinstance(m.get('content'),list) for p in m['content'] if p.get('type')=='image_url']
        self.assertNotIn('old-camera',urls)
        self.assertIn('mask-exact',urls)
        self.assertTrue(set(('left','right','wrist'))<=set(urls))
        self.assertEqual(trace['visible_region_ids'],['region-exact'])

    def test_pinned_visual_feedback_does_not_pin_unbounded_stdout(self):
        feedback={'ok':True,'stdout':'dense numeric output '*900,'displayed_region_ids':['r'],
                  'diagnostic':{'failure_code':'outside_mask'},'remaining_requirements':['binding missing']}
        archive=[dict(role='system',content='rules'),dict(role='user',content='task'),
            dict(role='user',content=[dict(type='text',text=json.dumps(feedback)),
                dict(type='image_url',image_url={'url':'mask'})]),
            dict(role='user',content=[dict(type='text',text='{"task":"current"}')])]
        projected,trace=project_messages(archive)
        result=json.loads(projected[2]['content'][0]['text'])
        self.assertLess(len(result['stdout']),1700)
        self.assertEqual(result['diagnostic'],feedback['diagnostic'])
        self.assertEqual(result['remaining_requirements'],feedback['remaining_requirements'])
        self.assertEqual(trace['visible_region_ids'],['r'])
        self.assertEqual(feedback['stdout'],'dense numeric output '*900)

    def test_budget_fallback_omits_alternatives_but_keeps_selected_mask_and_parent(self):
        def img(url):return dict(type='image_url',image_url={'url':url})
        archive=[dict(role='system',content='s'*40000),dict(role='user',content='task'),
            dict(role='user',content=[dict(type='text',text=json.dumps({'ok':True,'displayed_region_ids':['r']})),
                img('selected-mask'),img('parent-context'),
                dict(type='text',text=json.dumps({'image_evidence_kind':'candidate_gallery'})),img('alternatives')]),
            dict(role='user',content=[dict(type='text',text='{"task":"current"}'),img('current-camera')])]
        projected,trace=project_messages(archive)
        urls=[p['image_url']['url'] for m in projected if isinstance(m['content'],list) for p in m['content'] if p['type']=='image_url']
        self.assertEqual(set(urls),{'selected-mask','parent-context','current-camera'})
        self.assertEqual(trace['optional_candidate_galleries_omitted'],1)
        self.assertEqual(trace['visible_region_ids'],['r'])
        self.assertLess(trace['estimated_tokens'],30000)
        self.assertEqual(archive[2]['content'][-1]['image_url']['url'],'alternatives')

    def test_latest_code_precedes_its_pinned_execution_feedback_on_actual_projection(self):
        archive=[dict(role='system',content='rules'),dict(role='user',content='task'),
            dict(role='user',content=[dict(type='text',text='{"task":"old"}')]),
            dict(role='assistant',content='executed crop code'),
            dict(role='user',content=[dict(type='text',text='{"ok":true,"stdout":"crop executed"}'),
                dict(type='image_url',image_url={'url':'crop-result'})]),
            dict(role='user',content=[dict(type='text',text='{"task":"current"}')])]
        projected,trace=project_messages(archive)
        code=next(i for i,m in enumerate(projected) if m['content']=='executed crop code')
        feedback=next(i for i,m in enumerate(projected) if isinstance(m['content'],list) and 'crop executed' in m['content'][0].get('text',''))
        self.assertLess(code,feedback)
        self.assertEqual(projected[-1]['content'][0]['text'],'{"task":"current"}')

    def test_latest_review_defines_active_set_and_comparisons_keep_both_masks(self):
        def review(ids):return dict(role='user',content=[dict(type='text',text=json.dumps({'displayed_region_ids':ids}))]+[
            dict(type='image_url',image_url={'url':uid}) for uid in ids])
        a=[dict(role='system',content='rules'),dict(role='user',content='task'),review(['old']),
            dict(role='assistant',content='display both'),review(['new-a','new-b']),
            dict(role='user',content=[dict(type='text',text='{"task":"current"}')])]
        out,trace=project_messages(a)
        self.assertEqual(trace['visible_region_ids'],['new-a','new-b'])
        self.assertEqual(trace['inactive_region_ids'],['old'])
        self.assertNotIn('old',[p['image_url']['url'] for m in out if isinstance(m['content'],list)
            for p in m['content'] if p['type']=='image_url'])

    def test_budget_fallback_preserves_latest_nonvisual_failure_and_semantic_counterevidence(self):
        def img(url):return dict(type='image_url',image_url={'url':url})
        hypotheses=[dict(id=i,payload={'description':'d'*1500,'counterevidence':['not yet identified'],
            'uncertainties':['part unknown']}) for i in range(6)]
        context={'task':'current','target_hypotheses':hypotheses}
        archive=[dict(role='system',content='s'*36000),dict(role='user',content='task'),
            dict(role='user',content=[dict(type='text',text='{"ok":true,"displayed_region_ids":["r"]}'),img('mask'),img('parent')]),
            dict(role='assistant',content='failed code'),
            dict(role='user',content=[dict(type='text',text=json.dumps({'ok':False,'diagnostic':{'failure_code':'outside_mask'},'error':'point unsupported'}))]),
            dict(role='user',content=[dict(type='text',text=json.dumps(context)),img('camera')])]
        result,trace=project_messages(archive)
        text=json.dumps(result)
        self.assertIn('outside_mask',text)
        self.assertIn('point unsupported',text)
        latest=json.loads(result[-1]['content'][0]['text'])
        self.assertEqual(latest['target_hypotheses'][0]['payload']['counterevidence'],['not yet identified'])
        self.assertEqual(latest['target_hypotheses'][0]['payload']['uncertainties'],['part unknown'])
        self.assertLess(trace['estimated_tokens'],30000)
        self.assertEqual(len(hypotheses[0]['payload']['description']),1500)

    def test_projection_preserves_multi_turn_text_dialogue_while_pruning_old_images(self):
        def img(url):return dict(type='image_url',image_url={'url':url})
        archive=[dict(role='system',content='rules'),dict(role='user',content='task')]
        for turn in range(1,6):
            archive.append(dict(role='user',content=[dict(type='text',text=json.dumps({'task':f't{turn}'})),img(f'cam-{turn}')]))
            archive.append(dict(role='assistant',content=json.dumps({'code':f'step_{turn}=True','summary':f'turn {turn}'})))
            archive.append(dict(role='user',content=[dict(type='text',text=json.dumps({'ok':True,'stdout':f'ran {turn}','displayed_region_ids':[f'r{turn}']})),img(f'mask-{turn}')]))
        archive.append(dict(role='user',content=[dict(type='text',text=json.dumps({'task':'current'})),img('cam-cur')]))
        projected,trace=project_messages(archive)
        assistant_texts=[m['content'] for m in projected if m.get('role')=='assistant']
        self.assertEqual(len(assistant_texts),5)
        for turn in range(1,6):
            self.assertIn(f'step_{turn}=True',assistant_texts[turn-1])
        urls=[p['image_url']['url'] for m in projected if isinstance(m.get('content'),list) for p in m['content'] if p.get('type')=='image_url']
        self.assertEqual(set(urls),{'mask-5','cam-cur'})
        self.assertLess(trace['estimated_tokens'],30000)


class RetryTests(unittest.TestCase):
    def test_transport_classification_separates_dns_connection_and_read(self):
        from embodied_cap_harness.runtime.model_client import transport_failure
        self.assertEqual(transport_failure(requests.ConnectionError('NameResolutionError: getaddrinfo failed')),'dns_failure')
        self.assertEqual(transport_failure(requests.ConnectionError('connection reset')),'connection_error')
        self.assertEqual(transport_failure(requests.ConnectTimeout('deadline')),'connect_timeout')
        self.assertEqual(transport_failure(requests.ReadTimeout('deadline')),'read_timeout')
    def response(self,status=200):
        r=requests.Response();r.status_code=status;r._content=b'{"choices":[{"message":{"content":"code"}}],"usage":{"prompt_tokens":2}}';return r
    def test_first_success_and_transient_recovery(self):
        for sequence in ([self.response()],[requests.ConnectionError('temporary'),self.response()],[self.response(429),self.response()]):
            attempts=[];queue=list(sequence)
            def post(*a,**kw):
                result=queue.pop(0)
                if isinstance(result,Exception):raise result
                return result
            self.assertEqual(complete('url','synthetic',{},attempts,post=post,sleep=lambda _:None)['usage']['prompt_tokens'],2)
            self.assertEqual(len(attempts),len(sequence))
    def test_bounded_exhaustion_and_non_retryable_http(self):
        attempts=[]
        def broken(*a,**kw):raise requests.ReadTimeout('uncertain inference cost')
        with self.assertRaises(requests.ReadTimeout):complete('url','synthetic',{},attempts,post=broken,sleep=lambda _:None)
        self.assertEqual(len(attempts),4)
        self.assertTrue(all(a['cost']=='unknown_until_usage' for a in attempts))
        attempts=[]
        with self.assertRaises(requests.HTTPError):complete('url','synthetic',{},attempts,post=lambda *a,**kw:self.response(401),sleep=lambda _:None)
        self.assertEqual(len(attempts),1)
    def test_cancel_during_backoff_stops_without_new_request(self):
        calls=[];checks=[0]
        def check():
            checks[0]+=1
            if checks[0]>2:raise RuntimeError('cancelled')
        def post(*a,**kw):calls.append(1);raise requests.ConnectionError('temporary')
        with self.assertRaisesRegex(RuntimeError,'cancelled'):
            complete('url','synthetic',{},[],post=post,sleep=lambda _:None,checkpoint=check)
        self.assertEqual(len(calls),1)


class GeometryRecoveryTests(unittest.TestCase):
    def frame(self):
        p=np.eye(4);p[0,0]=p[1,1]=500;p[0,2]=p[1,2]=12
        return Observation('a','head',0,0.,np.ones((24,24)),p,np.zeros((24,24),bool),np.zeros((24,24),bool),np.zeros((24,24,3),np.uint8))
    def test_all_projection_failure_categories_and_flags(self):
        f=self.frame();mask=np.ones((24,24),bool)
        self.assertEqual(diagnose(f,mask,[2,0,1])['failure_code'],'outside_image')
        mask[12,12]=False;self.assertEqual(diagnose(f,mask,[0,0,1])['failure_code'],'outside_mask')
        mask[12,12]=True;robot=f.self_mask.copy();robot[12,12]=True;f=replace(f,self_mask=robot)
        self.assertEqual(diagnose(f,mask,[0,0,1])['failure_code'],'robot_self_mask')
        robot=f.self_mask.copy();robot[12,12]=False;uncertain=f.uncertain_mask.copy();uncertain[12,12]=True;f=replace(f,self_mask=robot,uncertain_mask=uncertain)
        self.assertEqual(diagnose(f,mask,[0,0,1])['failure_code'],'uncertain_boundary')
    def test_failed_binding_is_cached_but_changed_supported_point_can_bind(self):
        f=self.frame();world=WorldService();world.ingest([f]);mask=np.zeros((24,24),bool);mask[10:15,10:15]=True;mask[12,12]=False
        with tempfile.TemporaryDirectory() as root:
            b=Workbench(SimpleNamespace(world=world),root);b.regions['r']=(f,mask);b.presented_regions.add('r')
            world.episode_records.append('Measurement',dict(method='sam3_box',region_id='r'),['a'])
            hyp=world.episode_records.append('ObjectHypothesis',{'name':'part'},['a'])
            kw=dict(region_id='r',hypothesis_id=hyp['id'],position=[0,0,1],review=dict(verdict='accepted',evidence='viewed',object_matches_task=True,part_belongs_to_object=True,mask_matches_part=True))
            with self.assertRaises(EvidenceDiagnostic):b.call('perception','bind_target',**kw)
            with self.assertRaises(EvidenceDiagnostic) as repeated:b.call('perception','bind_target',**kw)
            self.assertTrue(repeated.exception.diagnostic['repeat_rejected'])
            self.assertFalse(world.target_measurements)
            kw['position']=[.002,0,1]
            self.assertEqual(b.call('perception','bind_target',**kw)['status'],'localized')
    def test_known_robot_pixel_is_not_a_visible_triangulation_correspondence(self):
        a=self.frame();p=a.world_to_pixel.copy();p[0,3]=-5
        b=Observation('b','other',0,0.,np.ones((24,24)),p,np.zeros((24,24),bool),np.zeros((24,24),bool))
        robot=b.self_mask.copy();robot[12,7]=True;b=replace(b,self_mask=robot)
        r=triangulate([a,b],[[12,12],[7,12]])
        self.assertTrue(r['quality']['consistent'])
        self.assertFalse(r['quality']['visible_correspondences_supported'])

    def test_fractional_last_pixel_correspondence_does_not_index_outside_sensor(self):
        a=self.frame();p=a.world_to_pixel.copy();p[0,3]=-5
        b=replace(a,observation_id='b',world_to_pixel=p)
        r=triangulate([a,b],[[23.8,23.8],[18.8,23.8]])
        self.assertTrue(r['quality']['consistent'])
        self.assertTrue(r['quality']['visible_correspondences_supported'])


class StageRoleTests(unittest.TestCase):
    def test_unrelated_role_and_revised_parent_cannot_authorize_old_binding(self):
        world=WorldService();records=world.episode_records
        h=records.append('ObjectHypothesis',{'object':'appliance','part':'handle'})
        plan=EpisodePlan(on_change=lambda p:records.append('PlanRecord',p))
        cond=lambda c:dict(verdict='unknown',reason='pending',evidence=[])
        plan.add('pull',Subgoal('locate handle',cond,{}, {'seek':None},'seek',cond,lambda c,e:'needs_planning'))
        plan.bind_roles('pull',dict(object='appliance',part='handle',interaction='pull',purpose='open door',hypothesis_id=h['id']),'visible handle belongs to parent')
        contract=binding_contract(records,'pull',h,'handle')
        binding={'payload':contract}
        self.assertTrue(current_binding(records,binding,'pull'))
        with self.assertRaises(ValueError):binding_contract(records,'pull',h,'door glass')
        self.assertFalse(current_binding(records,binding,'other'))
        plan.bind_roles('pull',dict(object='another',part='handle',interaction='pull',purpose='open',hypothesis_id=h['id']),'parent contradicted')
        self.assertFalse(current_binding(records,binding,'pull'))
