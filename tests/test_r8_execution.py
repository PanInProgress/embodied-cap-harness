import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from embodied_cap_harness.runtime.coding_session import CodingSession
from embodied_cap_harness.runtime.context_projection import project_messages
from embodied_cap_harness.runtime.workbench import Workbench
from embodied_cap_harness.world.world_model import WorldService
from embodied_cap_harness.world.world_types import Observation


class R8ExecutionTests(unittest.TestCase):
    def test_real_resolution_mask_derivation_passes_existing_http_request_limit(self):
        with tempfile.TemporaryDirectory() as root:
            w=WorldService();shape=(480,640)
            f=Observation('full','head',0,0.,np.full(shape,np.nan),np.eye(4),
                np.zeros(shape,bool),np.zeros(shape,bool),np.zeros((*shape,3),np.uint8))
            w.ingest([f]);b=Workbench(SimpleNamespace(world=w),root)
            b.regions['r']=(f,np.ones(shape,bool))
            w.episode_records.append('Measurement',{'method':'sam3_box','region_id':'r'},['full'])
            session=CodingSession(b.handle)
            try:
                result=session.execute("r=perception.region(region_id='r'); m=r['mask'].copy(); m[240:]=False; d=perception.derive_region(source_region_id='r',mask=m,derivation_method='observed half test',reason='transport validation',purpose='coarse localization',claimed_extent='partial_visible_part'); q=perception.region(region_id=d['region_id']); print(q['mask'].shape, q['mask'].sum(), r['mask'].sum())")
                self.assertTrue(result['ok'],result.get('error'));self.assertIn('153600 307200',result['stdout'])
                self.assertEqual(w.episode_records.query('Measurement')[-1]['payload']['retained_fraction'],.5)
            finally:session.close()

    def test_mask_wire_rejects_wrong_dimensions_corrupt_data_and_integer_masks(self):
        from embodied_cap_harness.runtime.mask_wire import pack_mask,unpack_mask
        sample=(np.indices((9,13)).sum(axis=0)%3==0)
        wire=pack_mask(sample);np.testing.assert_array_equal(unpack_mask(wire,sample.shape),sample)
        with self.assertRaises(ValueError):unpack_mask(wire,(13,9))
        with self.assertRaises(ValueError):unpack_mask(dict(wire,data='!'+wire['data'][1:]),sample.shape)
        with self.assertRaises(ValueError):pack_mask(np.ones((9,13),int))
        self.assertLess(len(json.dumps(pack_mask(np.ones((480,640),bool)))),100_000)

    def test_pixel_conversion_returns_metadata_and_explicit_box_works_over_http(self):
        with tempfile.TemporaryDirectory() as root:
            w,b=self.setup_workbench(root);session=CodingSession(b.handle)
            try:
                result=session.execute("coords=perception.to_pixels(observation_id='now',box=[0,0,999,999],coordinate_space='normalized_999'); crop=perception.crop(observation_id='now',box=coords['box'],coordinate_space='original_pixels'); print(isinstance(coords,dict),crop['original_size'])")
                self.assertTrue(result['ok'],result.get('error'));self.assertIn('True [8, 8]',result['stdout'])
            finally:session.close()

    def test_sam_box_uses_instance_predictor_with_original_pixel_coordinates(self):
        from embodied_cap_harness.workers.sam3_box_infer import predict_boxes
        calls=[];state={'frame':'unmodified'}
        def predict(actual_state,**kwargs):
            calls.append((actual_state,kwargs))
            masks=np.zeros((3,48,64),bool);masks[:,20:30,10:40]=True
            return masks,np.array([.8,.9,.7]),None
        processor=SimpleNamespace(model=SimpleNamespace(predict_inst=predict))
        masks,indices,scores=predict_boxes(processor,state,[{'label':'not a semantic prompt',
            'xyxy_pixels':[10,20,40,30]}],64,48)
        self.assertIs(calls[0][0],state)
        np.testing.assert_array_equal(calls[0][1]['box'],[10,20,40,30])
        self.assertTrue(calls[0][1]['multimask_output']);self.assertEqual(indices,[0,0,0])
        self.assertEqual(len(scores),3);self.assertEqual(int(masks[0].sum()),300)

    def test_invalid_filters_and_id_types_are_explicit_and_do_not_mutate_records(self):
        with tempfile.TemporaryDirectory() as root:
            w,b=self.setup_workbench(root);session=CodingSession(b.handle)
            try:
                for code,expected in [
                    ("world.query(kind='Measurement',record_id={'id':0})",'invalid_record_id_type'),
                    ("world.query(kind='Observation',record_id=0)",'invalid_record_id_type'),
                    ("world.query(kind='Measurement',label='ignored?')",'unsupported_query_filter'),
                    ("world.reject(record_id=-1,reason='must not reject last record')",'record_not_found')]:
                    result=session.execute(code)
                    self.assertEqual(result['diagnostic']['failure_code'],expected,result)
                self.assertTrue(w.episode_records.query('Measurement')[0]['valid'])
                self.assertTrue(session.execute("print(len(world.query(kind='Measurement',record_id=0)))")['ok'])
            finally:session.close()

    def test_state_and_condition_diagnostics_recover_in_same_session(self):
        with tempfile.TemporaryDirectory() as root:
            w,b=self.setup_workbench(root);session=CodingSession(b.handle)
            try:
                setup="unknown=lambda c:{'verdict':'unknown','reason':'pending','evidence':[]}; plan.add('x',Subgoal(goal='inspect',precondition=unknown,roles={},states={'seek':None},initial='seek',verify=lambda c:{'verdict':'unknown','evidence':[]},recovery=lambda c,e:'needs_planning'))"
                self.assertTrue(session.execute(setup)['ok'])
                for code,expected in [("plan.implement('x','absent',unknown,'try')",'unknown_state'),
                    ("plan.tick('missing',{})",'unknown_subgoal'),
                    ("plan.tick('x',{})",'invalid_condition_evidence')]:
                    result=session.execute(code)
                    self.assertEqual(result['diagnostic']['failure_code'],expected,result)
                self.assertTrue(session.execute("plan.revise('x',Subgoal(goal='inspect',precondition=unknown,roles={},states={'seek':None},initial='seek',verify=unknown,recovery=lambda c,e:'needs_planning'),'repair invalid condition'); print(plan.tick('x',{}))")['ok'])
                self.assertNotEqual(session.execute("print(plan.snapshot()['records']['x']['status'])")['stdout'].strip(),'completed')
            finally:session.close()

    def test_retry_usage_pairs_with_request_and_unknown_attempt_cost_remains_unknown(self):
        import requests
        from embodied_cap_harness.runtime.model_client import complete
        attempts=[];calls=[]
        def post(*args,**kwargs):
            calls.append(1)
            if len(calls)==1:raise requests.ReadTimeout('uncertain')
            return SimpleNamespace(status_code=200,raise_for_status=lambda:None,
                json=lambda:{'usage':{'prompt_tokens':10,'completion_tokens':2}})
        complete('test','synthetic',{},attempts,post=post,sleep=lambda _:None,checkpoint=lambda:None,
            request_id='test-request',purpose='coding_agent')
        self.assertEqual([a['request_id'] for a in attempts],['test-request']*2)
        self.assertEqual(attempts[0]['cost'],'unknown_until_usage')
        self.assertEqual(attempts[1]['cost'],'known_from_usage')

    def test_unqualified_binding_is_rejected_before_publication(self):
        from embodied_cap_harness.runtime.sdk_contract import ContractDiagnostic
        with tempfile.TemporaryDirectory() as root:
            w=WorldService();projection=np.eye(4)
            projection[0,0]=projection[1,1]=10
            projection[0,2]=projection[1,2]=12
            depth=1.+.15*(np.indices((24,24)).sum(axis=0)%2)
            f=Observation('noisy','head',0,0.,depth,projection,np.zeros((24,24),bool),
                np.zeros((24,24),bool),np.zeros((24,24,3),np.uint8))
            w.ingest([f]);b=Workbench(SimpleNamespace(world=w),root)
            b.regions['r']=(f,np.ones((24,24),bool));b.presented_regions.add('r')
            w.episode_records.append('Measurement',{'method':'sam3_box','region_id':'r'},['noisy'])
            h=w.episode_records.append('ObjectHypothesis',{'name':'part'},['noisy'])
            kw=dict(region_id='r',hypothesis_id=h['id'],position=[0,0,1],review=dict(
                verdict='accepted',evidence='viewed',object_matches_task=True,
                part_belongs_to_object=True,mask_matches_part=True))
            with self.assertRaises(ContractDiagnostic) as caught:b.call('perception','bind_target',**kw)
            self.assertEqual(caught.exception.diagnostic['status'],'geometry_insufficient')
            self.assertGreater(caught.exception.diagnostic['uncertainty_m'],.02)
            self.assertFalse(w.target_measurements);self.assertEqual(w._next_measurement,0)
            self.assertFalse([r for r in w.episode_records.query('Measurement')
                if r['payload'].get('method')=='reviewed_target_binding'])
            self.assertEqual(w.episode_records.query('Measurement')[-1]['payload']['method'],'binding_rejection')

    def test_surface_neighbor_cannot_override_current_ray_conflict(self):
        from embodied_cap_harness.runtime.sdk_contract import ContractDiagnostic
        with tempfile.TemporaryDirectory() as root:
            w=WorldService();p=np.eye(4);p[0,0]=p[1,1]=500;p[0,2]=p[1,2]=12
            depth=np.full((24,24),1.02);depth[12,12]=1.
            f=Observation('headnow','head',0,0.,depth,p,np.zeros((24,24),bool),
                np.zeros((24,24),bool),np.zeros((24,24,3),np.uint8))
            w.ingest([f])
            b=Workbench(SimpleNamespace(world=w),root);mask=np.zeros((24,24),bool);mask[10:15,10:15]=True
            b.regions['r']=(f,mask);b.presented_regions.add('r')
            w.episode_records.append('Measurement',{'method':'sam3_box','region_id':'r'},['headnow'])
            h=w.episode_records.append('ObjectHypothesis',{'name':'part'},['headnow'])
            with self.assertRaises(ContractDiagnostic) as caught:
                b.call('perception','bind_target',region_id='r',hypothesis_id=h['id'],position=[0,0,1.02],
                    review=dict(verdict='accepted',evidence='viewed',object_matches_task=True,
                        part_belongs_to_object=True,mask_matches_part=True))
            self.assertEqual(caught.exception.diagnostic['status'],'stale_evidence')
            self.assertFalse(w.target_measurements)
            self.assertFalse([r for r in w.episode_records.query('Measurement')
                if r['payload'].get('method')=='reviewed_target_binding'])

    def test_identical_crop_feedback_preserves_access_and_distinguishes_new_parameters(self):
        with tempfile.TemporaryDirectory() as root:
            w,b=self.setup_workbench(root)
            one=b.call('perception','crop',observation_id='now',box=[0,0,4,4])
            two=b.call('perception','crop',observation_id='now',box=[0,0,4,4])
            other=b.call('perception','crop',observation_id='now',box=[0,0,4,4],scale=2)
            self.assertFalse(one['repeated_identical_crop']);self.assertEqual(two['query_count'],2)
            self.assertEqual(one['data'],two['data']);self.assertFalse(two['new_physical_observation'])
            self.assertFalse(other['repeated_identical_crop']);self.assertFalse(other['new_physical_observation'])

    def setup_workbench(self,root):
        w=WorldService()
        for uid,step in [('old',0),('now',1)]:
            w.ingest([Observation(uid,'head',step,float(step),np.ones((8,8)),np.eye(4),
                np.zeros((8,8),bool),np.zeros((8,8),bool),np.zeros((8,8,3),np.uint8))])
        b=Workbench(SimpleNamespace(world=w),root)
        b.regions['r']=(b.frame('now'),np.ones((8,8),bool))
        w.episode_records.append('Measurement',dict(method='sam3_box',region_id='r',box=[0,0,8,8],candidate_index=0),['now'])
        return w,b

    def test_real_sdk_shapes_and_observation_id_filter(self):
        with tempfile.TemporaryDirectory() as root:
            w,b=self.setup_workbench(root);session=CodingSession(b.handle)
            try:
                result=session.execute("h=world.append(kind='ObjectHypothesis',payload={'name':'part'},observation_ids=['now']); rows=world.query(kind='ObjectHypothesis',record_id=h['id']); one=world.get_hypothesis(name='part'); print(type(rows).__name__, one['id']==h['id'], world.get_hypothesis(name='absent') is None); print(len(world.query(kind='Observation',record_id='now')))")
                self.assertTrue(result['ok'],result.get('error'));self.assertIn('RecordList True True',result['stdout']);self.assertTrue(result['stdout'].rstrip().endswith('1'))
                bad=session.execute("print(rows['payload'])")
                self.assertEqual(bad['diagnostic']['failure_code'],'record_list_indexed_as_record')
                self.assertTrue(session.execute("print(one['payload']['name'])")['ok'])
            finally:session.close()

    def test_source_conflict_survives_http_with_actual_and_expected_ids(self):
        with tempfile.TemporaryDirectory() as root:
            w,b=self.setup_workbench(root);b.presented_regions.add('r')
            h=w.episode_records.append('ObjectHypothesis',{'name':'part','object':'fixture','part':'handle'},['old'])
            session=CodingSession(b.handle)
            try:
                bad=session.execute(f"perception.bind_target(region_id='r',hypothesis_id={h['id']},position=[2,2,1],review={{}})")
                self.assertEqual(bad['diagnostic']['failure_code'],'hypothesis_source_mismatch')
                self.assertEqual(bad['diagnostic']['region_observation_id'],'now')
                self.assertEqual(bad['diagnostic']['hypothesis_observation_ids'],['old'])
                self.assertFalse(w.target_measurements)
                good=session.execute(f"h=world.append(kind='ObjectHypothesis',payload={{'name':'part','object':'fixture','part':'handle','uncertainties':['identity needs review']}},observation_ids=['now'],supersedes={h['id']}); print(h['observation_ids'])")
                self.assertTrue(good['ok']);self.assertFalse(w.episode_records.query('ObjectHypothesis')[0]['valid'])
                self.assertFalse(w.target_measurements) # New provenance alone never certifies identity.
            finally:session.close()

    def test_derived_mask_readonly_source_lineage_and_display_requirement(self):
        with tempfile.TemporaryDirectory() as root:
            w,b=self.setup_workbench(root);session=CodingSession(b.handle)
            try:
                result=session.execute("r=perception.region(region_id='r'); m=r['mask'].copy(); m[4:]=False; d=perception.derive_region(source_region_id='r',mask=m,derivation_method='observed component filtering',parameters={'rows':4},reason='test computed subset',purpose='coarse localization',claimed_extent='partial_visible_part'); print(perception.region(region_id='r')['mask'].sum(),perception.region(region_id=d['region_id'])['mask'].sum()); display(d)")
                self.assertTrue(result['ok'],result.get('error'));self.assertIn('64 32',result['stdout'])
                row=w.episode_records.query('Measurement')[-1]
                self.assertEqual(row['payload']['parent_region_id'],'r');self.assertEqual(row['payload']['retained_fraction'],.5)
                self.assertTrue((Path(root)/row['payload']['region_id']/'masks.npz').exists())
                readonly=session.execute("r['mask'][0,0]=False")
                self.assertFalse(readonly['ok'])
                h=w.episode_records.append('ObjectHypothesis',{'name':'part'},['now'])
                with self.assertRaisesRegex(ValueError,'display'):
                    b.call('perception','bind_target',region_id=row['payload']['region_id'],hypothesis_id=h['id'],position=[2,2,1],review={})
            finally:session.close()

    def test_partial_plan_submission_and_structured_recovery(self):
        with tempfile.TemporaryDirectory() as root:
            w,b=self.setup_workbench(root);session=CodingSession(b.handle)
            try:
                code="cond=lambda c:{'verdict':'unknown','reason':'pending','evidence':[]}; plan.add('x',Subgoal(goal='inspect',precondition=cond,roles={},states={'seek':None},initial='seek',verify=cond,recovery=lambda c,e:'needs_planning')); plan.implement('x','seek',cond,'implement'); plan.implement('x','seek',cond,'duplicate')"
                bad=session.execute(code)
                self.assertEqual(bad['diagnostic']['failure_code'],'state_already_implemented')
                self.assertEqual(bad['failure_phase'],'execute')
                self.assertTrue(w.episode_records.query('PlanRecord'))
                good=session.execute("print(plan.snapshot()['definitions']['x']['states'])")
                self.assertTrue(good['ok']);self.assertIn('seek',good['stdout'])
                count=len(w.episode_records.rows)
                syntax=session.execute("world.append(kind='SearchRecord',payload={}); broken = '")
                self.assertEqual(syntax['failure_phase'],'compile');self.assertEqual(len(w.episode_records.rows),count)
            finally:session.close()

    def test_derived_records_cannot_be_forged_and_parent_rejection_propagates(self):
        with tempfile.TemporaryDirectory() as root:
            w,b=self.setup_workbench(root)
            with self.assertRaisesRegex(ValueError,'runtime-authored'):
                b.call('world','append',kind='Measurement',payload={'method':'derived_region','region_id':'fake'})
            result=b.call('perception','derive_region',source_region_id='r',mask=np.ones((8,8),bool),
                derivation_method='unchanged source for lineage test',reason='trace test',purpose='coarse localization',claimed_extent='visible_part')
            parent=b.region_record('r')['id'];b.call('world','reject',record_id=parent,reason='candidate not the required part')
            self.assertFalse(b.region_record(result['region_id'])['valid'])

    def test_long_functions_persist_and_have_actual_version_references(self):
        session=CodingSession(lambda *a:{})
        try:
            code='def helper(x):\n'+''.join('    # long analysis line\n' for _ in range(200))+'    return x+7\n'
            first=session.execute(code,cell_id=1)
            self.assertTrue(first['ok'])
            for n in range(2,13):result=session.execute('v=helper(5)',cell_id=n)
            self.assertEqual(result['python_state']['helper']['source_query']['round_number'],1)
            self.assertIn('12',session.execute('print(v)')['stdout'])
            archive=[dict(role='system',content='s'*50000),dict(role='user',content='task')]
            for n in range(1,13):
                archive.extend([dict(role='user',content=[dict(type='text',text=json.dumps({'task':'x'}))]),
                    dict(role='assistant',content=json.dumps({'code':code if n==1 else 'v=helper(5)','summary':'step'})),
                    dict(role='user',content=[dict(type='text',text=json.dumps(dict(ok=True,python_state=result['python_state'])) )])])
            archive.append(dict(role='user',content=[dict(type='text',text='{"task":"current"}')]))
            projected,trace=project_messages(archive)
            self.assertEqual(trace['assistant_cells_preserved'],12)
            assistants=[json.loads(m['content']) for m in projected if m['role']=='assistant']
            self.assertEqual(assistants[0]['code'],code)
            for item in assistants:
                if 'source_query' in item:self.assertIn('round_number',item['source_query'])
        finally:session.close()
