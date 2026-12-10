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
