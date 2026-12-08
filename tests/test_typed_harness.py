import unittest,time,threading,tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from embodied_cap_harness.world.world_model import WorldService
from embodied_cap_harness.world.world_types import Observation
from embodied_cap_harness.perception.target_measurements import measure_mask,resolve_measurement,promote_measurement
from embodied_cap_harness.runtime.target_requests import TargetRequests
from embodied_cap_harness.planning.task_graph import TaskGraph

def frame(step=0,depth=1.):
    z=np.full((24,24),depth);mask=np.zeros_like(z,bool)
    projection=np.eye(4);projection[0,0]=projection[1,1]=100.
    return Observation('ob-'+str(step),'camera',step,step*.05,z,projection,mask,mask)

class TypedHarnessTests(unittest.TestCase):
    def test_policy_instruction_guard_survives_trace_optimization(self):
        from embodied_cap_harness.runtime.python_policy import execute,public_record
        api=SimpleNamespace(ctx=SimpleNamespace(motion_events=[]))
        outcome = execute('def run(api):\n    while True:\n        pass',api)
        self.assertEqual(outcome['reason_code'], 'policy_budget_exhausted')
        self.assertEqual(outcome['status'], 'replan')
        self.assertEqual(public_record({'status':'not_found'}).reason,'not_found')
    def test_lookup_boolean_semantics(self):
        from embodied_cap_harness.runtime.python_policy import public_record
        self.assertFalse(public_record({'status':'not_found','reason':'no_valid_record'}))
        self.assertFalse(public_record({'status':'backend_error','reason':'timeout'}))
        self.assertTrue(public_record({'status':'localized','target_ref':'target-1'}))
    def test_async_api_returns_measurement_without_part_binding(self):
        from embodied_cap_harness.runtime.harness import HarnessApi
        world=WorldService();f=frame();world.ingest([f])
        api=object.__new__(HarnessApi);api.world=world;api.target_budget=2
        api._budgeted_requests=set();api._logged_requests=set();api.search_history=[]
        receipts=[];api.record=receipts.append
        mask=np.zeros((24,24),bool);mask[7:15,7:15]=True
        def worker(query,view,parent):
            measurement=measure_mask(world,view,mask,query)
            return dict(status='localized',target_ref=measurement['target_ref'],measurement=measurement)
        api.target_requests=TargetRequests(worker)
        try:
            request=api.request_target('handle',f.observation_id)
            self.assertEqual(api.request_target('handle',f.observation_id).request_id,request.request_id)
            self.assertEqual(api.target_budget,1)
            result=api.wait_target(request,2)
            self.assertTrue(result.ok);self.assertIsNone(result.part_id)
            self.assertTrue(receipts);self.assertEqual(receipts[-1]['state'],'holds')
        finally:api.target_requests.close();world.close()

    def test_recovery_condition_must_match_verifier(self):
        graph=TaskGraph()
        graph.nodes={'recover':dict(id='recover',type='recover',goal='Check path',depends_on=[],inputs={},outputs=['target_ref'],acceptance=dict(kind='recovery_resolved',condition='approach_path'))}
        trace=[dict(node_id='v',op='verify_recovery',args={'condition':'target_evidence'},state='holds',result={'target_ref':'target-1'})]
        self.assertFalse(graph.record('recover',dict(status='done',reason='test'),trace,1)['verified'])
        trace[0]['args']['condition']='approach_path'
        self.assertTrue(graph.record('recover',dict(status='done',reason='test'),trace,2)['verified'])

    def test_capability_separation_and_required_success_status(self):
        from embodied_cap_harness.runtime.python_policy import PolicyAPI,CapabilityUnavailable,validate
        with self.assertRaises(CapabilityUnavailable):
            PolicyAPI(SimpleNamespace(active_node_type='terminate')).move_arm
        with self.assertRaises(CapabilityUnavailable):
            PolicyAPI(SimpleNamespace(active_node_type='locate')).compliant_contact
        with self.assertRaises(CapabilityUnavailable):
            PolicyAPI(SimpleNamespace(active_node_type='act')).request_target
        with self.assertRaises(ValueError):validate('def run(api):\n    return {"outputs":{}}')

    def test_3d_measurement_survives_unassociated_and_expires(self):
        world=WorldService();f=frame();world.ingest([f]);mask=np.zeros((24,24),bool);mask[7:15,7:15]=True
        target=measure_mask(world,f,mask,'handle')
        self.assertEqual(target['association']['status'],'unassociated')
        self.assertEqual(resolve_measurement(world,target['target_ref'])['status'],'localized')
        promoted=promote_measurement(world,target['target_ref'])
        self.assertIsNone(promoted.get('part_id'))
        self.assertEqual(promoted['reason'],'task_identity_and_part_not_verified')
        with tempfile.TemporaryDirectory() as directory:
            world.save(directory);loaded=WorldService.load(directory)
            self.assertIn(target['target_ref'],loaded.target_measurements);loaded.close()
        world.ingest([frame(1,2.)])
        self.assertEqual(resolve_measurement(world,target['target_ref'])['status'],'stale_evidence')
        world.close()

    def test_request_dedup_wait_and_failure(self):
        gate=threading.Event();calls=[]
        def worker(query,view,parent):calls.append(query);gate.wait(2);return dict(status='localized',target_ref='target-1')
        broker=TargetRequests(worker)
        try:
            rid=broker.submit('handle',frame());self.assertEqual(rid,broker.submit('handle',frame()))
            self.assertEqual(broker.result(rid)['status'],'pending')
            gate.set();self.assertEqual(broker.result(rid,2)['status'],'localized');self.assertEqual(len(calls),1)
            self.assertEqual(broker.result('unknown')['status'],'backend_error')
        finally:gate.set();broker.close()

    def test_typed_graph_and_measurement_output(self):
        graph=TaskGraph()
        nodes=[dict(id='locate',type='locate',goal='Locate handle',depends_on=[],inputs={},outputs=['target_ref'],acceptance=dict(kind='target_localized',require_3d=True)),
               dict(id='finish',type='terminate',goal='Verify task',depends_on=['locate'],inputs={},outputs=[],acceptance=dict(kind='task_complete'))]
        reply=dict(task_nodes=nodes,active_node='locate',policy_python='def run(api):\n    return {"status":"blocked","reason":"test"}',decision_summary='test',revision_summary='test',deferred=False)
        validated,_=graph.validate(reply,set(),set());graph.apply(validated)
        trace=[dict(node_id='r1',op='resolve_target',args={},state='holds',result=dict(status='localized',target_ref='target-1',world_revision=1))]
        result=graph.record('locate',dict(status='done',reason='measured'),trace,1)
        self.assertTrue(result['verified']);self.assertEqual(graph.outputs['locate']['target_ref'],'target-1')
        nodes[0]['type']='terminate'
        with self.assertRaises(ValueError):graph.validate(reply,set(),set())

if __name__=='__main__':unittest.main()
