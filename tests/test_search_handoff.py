import threading,unittest
from types import SimpleNamespace
from unittest.mock import patch
from embodied_cap_harness.runtime.python_policy import execute
from embodied_cap_harness.runtime.harness import HarnessApi,Harness
from embodied_cap_harness.runtime.target_requests import TargetRequests
from embodied_cap_harness.world.world_model import WorldService
from tests.test_typed_harness import frame


class SearchHandoff(unittest.TestCase):
    def run_search(self,outcome='ambiguous',all_views=False,status='blocked',budget=5,reason_code='search_unresolved'):
        history=[]
        def resolve(query,camera_id='left'):
            history.append(dict(camera_id=camera_id,outcome=outcome))
            return dict(status=outcome)
        api=SimpleNamespace(active_node_type='locate',search_history=history,target_budget=budget,
            ctx=SimpleNamespace(motion_events=[]),resolve_target=resolve,
            world=SimpleNamespace(snapshot=lambda:SimpleNamespace(current=[SimpleNamespace(camera_id=x) for x in ['left','right']])))
        source='def run(api):\n    api.resolve_target("handle",camera_id="left")\n'
        if all_views:source+='    api.resolve_target("handle",camera_id="right")\n'
        source+='    return {"status":"'+status+'","reason_code":"'+reason_code+'","reason":"recognition unresolved","recovery_need":{"kind":"new_view"}}'
        return execute(source,api)
    def test_one_view_ambiguity_requests_policy_completion(self):
        result=self.run_search()
        self.assertEqual(result['node_status'],'needs_planning')
        self.assertEqual(result['reason_code'],'local_search_incomplete')
    def test_backend_error_is_not_retried_as_search(self):
        self.assertEqual(self.run_search('backend_error')['node_status'],'blocked')
    def test_exhausted_views_can_report_blocked(self):
        self.assertEqual(self.run_search(all_views=True,budget=0)['node_status'],'blocked')
    def test_all_cameras_without_motion_are_still_incomplete(self):
        self.assertEqual(self.run_search(all_views=True)['reason_code'],'local_search_incomplete')
    def test_missing_view_motion_capability_can_stop(self):
        self.assertEqual(self.run_search(all_views=True,reason_code='capability_missing')['node_status'],'blocked')
    def test_locate_new_view_does_not_create_recovery_dependency(self):
        result=self.run_search(all_views=True,budget=0,status='needs_recovery')
        self.assertEqual(result['reason_code'],'target_search_continuation')
        self.assertNotIn('recovery_need',result)
    def test_premature_recovery_also_completes_local_policy_first(self):
        result=self.run_search(status='needs_recovery')
        self.assertEqual(result['reason_code'],'local_search_incomplete')
        self.assertNotIn('recovery_need',result)
    def test_incomplete_search_keeps_task_graph_unchanged(self):
        from embodied_cap_harness.planning.task_graph import TaskGraph
        from embodied_cap_harness.planning.planner_prompts import build
        graph=TaskGraph();graph.nodes={'find':dict(id='find',type='locate',goal='Find handle',depends_on=[],inputs={},outputs=['target_ref'],acceptance='target_localized')}
        for reason in ['local_search_incomplete','target_search_continuation','policy_api_contract_error']:
            graph.recent=dict(status='needs_planning',reason_code=reason)
            mode,prompt=build('task','world','continue search',graph,{},'',set(),set())
            self.assertEqual(mode,'node_policy')
    def test_async_recognition_keeps_original_node_goal(self):
        api=object.__new__(HarnessApi);api.world=WorldService();f=frame();api.world.ingest([f])
        api.target_budget=2;api._budgeted_requests=set();api.active_node_goal='Locate the knob on the open drawer'
        gate=threading.Event()
        def worker(query,view,parent):
            gate.wait(2)
            return api.ground_part(view,query,parent_id=parent)
        api.target_requests=TargetRequests(worker)
        try:
            with patch('embodied_cap_harness.perception.grounding_association.ground_part',return_value={'status':'not_found'}) as ground:
                request=api.request_target('left drawer',f.observation_id)
                self.assertTrue(request.ok)
                self.assertTrue(request['accepted'])
                self.assertFalse(api.wait_target(request.request_id,0).ok)
                api.active_node_goal='A different later stage'
                gate.set();api.target_requests.result(request.request_id,2)
                self.assertEqual(ground.call_args.kwargs['target_context'],'Locate the knob on the open drawer')
        finally:gate.set();api.target_requests.close();api.world.close()
    def test_camera_name_is_not_an_observation_id(self):
        api=object.__new__(HarnessApi);api.world=WorldService();f=frame();api.world.ingest([f])
        try:
            result=api.request_target('handle',f.camera_id)
            self.assertEqual(result.status,'invalid_input')
            self.assertEqual(result.reason,'camera_id_is_not_observation_id')
            self.assertEqual(result['observations'][0]['observation_id'],f.observation_id)
        finally:api.world.close()
    def test_invalid_request_stops_before_search_motion(self):
        motion=[]
        api=SimpleNamespace(active_node_type='locate',ctx=SimpleNamespace(motion_events=[]),
            request_target=lambda *a,**kw:dict(status='invalid_input',reason='camera_id_is_not_observation_id',
                next_action='Use view.observation_id'),invoke=lambda *a:motion.append(a))
        result=execute('def run(api):\n    api.request_target("handle","camera")\n    api.set_eef_orientation(delta_rotvec=[0,0,.1])\n    return {"status":"blocked"}',api)
        self.assertEqual(result['reason_code'],'policy_api_contract_error')
        self.assertFalse(motion)
    def test_recover_must_not_replay_same_cached_views(self):
        api=SimpleNamespace(active_node_type='recover',search_history=[],target_budget=2,
            ctx=SimpleNamespace(motion_events=[]),wait_target=lambda rid:dict(status='not_found',camera_id='left',observation_id='left1'),
            world=SimpleNamespace(snapshot=lambda:SimpleNamespace(current=[SimpleNamespace(camera_id='left',observation_id='left1')])))
        result=execute('def run(api):\n    api.wait_target("cached")\n    return {"status":"needs_recovery","recovery_need":{"kind":"new_view"}}',api)
        self.assertEqual(result['reason_code'],'local_search_incomplete')
        self.assertEqual(result['node_status'],'needs_planning')
    def test_stage_transition_reads_fresh_observation_without_actuation(self):
        h=object.__new__(Harness);steps=[];reads=[]
        ctx=SimpleNamespace(step=lambda **kw:steps.append(kw),
            observe_now=lambda **kw:reads.append(kw) or {'fresh':len(reads)})
        self.assertEqual(h._round_observation(ctx,1),{'fresh':1})
        self.assertEqual(len(steps),9)
        self.assertEqual(h._round_observation(ctx,2),{'fresh':2})
        self.assertEqual(len(steps),9)
    def motion_exit(self,status='blocked',reference_status='stale_evidence'):
        api=SimpleNamespace(active_node_type='act',ctx=SimpleNamespace(motion_events=[]))
        def invoke(*args):
            api.last_execution_feedback=dict(ok=False,target_reference=dict(status=reference_status,target_ref='target-1'))
            return {'ok':False}
        api.invoke=invoke
        return execute('def run(api):\n    api.move_arm(target_ref="target-1")\n    return {"status":"'+status+'","reason":"motion refused"}',api)
    def test_stale_target_refusal_requests_typed_recovery(self):
        result=self.motion_exit()
        self.assertEqual(result['node_status'],'needs_recovery')
        self.assertEqual(result['recovery_need']['target_ref'],'target-1')
    def test_abort_and_unrelated_blockers_are_not_overridden(self):
        self.assertEqual(self.motion_exit('abort')['node_status'],'abort')
        self.assertEqual(self.motion_exit(reference_status='localized')['node_status'],'blocked')
    def test_stale_read_before_motion_also_requests_recovery(self):
        api=SimpleNamespace(active_node_type='act',ctx=SimpleNamespace(motion_events=[]),
            target_state=lambda ref:dict(status='stale_evidence',target_ref=ref))
        result=execute('def run(api):\n    api.target_state("target-1")\n    return {"status":"blocked","reason":"target unsupported"}',api)
        self.assertEqual(result['node_status'],'needs_recovery')
    def test_unready_node_feedback_lists_actual_ready_ids(self):
        from embodied_cap_harness.planning.task_graph import TaskGraph
        graph=TaskGraph()
        nodes=[dict(id='locate',type='locate',goal='Locate',depends_on=[],inputs={},outputs=['target_ref'],acceptance='target_localized'),
               dict(id='finish',type='terminate',goal='Verify',depends_on=['locate'],inputs={},outputs=[],acceptance='task_complete')]
        reply=dict(task_nodes=nodes,active_node='finish',decision_summary='test',revision_summary='test',policy_python='def run(api):\n    return {"status":"blocked"}')
        with self.assertRaises(ValueError) as raised:graph.validate(reply,set(),set())
        self.assertIn("ready_nodes=['locate']",str(raised.exception))
    def test_cached_recognition_read_still_reports_incomplete_search(self):
        api=SimpleNamespace(active_node_type='locate',search_history=[],target_budget=5,
            ctx=SimpleNamespace(motion_events=[]),wait_target=lambda rid:dict(status='ambiguous',camera_id='left',observation_id='left1'),
            world=SimpleNamespace(snapshot=lambda:SimpleNamespace(current=[SimpleNamespace(camera_id=c,observation_id=c+'1') for c in ['left','right']])))
        result=execute('def run(api):\n    api.wait_target("cached")\n    return {"status":"blocked","reason":"ambiguous"}',api)
        self.assertEqual(result['reason_code'],'local_search_incomplete')
        self.assertIn('right',result['reason'])
    def test_recovery_request_keeps_measured_previous_reference(self):
        api=SimpleNamespace(active_node_type='act',ctx=SimpleNamespace(motion_events=[]),
            target_state=lambda ref:dict(status='stale_evidence',target_ref=ref))
        result=execute('def run(api):\n    api.target_state("target-1")\n    return {"status":"needs_recovery","recovery_need":{"kind":"new_view"}}',api)
        self.assertEqual(result['recovery_need']['target_ref'],'target-1')


if __name__=='__main__':unittest.main()
