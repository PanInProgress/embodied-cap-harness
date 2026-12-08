from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from tests.test_task_grounding import scene,decision
from embodied_cap_harness.contracts.search_decision import validate_decision,bundle_key
from embodied_cap_harness.runtime.harness import HarnessApi
from embodied_cap_harness.runtime.search_session import SearchSession
from embodied_cap_harness.runtime.target_requests import TargetRequests
from embodied_cap_harness.perception.target_measurements import resolve_measurement


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.world,self.frames,self.mask=scene();self.addCleanup(self.world.close)
        self.ids=[f.observation_id for f in self.frames]

    def test_three_valid_states(self):
        for s in ('visible','inferred_direction','unknown'):
            self.assertEqual(validate_decision(decision(self.frames,s),self.ids)['situation'],s)

    def test_no_single_camera_preselection(self):
        d=decision(self.frames);d['evaluated_observation_ids']=self.ids[:1]
        with self.assertRaisesRegex(ValueError,'complete CURRENT'):validate_decision(d,self.ids)

    def test_invisible_branches_cannot_fabricate_boxes(self):
        for state in ('inferred_direction','unknown'):
            d=decision(self.frames,state);d['groundings']=decision(self.frames)['groundings']
            with self.assertRaisesRegex(ValueError,'cannot manufacture'):validate_decision(d,self.ids)

    def test_direction_requires_evidence_and_unknown_cannot_pretend(self):
        d=decision(self.frames,'inferred_direction');d['direction_hypothesis']['evidence_ids']=['imaginary']
        with self.assertRaises(ValueError):validate_decision(d,self.ids)
        d=decision(self.frames,'unknown');d['direction_hypothesis']={'direction':'left'}
        with self.assertRaises(ValueError):validate_decision(d,self.ids)

    def test_goal_change_needs_reason_and_new_revision(self):
        old=decision(self.frames)['current_goal'];d=decision(self.frames);d['current_goal']['part']='foil packaging'
        with self.assertRaisesRegex(ValueError,'revision'):validate_decision(d,self.ids,previous=old)
        d['current_goal']['revision']=2
        with self.assertRaisesRegex(ValueError,'goal_change_reason'):validate_decision(d,self.ids,previous=old)
        d['goal_change_reason']='Task interpretation corrected using current evidence.'
        self.assertEqual(validate_decision(d,self.ids,previous=old)['current_goal']['revision'],2)

    def test_unseen_candidate_cannot_be_accepted(self):
        d=decision(self.frames);d['mask_review']=dict(candidate_id='invented',verdict='accepted',evidence='claimed')
        with self.assertRaisesRegex(ValueError,'actually shown'):validate_decision(d,self.ids)


class ContextRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.world,self.frames,self.mask=scene();self.addCleanup(self.world.close)
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.world.evidence_root=Path(self.tmp.name)
        api=object.__new__(HarnessApi);self.api=api
        api.world=self.world;api.search_session=SearchSession()
        api.active_node_id='locate';api.active_node_type='locate';api.active_node_goal='Find correct drawer part'
        api.target_budget=6;api.search_history=[];api._logged_requests=set();api._budgeted_requests=set()
        api.target_requests=TargetRequests(lambda *a:None);self.addCleanup(api.target_requests.close)
        api.ctx=SimpleNamespace(step_count=0,motion_events=[])
        api._shown_candidates=set()
        api.apply_search_decision(decision(self.frames))

    def call(self):
        d=self.api.search_state()['progress']['decision'];g=d['current_goal']
        return self.api.resolve_target(g['id'],g['revision'],d['evaluated_observation_ids'])

    def candidate(self):
        with patch('embodied_cap_harness.perception.task_grounding._segment',return_value=([self.mask],[self.mask])):
            result=self.call()
        self.api.search_feedback('locate')
        return result

    def accept(self,candidate,verdict='accepted'):
        d=decision(self.frames)
        d['mask_review']=dict(candidate_id=candidate['candidate_id'],verdict=verdict,
            observation_id=self.frames[0].observation_id,mask_index=0,object_matches_task=True,
            part_belongs_to_object=True,mask_matches_part=True,evidence='Actual mask covers exterior structural front, not contents.')
        self.api.apply_search_decision(d)

    def test_candidate_returns_to_context_before_ready(self):
        result=self.candidate();self.assertFalse(result['interaction_ready'])
        self.assertEqual(self.api.advance_search({'status':'done'})['reason_code'],'search_mask_feedback')
        self.accept(result)
        outcome=self.api.advance_search({'status':'needs_planning'})
        self.assertEqual(outcome['status'],'done')
        self.assertTrue(self.api.target_state(outcome['outputs']['target_ref'])['interaction_ready'])

    def test_rejected_mask_never_publishes_target(self):
        result=self.candidate();self.accept(result,'rejected')
        self.assertNotEqual(self.api.advance_search({'status':'done'})['status'],'done')
        for record in self.world.target_measurements.values():self.assertNotIn('semantic_evidence',record)

    def test_goal_revision_revokes_old_target_and_preserves_budgets(self):
        result=self.candidate();self.accept(result)
        ref=self.api.find_target()['target_ref']
        s=self.api._context_state();count=s['recognition_calls']
        d=decision(self.frames,'unknown');d['current_goal'].update(revision=2,part='same drawer handle')
        d['goal_change_reason']='Panel is occluded; explicitly seek the same drawer handle.'
        self.api.apply_search_decision(d)
        self.assertFalse(resolve_measurement(self.world,ref)['interaction_ready'])
        self.assertEqual(s['recognition_calls'],count)
        self.assertEqual(self.api.find_target()['status'],'not_found')

    def test_invisible_branches_have_no_grounding_calls(self):
        for situation in ('inferred_direction','unknown'):
            self.api.apply_search_decision(decision(self.frames,situation))
            with patch('embodied_cap_harness.perception.task_grounding.ground_task_target') as ground:
                result=self.call()
            self.assertEqual(result['reason'],'invisible_branch_cannot_localize');ground.assert_not_called()

    def test_exactly_one_declared_observation_action(self):
        self.api.apply_search_decision(decision(self.frames,'unknown'))
        self.assertFalse(self.api.context_motion_allowed('move_base',{'target_pose':[9,9,9]})[0])
        self.assertTrue(self.api.context_motion_allowed('move_base',{'target_pose':[0,0,.1]})[0])
        self.assertFalse(self.api.context_motion_allowed('move_base',{'target_pose':[0,0,.1]})[0])
        self.assertEqual(self.api._context_state()['observation_attempts'],1)

    def test_visible_branch_cannot_move(self):
        self.assertEqual(self.api.context_motion_allowed('move_base',{'target_pose':[0,0,.1]})[1],
                         'visible_branch_must_localize_before_motion')

    def test_new_view_requires_new_context_and_no_old_query_automatic_call(self):
        self.api.apply_search_decision(decision(self.frames,'unknown'))
        self.api.search_session.progress.moved('locate',1)
        self.api.capture_view=lambda *a,**kw:{'ok':True}
        self.api._decision_motion_attempted=True
        with patch.object(self.api,'resolve_target') as infer:
            result=self.api.advance_search({'status':'done'})
        infer.assert_not_called();self.assertEqual(result['reason_code'],'search_observation_complete')
        self.assertFalse(self.api.context_motion_allowed('move_base',{'target_pose':[0,0,.1]})[0])

    def test_async_deduplicates_bundle_and_rejects_changed_goal(self):
        gate=threading.Event();g=decision(self.frames)['current_goal'];ids=[f.observation_id for f in self.frames]
        def work(*a,**kw):gate.wait(2);return dict(status='not_found',goal_id=g['id'],goal_revision=1,observation_ids=ids)
        with patch('embodied_cap_harness.perception.task_grounding.ground_task_target',side_effect=work):
            first=self.api.request_target(g['id'],1,ids);second=self.api.request_target(g['id'],1,list(reversed(ids)))
            self.assertEqual(first.request_id,second.request_id)
            self.assertEqual(self.api.target_budget,5)
            d=decision(self.frames,'unknown');d['current_goal'].update(revision=2,part='same drawer handle')
            d['goal_change_reason']='Explicit part change';self.api.apply_search_decision(d)
            gate.set()
            self.assertEqual(self.api.target_result(first.request_id,2)['status'],'stale_evidence')

    def test_selected_mask_must_exist(self):
        result=self.candidate();d=decision(self.frames)
        d['mask_review']=dict(candidate_id=result['candidate_id'],verdict='accepted',observation_id='wrong',mask_index=99,
            object_matches_task=True,part_belongs_to_object=True,mask_matches_part=True,evidence='claimed')
        with self.assertRaises(ValueError):self.api.apply_search_decision(d)

    def test_shown_current_masks_require_explicit_review(self):
        result=self.candidate()
        with self.assertRaisesRegex(ValueError,'explicitly provide mask_review'):
            self.api.apply_search_decision(decision(self.frames))

    def test_old_masks_are_historical_after_observation_changes(self):
        self.candidate()
        changed=[replace(f,step=1,timestamp=.05,observation_id=f.observation_id+'-new') for f in self.frames]
        self.world.ingest(changed,update_entities=False)
        feedback=self.api.search_feedback('locate')
        self.assertTrue(all(label['kind']=='HISTORICAL_GROUNDING' for _,label in feedback))
        self.assertEqual(self.api._shown_candidates,set())

    def test_cross_view_mask_mismatch_refuses_identity_acceptance(self):
        other=np.zeros_like(self.mask);other[16:20,16:20]=True
        with patch('embodied_cap_harness.perception.task_grounding._segment',side_effect=[([self.mask],[self.mask]),([other],[other])]):
            result=self.call()
        self.api.search_feedback('locate');self.accept(result)
        last=self.api._context_state()['last_result']
        self.assertFalse(last['interaction_ready']);self.assertEqual(last['reason'],'cross_view_mask_or_depth_conflict')

    def test_model_budget_is_persistent(self):
        p=self.api.search_session.progress
        p.node('locate')['model_request_limit']=1
        self.assertTrue(p.charge_model('locate'));self.assertFalse(p.charge_model('locate'))
        self.assertTrue(p.node('locate')['exhausted'])

    def test_async_cache_is_scoped_to_node_even_with_same_goal_id(self):
        ids=[f.observation_id for f in self.frames]
        with patch('embodied_cap_harness.perception.task_grounding.ground_task_target',return_value=dict(status='not_found')):
            first=self.api.request_target('drawer-goal',1,ids)
            self.api.active_node_id='other_locate';self.api._shown_candidates=set()
            self.api.apply_search_decision(decision(self.frames))
            second=self.api.request_target('drawer-goal',1,ids)
        self.assertNotEqual(first.request_id,second.request_id)

    def test_corrected_boxes_on_same_bundle_are_not_hidden_by_cache(self):
        first=self.candidate()
        d=decision(self.frames)
        d['mask_review']=dict(candidate_id=first['candidate_id'],verdict='rejected',evidence='Old mask covers packaging')
        d['groundings'][0]['part_box']=[260,260,710,710]
        self.api.apply_search_decision(d)
        with patch('embodied_cap_harness.perception.task_grounding._segment',return_value=([self.mask],[self.mask])) as sam:
            second=self.call()
        self.assertEqual(sam.call_count,2)
        self.assertNotEqual(first['candidate_id'],second['candidate_id'])
        self.assertEqual(self.api.target_budget,4)

    def test_visible_but_insufficient_geometry_can_request_observation(self):
        candidate=self.candidate();d=decision(self.frames)
        d['groundings']=[]
        d['mask_review']=dict(candidate_id=candidate['candidate_id'],verdict='insufficient',evidence='Surface depth needs a better angle')
        d['observation_need']=decision(self.frames,'unknown')['observation_need']
        self.api.apply_search_decision(d)
        self.assertTrue(self.api.context_motion_allowed('move_base',{'target_pose':[0,0,.1]})[0])

    def test_http_policy_roundtrip_cannot_complete_from_sam_alone(self):
        from embodied_cap_harness.runtime.python_policy import execute
        self.api.candidates={};self.api.unknown_paths={}
        source=('def run(api):\n    s=api.search_state().progress\n'
                '    r=api.resolve_target(s.current_goal.id,s.current_goal.revision,s.decision.evaluated_observation_ids)\n'
                '    return {"status":"done","outputs":{}}')
        with patch('embodied_cap_harness.perception.task_grounding._segment',return_value=([self.mask],[self.mask])):
            result=execute(source,self.api,isolated=True)
        self.assertEqual(result['node_status'],'needs_planning')
        self.assertEqual(result['reason_code'],'search_mask_feedback')


class LocalizationScopeTests(unittest.TestCase):
    def test_scope_prohibits_manipulation_and_full_task_checks(self):
        from embodied_cap_harness.runtime.python_policy import PolicyAPI,CapabilityUnavailable
        api=PolicyAPI(SimpleNamespace(localization_only=True,active_node_type='locate'))
        for name in ('compliant_contact','set_gripper','check_success','verify_effect'):
            with self.assertRaises(CapabilityUnavailable):getattr(api,name)

    def test_scope_graph_has_no_required_full_task_termination(self):
        from embodied_cap_harness.planning.task_graph import TaskGraph
        node=dict(id='locate',type='locate',goal='Locate task object and required part',depends_on=[],
                  inputs={},outputs=['target_ref'],acceptance={'kind':'target_localized'})
        reply=dict(task_nodes=[node],active_node='locate',decision_summary='Search only',revision_summary='No global task',
                   policy_python='def run(api):\n    return {"status":"needs_planning"}')
        graph=TaskGraph(localization_only=True)
        nodes,_=graph.validate(reply,set(),set());self.assertEqual(list(nodes),['locate'])
        bad=deepcopy(reply);bad['task_nodes'][0].update(type='act',acceptance={'kind':'preapproach'})
        with self.assertRaisesRegex(ValueError,'localization-only'):graph.validate(bad,set(),set())
