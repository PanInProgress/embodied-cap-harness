"""Dependency invalidation and feedback contracts, without simulation motion."""
import unittest
from dataclasses import replace
from types import MappingProxyType
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
from embodied_cap_harness.world.world_model import WorldService
from embodied_cap_harness.world.world_types import Change,Detection
from embodied_cap_harness.contracts.execution_contract import execution_assessment,validate_dependency
from embodied_cap_harness.motion.primitives import PrimitiveResult
from embodied_cap_harness.contracts.types import VerdictState
from embodied_cap_harness.planning.llm_planner import world_summary
from embodied_cap_harness.planning.planner_prompts import CONTEXT
from tests.test_world_model import frame,plane_points


class ExecutionContractTests(unittest.TestCase):
    def setUp(self):
        self.world=WorldService();self.world.ingest([frame(0)])

    def test_unrelated_change_does_not_invalidate_local_dependency(self):
        d=self.world.capture_dependency(region=((-1,-1,.8),(1,1,1.2)),support_ids=('ob-0-camera',))
        s=self.world.snapshot()
        changed=replace(s,version=s.version+1,changes=s.changes+(Change(1,.05,(5,5,5),(6,6,6),'changed'),))
        self.assertTrue(validate_dependency(d,changed)['valid'])
        local=replace(changed,changes=changed.changes+(Change(1,.05,(0,0,1),(.1,.1,1.1),'changed'),))
        self.assertFalse(validate_dependency(d,local)['valid'])
        self.assertIn('ob-0-camera',self.world.snapshot().observations)

    def test_new_obstacle_invalidates_old_corridor_dependency(self):
        d=self.world.capture_dependency(region=((-1,-1,.8),(1,1,1.2)))
        self.world.ingest([frame(1,1.)])
        validity=self.world.validate_dependency(d)
        self.assertFalse(validity['valid'])
        self.assertIn('new_surface_in_region',validity['reasons'])
        self.assertEqual(self.world.query_points([[0,0,1]]).verdict,'violated')

    def test_repeat_observation_keeps_part_geometry_revision(self):
        f=frame(1);self.world.ingest([f],[Detection(f.observation_id,plane_points())])
        handle=self.world.create_part([-.04,-.04,2.])
        d=self.world.capture_dependency(part_ids=(handle.part_id,))
        self.world.ingest([frame(2)])
        self.assertTrue(self.world.validate_dependency(d)['valid'])

    def test_identity_change_invalidates_reference_even_without_geometry_change(self):
        f=frame(1);self.world.ingest([f],[Detection(f.observation_id,plane_points())])
        s=self.world.snapshot();uid=next(iter(s.entities))
        d=self.world.capture_dependency(entity_ids=(uid,))
        entities=dict(s.entities);entities[uid]=replace(entities[uid],identity_revision=2)
        self.assertFalse(validate_dependency(d,replace(s,entities=MappingProxyType(entities)))['valid'])

    def test_robot_dependent_result_expires_after_robot_update(self):
        from embodied_cap_harness.world.world_types import RobotRecord
        self.world.ingest([frame(1)],robot_state=RobotRecord(1,.05,()))
        d=self.world.capture_dependency(robot=True)
        self.world.ingest([frame(2)],robot_state=RobotRecord(2,.1,()))
        self.assertIn('robot_state_changed',self.world.validate_dependency(d)['reasons'])

    def test_budget_is_not_obstruction_and_recovery_is_capability_gated(self):
        a=execution_assessment(reason='motion_replan_budget_exhausted')
        self.assertEqual(a['status'],'planning_or_input_failure')
        a=execution_assessment(reason='path_evidence_insufficient')
        self.assertEqual(a['next_action'],'stop_and_report')
        a=execution_assessment(reason='path_evidence_insufficient',available_recoveries=['observe_path'])
        self.assertEqual(a['available_recoveries'],['observe_path'])
        self.assertFalse(a['requires_high_level_decision'])

    def test_states_distinguish_blocked_unknown_identity_and_missing_capability(self):
        for reason,status in [('path_blocked','blocked'),('path_evidence_insufficient','evidence_insufficient'),
                ('identity_invalid','identity_unresolved'),('backend_unavailable','capability_missing')]:
            self.assertEqual(execution_assessment(reason=reason)['status'],status)

    def test_success_is_history_not_next_motion_permission(self):
        result=PrimitiveResult('move_arm',VerdictState.HOLDS)
        self.assertEqual(result.assessment['status'],'completed')
        self.assertFalse(result.assessment['current_execution_authorized'])
        corridor=self.world.corridor([0,0,.5],[0,0,1])
        self.assertEqual(corridor['execution_status'],'geometry_supported')
        self.assertIn('not_full_robot_motion',corridor['authorization_scope'])

    def test_planning_summary_and_prompt_share_contract(self):
        self.world.record_interaction('n1','move_arm',{},'holds','',2)
        self.assertIn('historical_event',world_summary(self.world.snapshot()))
        self.assertIn('history_is_not_current_permission',world_summary(self.world.snapshot()))
        self.assertIn('capability_missing',CONTEXT.template)

    def candidate_api(self,state):
        from embodied_cap_harness.runtime.harness import HarnessApi
        api=object.__new__(HarnessApi)
        part=SimpleNamespace(part_id=1,point=np.array([0.,0.,2.]))
        api.candidates={'p1':dict(part=part,dependency=object(),position=np.array([0.,0.,1.2]),
            bound_point=part.point.copy(),relative_offset=np.array([0.,0.,-.8]))}
        api.ctx=SimpleNamespace(env=SimpleNamespace(_get_observations=lambda:{}),
            eef_pos=lambda obs:np.zeros(3))
        api.world=SimpleNamespace(validate_dependency=Mock(return_value=dict(valid=False,reasons=['region_changed'])),
            resolve_part=lambda uid:dict(verdict='supported'),
            corridor=Mock(return_value=dict(state=state,support_ids=[])),capture_dependency=Mock(return_value='new_dependency'))
        return api

    def test_candidate_revalidation_rejects_current_obstacle_or_missing_evidence(self):
        for state,reason in [('blocked','path_blocked'),('unknown','path_evidence_insufficient')]:
            api=self.candidate_api(state)
            self.assertEqual(api._candidate('p1')[2],reason)
            api.world.corridor.assert_called_once()
            api.world.capture_dependency.assert_not_called()

    def test_candidate_revalidation_uses_new_geometry_without_reusing_old_path(self):
        api=self.candidate_api('clear')
        self.assertEqual(api._candidate('p1')[2],'')
        self.assertEqual(api.candidates['p1']['dependency'],'new_dependency')
        api.world.corridor.assert_called_once()

    def test_identity_failure_never_revalidates_as_different_target(self):
        api=self.candidate_api('clear')
        api.world.validate_dependency.return_value=dict(valid=False,reasons=['identity_invalid'])
        self.assertEqual(api._candidate('p1')[2],'identity_invalid')
        api.world.corridor.assert_not_called()


if __name__=='__main__':unittest.main()
