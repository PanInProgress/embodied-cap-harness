"""Search transitions and runtime obligations across policy rounds."""
from types import SimpleNamespace
import unittest

from embodied_cap_harness.runtime.search_progress import SearchProgress
from embodied_cap_harness.runtime.search_session import SearchSession


class ProgressTests(unittest.TestCase):
    def test_motion_requires_fresh_recognition_before_next_motion(self):
        p = SearchProgress()
        p.moved('locate', 10)
        self.assertFalse(p.motion_allowed('locate')[0])
        p.outcome('locate', 'drawer front', 'old', 'head', 9, {'status':'not_found'})
        self.assertFalse(p.motion_allowed('locate')[0])
        p.outcome('locate', 'drawer front', 'new', 'head', 10,
                  {'status':'ambiguous','view_need':'show drawer opening'})
        self.assertTrue(p.motion_allowed('locate')[0])
        self.assertEqual(p.readout('locate')['missing_evidence'], 'show drawer opening')

    def test_pending_budget_and_stale_do_not_discharge_obligation(self):
        p = SearchProgress()
        p.moved('n', 10)
        for status in ('pending', 'stale_evidence', 'budget_exhausted'):
            p.outcome('n', 'drawer', 'f', 'head', 10, {'status':status})
            self.assertFalse(p.motion_allowed('n')[0])

    def test_budgets_survive_new_policy_and_query_changes(self):
        p = SearchProgress(recognition_limit=2, motion_limit=1)
        self.assertTrue(p.charge('n', 'drawer', 'f1'))
        p.set_query('n', 'drawer front')
        self.assertTrue(p.charge('n', 'drawer front', 'f2'))
        p.finish_policy('n')
        self.assertFalse(p.charge('n', 'another label', 'f3'))
        self.assertFalse(p.motion_allowed('n')[0])
        self.assertTrue(p.motion_allowed('other')[0])

    def test_no_new_attempt_or_motion_has_bounded_rounds(self):
        p = SearchProgress(no_progress_limit=2)
        for _ in range(3):
            p.finish_policy('n')
        self.assertTrue(p.readout('n')['exhausted'])

    def test_negative_new_view_is_an_exploration_attempt(self):
        p = SearchProgress(no_progress_limit=1)
        for i in range(3):
            p.charge('n', 'drawer', str(i))
            p.outcome('n', 'drawer', str(i), 'head', i, {'status':'not_found'})
            p.finish_policy('n')
        self.assertFalse(p.readout('n')['exhausted'])
        self.assertEqual(len(p.readout('n')['attempts']), 3)


class RuntimeSearchTests(unittest.TestCase):
    def api(self):
        from embodied_cap_harness.runtime.harness import HarnessApi, PERCEPT_CAM
        api = object.__new__(HarnessApi)
        api.search_session = SearchSession()
        api.active_node_type, api.active_node_id, api.active_node_goal = 'locate', 'n', 'Find drawer front'
        self.frame = SimpleNamespace(observation_id='current', camera_id=PERCEPT_CAM, step=10)
        api.world = SimpleNamespace(snapshot=lambda: SimpleNamespace(current=[self.frame]))
        api._search_query('drawer front')
        return api

    def test_runtime_grounds_current_view_after_motion(self):
        api = self.api()
        p = api.search_session.progress
        p.moved('n', 10)
        calls = []
        def resolve(query, **kwargs):
            calls.append((query, kwargs['observation_id']))
            result = {'status':'ambiguous','reason':'identity_unconfirmed','view_need':'show contents'}
            api._search_result(query, kwargs['observation_id'], kwargs['camera_id'], result)
            return result
        api.resolve_target = resolve
        result = api.advance_search({'status':'needs_planning','reason_code':'search_views_ready'})
        self.assertEqual(calls, [('drawer front', 'current')])
        self.assertEqual(result['reason_code'], 'search_view_evaluated')
        self.assertEqual(result['search_progress']['missing_evidence'], 'show contents')
        self.assertTrue(p.motion_allowed('n')[0])

    def test_only_current_valid_target_can_finish_search(self):
        api = self.api()
        api.search_session.progress.outcome('n', 'drawer front', 'current', self.frame.camera_id, 10,
            {'status':'localized','target_ref':'target-1'})
        api.target_state = lambda ref: {'status':'ambiguous'}
        self.assertNotEqual(api.advance_search({'status':'needs_planning'})['status'], 'done')
        api.target_state = lambda ref: {'status':'localized'}
        result = api.advance_search({'status':'needs_planning'})
        self.assertEqual(result['outputs'], {'target_ref':'target-1'})

    def test_automatic_grounding_reuses_pending_async_request(self):
        api = self.api()
        api.search_session.progress.moved('n', 10)
        api.target_requests = SimpleNamespace(keys={('drawer front','current',None):'request-pinned'})
        calls = []
        api.target_result = lambda rid, timeout: calls.append((rid,timeout)) or {'status':'pending'}
        api.resolve_target = lambda *args, **kwargs: self.fail('duplicated in-flight inference')
        result = api.advance_search({'status':'needs_planning'})
        self.assertEqual(calls, [('request-pinned',60)])
        self.assertEqual(result['search_progress']['pending_request_id'], 'request-pinned')
        self.assertFalse(api.search_session.progress.motion_allowed('n')[0])

    def test_goal_revision_drops_old_query_without_resetting_budget(self):
        api = self.api()
        p = api.search_session.progress
        p.charge('n', 'drawer front', 'current')
        api.active_node_goal = 'Find another verified entity'
        api._search_progress()
        self.assertIsNone(p.node('n')['query'])
        self.assertEqual(p.node('n')['recognition_calls'], 1)

    def test_second_motion_is_refused_through_command_executor(self):
        api = self.api()
        api.ctx = SimpleNamespace(step_count=10)
        api.search_session.progress.moved('n', 10)
        api._invoke_recorded = lambda node, op, args, attempt, action, cid: action()
        effects = []
        result = api.invoke('n', 'move_base', {}, 1, lambda: effects.append('moved'))
        self.assertFalse(result.ok)
        self.assertEqual(result.reason, 'search_recognition_required_before_next_motion')
        self.assertEqual(effects, [])
        self.assertEqual(len(api.command_executor._commands), 1)

    def test_move_then_handoff_policy_cannot_skip_grounding(self):
        from embodied_cap_harness.runtime.python_policy import execute
        from embodied_cap_harness.motion.primitives import PrimitiveResult
        from embodied_cap_harness.contracts.types import VerdictState
        api = self.api()
        api.ctx = SimpleNamespace(step_count=10, motion_events=[])
        api.search_history, api.candidates, api.unknown_paths = [], {}, {}
        def lookup(query):
            api._search_query(query)
            return {'status':'not_found'}
        api.find_target = lookup
        api.move_base = lambda target_pose: PrimitiveResult('move_base', VerdictState.HOLDS)
        def run(node, op, args, attempt, action, cid):
            result = action()
            api.search_session.progress.moved('n', 10)
            return result
        api._invoke_recorded = run
        inferred = []
        def resolve(query, **kwargs):
            inferred.append(kwargs['observation_id'])
            result = {'status':'localized', 'target_ref':'target-verified'}
            api._search_result(query, kwargs['observation_id'], kwargs['camera_id'], result)
            return result
        api.resolve_target = resolve
        api.target_state = lambda ref: {'status':'localized'}
        source = ('def run(api):\n    api.find_target("drawer front")\n'
                  '    api.move_base([0,0,0.5])\n'
                  '    return {"status":"needs_planning", "reason_code":"search_views_ready"}')
        result = execute(source, api)
        self.assertEqual(inferred, ['current'])
        self.assertEqual(result['outputs'], {'target_ref':'target-verified'})
        self.assertEqual(result['status'], 'done')
