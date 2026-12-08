"""Current contract regression suite; no simulator run or live VLM call."""
import unittest

MODULES = '''tests.test_context_search tests.test_task_grounding tests.test_search_progress tests.test_http_isolation tests.test_policy_budget tests.test_execution_journal tests.test_command_executor tests.test_search_session tests.test_parent_part_grounding tests.test_target_continuity
 tests.test_search_handoff tests.test_planner_transport tests.test_target_anchor_contract tests.test_servo_cadence
 tests.test_fast_segment_evidence tests.test_translation_segments tests.test_proposal_contract
 tests.test_typed_harness tests.test_world_model tests.test_motion_contracts tests.test_execution_contract
 tests.test_flat_memory tests.test_vlm_sam tests.test_search_contract tests.test_incremental_records tests.test_servo_cache_contract'''.split()

if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromNames(MODULES)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
