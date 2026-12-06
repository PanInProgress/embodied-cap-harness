"""Current contract regression suite; no simulator run or live VLM call."""
import unittest

MODULES = '''test_search_session test_parent_part_grounding test_target_continuity
 test_search_handoff test_planner_transport test_target_anchor_contract test_servo_cadence
 test_fast_segment_evidence test_translation_segments test_proposal_contract
 test_typed_harness test_world_model test_motion_contracts test_execution_contract
 test_flat_memory test_vlm_sam test_search_contract test_incremental_records test_servo_cache_contract'''.split()

if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromNames(MODULES)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())