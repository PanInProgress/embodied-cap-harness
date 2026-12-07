"""Computation budgets do not cancel completed physical commands."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from embodied_cap_harness.runtime.python_policy import execute


class PolicyBudgetTests(unittest.TestCase):
    def api(self):
        return SimpleNamespace(ctx=SimpleNamespace(motion_events=[]))

    def test_infinite_loop_is_structured_failure(self):
        result = execute('def run(api):\n    while True:\n        pass', self.api())
        self.assertEqual(result['reason_code'], 'policy_budget_exhausted')
        self.assertEqual(result['status'], 'replan')

    def test_model_except_exception_cannot_swallow_budget(self):
        result = execute('def run(api):\n    while True:\n        try:\n            a = 1\n        except Exception:\n            pass', self.api())
        self.assertEqual(result['reason_code'], 'policy_budget_exhausted')

    def test_top_level_code_is_also_bounded(self):
        result = execute('while True:\n    pass\ndef run(api):\n    return {"status":"done"}', self.api())
        self.assertEqual(result['reason_code'], 'policy_budget_exhausted')

    def test_budget_does_not_leak_to_next_policy(self):
        execute('def run(api):\n    while True:\n        pass', self.api())
        result = execute('def run(api):\n    return {"status":"done"}', self.api())
        self.assertEqual(result['status'], 'done')

    def test_invalid_policy_budget_is_rejected(self):
        with patch.dict(os.environ, {'HARNESS_POLICY_MAX_SECONDS': 'nan'}):
            with self.assertRaises(ValueError):
                execute('def run(api):\n    return {"status":"done"}', self.api())
