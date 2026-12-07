"""Lifecycle fault cases; no simulator or model calls."""
import threading
import unittest
from types import SimpleNamespace

from embodied_cap_harness.runtime.command_executor import (
    CommandExecutor, CommandStopped, command_checkpoint)
from embodied_cap_harness.runtime.robot_client import RobotClient


class CommandTests(unittest.TestCase):
    def test_duplicate_does_not_repeat_motion(self):
        calls = []
        e = CommandExecutor()
        client = RobotClient(e)
        for _ in range(2):
            client.call('move', {'x': 1}, lambda: calls.append(1), command_id='a')
        self.assertEqual(calls, [1])
        with self.assertRaisesRegex(ValueError, 'conflict'):
            e.submit('move', {'x': 2}, lambda: None, command_id='a')

    def test_busy_and_cancel_queued(self):
        e = CommandExecutor()
        cid = e.submit('move', {}, lambda: self.fail('cancelled action ran'))
        with self.assertRaisesRegex(RuntimeError, 'busy'):
            e.submit('move', {}, lambda: None)
        self.assertEqual(e.cancel(cid)['state'], 'cancelled')
        with self.assertRaises(CommandStopped):
            e.run(cid)
        self.assertIsNotNone(e.submit('move', {}, lambda: None))

    def test_cancel_during_execution_records_partial_steps(self):
        steps = [0]
        e = CommandExecutor(step_count=lambda: steps[0])
        def action():
            steps[0] += 1
            t = threading.Thread(target=lambda: e.cancel(cid))
            t.start()
            t.join(timeout=2)
            self.assertFalse(t.is_alive())
            command_checkpoint()
            steps[0] += 1
        cid = e.submit('move', {}, action)
        with self.assertRaises(CommandStopped):
            e.run(cid)
        s = e.status(cid)
        self.assertEqual((s['state'], s['steps'], s['partial_execution']), ('cancelled', 1, True))
        command_checkpoint()  # context must be restored

    def test_failure_is_not_reexecuted(self):
        e = CommandExecutor()
        calls = []
        def action():
            calls.append(1)
            raise ValueError('motion_fault')
        cid = e.submit('move', {}, action)
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, 'motion_fault'):
                e.run(cid)
        self.assertEqual(calls, [1])
        self.assertEqual(e.status(cid)['state'], 'failed')

    def test_primitive_failure_is_not_command_success(self):
        e = CommandExecutor()
        cid = e.submit('move', {}, lambda: SimpleNamespace(ok=False, reason='stale_target'))
        e.run(cid)
        self.assertEqual(e.status(cid)['state'], 'failed')

    def test_nonfinite_parameters_rejected_before_reservation(self):
        e = CommandExecutor()
        with self.assertRaises(ValueError):
            e.submit('move', {'x': float('nan')}, lambda: None)
        self.assertIsNotNone(e.submit('move', {}, lambda: None))

    def test_wrong_thread_cannot_execute(self):
        e = CommandExecutor()
        cid = e.submit('move', {}, lambda: self.fail('wrong thread'))
        errors = []
        def run():
            try:
                e.run(cid)
            except RuntimeError as error:
                errors.append(str(error))
        t = threading.Thread(target=run)
        t.start()
        t.join(timeout=2)
        self.assertEqual(errors, ['simulator_owner_thread_required'])
        self.assertEqual(e.status(cid)['state'], 'queued')

    def test_timeout_checkpoint(self):
        from unittest.mock import patch
        e = CommandExecutor()
        clock = [0.]
        def action():
            clock[0] = 2.
            command_checkpoint()
        with patch('embodied_cap_harness.runtime.command_executor.time.monotonic', side_effect=lambda: clock[0]):
            cid = e.submit('move', {}, action, timeout_s=1)
            with self.assertRaisesRegex(CommandStopped, 'execution_timeout'):
                e.run(cid)
        self.assertEqual(e.status(cid)['state'], 'cancelled')
