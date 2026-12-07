"""Durability and non-replay checks, including real process death."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from embodied_cap_harness.runtime.command_executor import CommandExecutor, RecoveryRequired
from embodied_cap_harness.runtime.execution_journal import ExecutionJournal
from embodied_cap_harness.runtime.policy_budget import (
    PolicyBudgetExceeded, policy_scope, execution_links)
from embodied_cap_harness.runtime.robot_client import RobotClient


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'execution.sqlite3'

    def journal(self, episode='episode-1'):
        j = ExecutionJournal(self.path, episode)
        self.addCleanup(j.close)
        return j

    def test_lifecycle_and_links_survive_restart(self):
        j = self.journal()
        e = CommandExecutor(journal=j)
        with policy_scope(60, {'policy_request_id': 'p1', 'tool_call_id': 't1'}):
            result = RobotClient(e).call('move', {'position': [1, 2, 3]}, lambda: {'measured': 3}, command_id='c1')
        self.assertEqual(result, {'measured': 3})
        kinds = [r[0] for r in j.db.execute('SELECT kind FROM events WHERE command_id="c1" ORDER BY seq')]
        self.assertEqual(kinds, ['request_prepared', 'accepted', 'running', 'terminal'])
        j.close()
        e2 = CommandExecutor(journal=self.journal())
        status = e2.status('c1')
        self.assertEqual(status['result'], result)
        self.assertEqual(status['links']['policy_request_id'], 'p1')
        with self.assertRaises(RecoveryRequired):
            RobotClient(e2).call('move', {'position': [1, 2, 3]}, lambda: self.fail('replayed'), command_id='c1')

    def test_queued_recovered_as_not_started(self):
        j = self.journal()
        CommandExecutor(journal=j).submit('move', {}, lambda: None, command_id='q')
        j.close()
        e = CommandExecutor(journal=self.journal())
        self.assertEqual(e.status('q')['state'], 'not_started')
        self.assertFalse(e.status('q')['outcome_unknown'])
        with self.assertRaises(RecoveryRequired):
            e.run('q')

    def test_prepared_request_is_not_an_executed_command(self):
        j = self.journal()
        j.event('request_prepared', {'command_id': 'p'}, 'p')
        self.assertEqual(j.records(), [])

    def test_real_process_death_after_effect_prevents_replay(self):
        marker = Path(self.tmp.name) / 'physical_effect.txt'
        script = '''
import os, sys
from embodied_cap_harness.runtime.execution_journal import ExecutionJournal
from embodied_cap_harness.runtime.command_executor import CommandExecutor
j = ExecutionJournal(sys.argv[1], 'episode-1')
e = CommandExecutor(journal=j)
def effect():
    with open(sys.argv[2], 'w') as f:
        f.write('one effect'); f.flush(); os.fsync(f.fileno())
    os._exit(73)
cid = e.submit('move', {}, effect, command_id='crash')
e.run(cid)
'''
        child = subprocess.run([sys.executable, '-c', script, str(self.path), str(marker)],
                               capture_output=True, timeout=20)
        self.assertEqual(child.returncode, 73, child.stderr.decode(errors='replace'))
        self.assertEqual(marker.read_text(), 'one effect')
        e = CommandExecutor(journal=self.journal())
        self.assertEqual(e.status('crash')['state'], 'interrupted')
        self.assertTrue(e.status('crash')['outcome_unknown'])
        with self.assertRaises(RecoveryRequired):
            e.submit('move', {}, lambda: self.fail('new motion'), command_id='new')
        with self.assertRaises(RecoveryRequired):
            e.run('crash')

    def test_second_owner_is_rejected(self):
        self.journal()
        with self.assertRaises(OSError):
            ExecutionJournal(self.path, 'episode-1')

    def test_read_only_inspection_does_not_recover_live_owner(self):
        from scripts.inspect_execution_journal import inspect
        j = self.journal()
        e = CommandExecutor(journal=j)
        cid = e.submit('move', {}, lambda: None)
        self.assertEqual(inspect(self.path, cid)[0]['state'], 'queued')
        self.assertEqual(j.records()[0]['state'], 'queued')

    def test_real_process_death_at_accepted_and_after_terminal(self):
        for phase, expected in [('accepted', 'not_started'), ('terminal', 'succeeded')]:
            with self.subTest(phase=phase):
                path = Path(self.tmp.name) / (phase + '.sqlite3')
                script = '''
import os, sys
from embodied_cap_harness.runtime.execution_journal import ExecutionJournal
from embodied_cap_harness.runtime.command_executor import CommandExecutor
j = ExecutionJournal(sys.argv[1], 'episode-1')
e = CommandExecutor(journal=j)
cid = e.submit('move', {}, lambda: {'end_observation_id': 'after'}, command_id='c')
if sys.argv[2] == 'terminal':
    e.run(cid)
os._exit(74)
'''
                child = subprocess.run([sys.executable, '-c', script, str(path), phase],
                                       capture_output=True, timeout=20)
                self.assertEqual(child.returncode, 74, child.stderr.decode(errors='replace'))
                j = ExecutionJournal(path, 'episode-1')
                try:
                    e = CommandExecutor(journal=j)
                    self.assertEqual(e.status('c')['state'], expected)
                    with self.assertRaises(RecoveryRequired):
                        e.run('c')
                finally:
                    j.close()

    def test_wrong_episode_is_rejected(self):
        j = self.journal()
        j.close()
        with self.assertRaisesRegex(ValueError, 'episode_mismatch'):
            ExecutionJournal(self.path, 'other')

    def test_acceptance_write_failure_never_runs_action(self):
        j = self.journal()
        e = CommandExecutor(journal=j)
        with patch.object(j, 'put', side_effect=OSError('disk_fault')):
            with self.assertRaises(OSError):
                RobotClient(e).call('move', {}, lambda: self.fail('moved'))

    def test_running_write_failure_never_runs_action(self):
        j = self.journal()
        e = CommandExecutor(journal=j)
        cid = e.submit('move', {}, lambda: self.fail('moved'))
        with patch.object(j, 'put', side_effect=OSError('disk_fault')):
            with self.assertRaises(OSError):
                e.run(cid)
        with self.assertRaises(RecoveryRequired):
            e.run(cid)

    def test_terminal_write_failure_blocks_further_motion(self):
        j = self.journal()
        e = CommandExecutor(journal=j)
        effects = []
        cid = e.submit('move', {}, lambda: effects.append(1))
        original = j.put
        def write(record, fingerprint, kind):
            if kind == 'terminal':
                raise OSError('disk_fault')
            return original(record, fingerprint, kind)
        with patch.object(j, 'put', side_effect=write):
            with self.assertRaises(OSError):
                e.run(cid)
        self.assertEqual(effects, [1])
        with self.assertRaises(RecoveryRequired):
            e.run(cid)
        with self.assertRaises(RecoveryRequired):
            e.submit('move', {}, lambda: None)

    def test_policy_deadline_preserves_completed_motion(self):
        j = self.journal()
        e = CommandExecutor(journal=j)
        clock = [0.]
        effects = []
        def motion():
            effects.append(1)
            clock[0] = 2.
            return {'observed_after': 'frame-2'}
        with patch('embodied_cap_harness.runtime.policy_budget.time.monotonic', side_effect=lambda: clock[0]):
            with policy_scope(1, {'policy_request_id': 'p'}):
                with self.assertRaises(PolicyBudgetExceeded):
                    RobotClient(e).call('move', {}, motion, command_id='m')
                with self.assertRaises(PolicyBudgetExceeded):
                    RobotClient(e).call('move', {}, lambda: effects.append(2))
        self.assertEqual(effects, [1])
        self.assertEqual(e.status('m')['state'], 'succeeded')
        self.assertEqual(j.records()[0]['result'], {'observed_after': 'frame-2'})
        self.assertEqual(execution_links(), {})

    def test_primitive_result_is_serializable(self):
        from embodied_cap_harness.motion.primitives import PrimitiveResult
        from embodied_cap_harness.contracts.types import VerdictState
        j = self.journal()
        e = CommandExecutor(journal=j)
        RobotClient(e).call('move', {}, lambda: PrimitiveResult('move', VerdictState.HOLDS))
        self.assertEqual(j.records()[0]['result']['state'], 'holds')
