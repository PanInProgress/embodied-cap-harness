"""Real HTTP/child-process integration; no model or simulator dependency."""
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
import urllib.request
import urllib.error
from unittest.mock import patch

from embodied_cap_harness.runtime.http_service import ExecutionHTTPService
from embodied_cap_harness.runtime.python_policy import execute


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.owner = threading.get_ident()
        self.service = ExecutionHTTPService(lambda name, args, kwargs:
            self.calls.append((name, threading.get_ident())) or {'ok': True})
        self.addCleanup(self.service.close)

    def test_duplicate_conflict_busy_and_owner(self):
        p = dict(id='a', operation='move_base', args=[[0, 0, 0]], kwargs={})
        self.service.dispatch('/submit', p)
        self.service.dispatch('/submit', p)
        with self.assertRaisesRegex(ValueError, 'conflict'):
            self.service.dispatch('/submit', {**p, 'args': [[1, 0, 0]]})
        with self.assertRaisesRegex(RuntimeError, 'busy'):
            self.service.dispatch('/submit', {**p, 'id': 'b'})
        self.service.pump()
        self.service.dispatch('/submit', p)
        self.assertEqual(self.calls, [('move_base', self.owner)])
        self.assertEqual(self.service.dispatch('/status', {'id': 'a'})['state'], 'done')

    def test_real_http_authentication(self):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        request = urllib.request.Request(self.service.url + '/health', data=b'{}')
        with self.assertRaises(urllib.error.HTTPError) as caught:
            opener.open(request, timeout=2)
        self.assertEqual(caught.exception.code, 403)
        request.add_header('Authorization', 'Bearer ' + self.service.token)
        with opener.open(request, timeout=2) as response:
            self.assertFalse(json.load(response)['closed'])

    def test_cancel_before_execution_does_not_invoke_handler(self):
        self.service.dispatch('/submit', dict(id='a', operation='move_base'))
        self.service.dispatch('/cancel', {'id': 'a'})
        self.service.pump()
        self.assertEqual(self.calls, [])
        self.assertEqual(self.service.dispatch('/status', {'id': 'a'})['state'], 'fault')

    def test_unknown_operation_refused(self):
        with self.assertRaisesRegex(ValueError, 'unsupported'):
            self.service.dispatch('/submit', dict(id='a', operation='env.step'))

    def test_completed_request_survives_service_recreation_without_replay(self):
        from embodied_cap_harness.runtime.execution_journal import ExecutionJournal
        with tempfile.TemporaryDirectory() as folder:
            j = ExecutionJournal(Path(folder) / 'j.sqlite3', 'episode')
            first = ExecutionHTTPService(lambda *args: {'ok': True}, j)
            p = dict(id='durable', operation='move_base')
            try:
                first.dispatch('/submit', p)
                first.pump()
            finally:
                first.close()
            second = ExecutionHTTPService(lambda *args: self.fail('replayed'), j)
            try:
                result = second.dispatch('/submit', p)
                self.assertEqual(result['state'], 'done')
                self.assertFalse(second.pump(timeout=.01))
            finally:
                second.close()
                j.close()

    def test_uncertain_transport_blocks_requests_after_service_recreation(self):
        from embodied_cap_harness.runtime.execution_journal import ExecutionJournal
        with tempfile.TemporaryDirectory() as folder:
            j = ExecutionJournal(Path(folder) / 'j.sqlite3', 'episode')
            j.event('transport_accepted', dict(id='old', operation='move_base'), 'old')
            service = ExecutionHTTPService(lambda *args: self.fail('replayed'), j)
            try:
                self.assertEqual(service.dispatch('/status', {'id': 'old'})['state'], 'unknown')
                with self.assertRaisesRegex(RuntimeError, 'outcome_unknown'):
                    service.dispatch('/submit', dict(id='new', operation='move_base'))
            finally:
                service.close()
                j.close()

    def test_running_status_and_cancel_remain_responsive(self):
        from embodied_cap_harness.runtime.command_executor import command_checkpoint
        entered = threading.Event()
        inspected = []
        def work(name, args, kwargs):
            entered.set()
            for _ in range(500):
                command_checkpoint()
                __import__('time').sleep(.005)
            self.fail('cancel never reached owner')
        self.service.handler = work
        self.service.dispatch('/submit', dict(id='a', operation='move_base'))
        def client():
            if entered.wait(timeout=2):
                inspected.append(self.service.dispatch('/status', {'id': 'a'})['state'])
                self.service.dispatch('/cancel', {'id': 'a'})
        thread = threading.Thread(target=client)
        thread.start()
        self.service.pump()
        thread.join(timeout=2)
        self.assertEqual(inspected, ['running'])
        self.assertEqual(self.service.dispatch('/status', {'id': 'a'})['error']['type'], 'CommandStopped')

    def test_dead_worker_prevents_queued_motion(self):
        self.service.guard = lambda: False
        self.service.dispatch('/submit', dict(id='a', operation='move_base'))
        self.service.pump()
        self.assertEqual(self.calls, [])
        self.assertEqual(self.service.dispatch('/status', {'id': 'a'})['state'], 'fault')


class IsolatedTests(unittest.TestCase):
    def api(self):
        return SimpleNamespace(ctx=SimpleNamespace(motion_events=[]), node_inputs=lambda: {'n': 7})

    def test_real_child_calls_http_and_returns_policy(self):
        outcome = execute('def run(api):\n    x = api.node_inputs()\n    return {"status":"done", "outputs":{"n":x.n}}', self.api(), isolated=True)
        self.assertEqual(outcome['outputs']['n'], 7)

    def test_child_loop_budget_is_structured(self):
        outcome = execute('def run(api):\n    while True:\n        pass', self.api(), isolated=True)
        self.assertEqual(outcome['reason_code'], 'policy_budget_exhausted')

    def test_child_cannot_receive_model_key(self):
        import subprocess
        original = subprocess.Popen
        captured = []
        def start(*args, **kwargs):
            captured.append(kwargs['env'])
            return original(*args, **kwargs)
        with patch.dict(os.environ, {'DASHSCOPE_API_KEY': 'test-private-value'}), patch(
                'embodied_cap_harness.runtime.isolated_policy.subprocess.Popen', side_effect=start):
            execute('def run(api):\n    return {"status":"done"}', self.api(), isolated=True)
        self.assertNotIn('DASHSCOPE_API_KEY', captured[0])

    def test_motion_is_executed_on_parent_owner(self):
        from embodied_cap_harness.motion.primitives import PrimitiveResult
        from embodied_cap_harness.contracts.types import VerdictState
        api = self.api()
        owner = threading.get_ident()
        threads = []
        api.active_node_type = 'act'
        api.candidates, api.unknown_paths = {}, {}
        api.invoke = lambda node, name, args, attempt, action: action()
        def move_base(target_pose):
            threads.append(threading.get_ident())
            return PrimitiveResult('move_base', VerdictState.HOLDS)
        api.move_base = move_base
        outcome = execute('def run(api):\n    r = api.move_base([0,0,0])\n    return {"status":"done", "outputs":{"ok":r.ok}}', api, isolated=True)
        self.assertTrue(outcome['outputs']['ok'])
        self.assertEqual(threads, [owner])

    def test_worker_pid_is_distinct_and_child_is_reaped(self):
        from embodied_cap_harness.runtime.execution_journal import ExecutionJournal
        with tempfile.TemporaryDirectory() as folder:
            j = ExecutionJournal(Path(folder) / 'journal.sqlite3', 'episode')
            try:
                api = self.api()
                api.execution_journal = j
                execute('def run(api):\n    return {"status":"done"}', api, isolated=True)
                row = j.db.execute("SELECT payload FROM events WHERE kind='policy_worker_started'").fetchone()
                pid = json.loads(row[0])['pid']
                self.assertNotEqual(pid, os.getpid())
                if os.name == 'posix':
                    self.assertFalse(Path('/proc', str(pid)).exists())
            finally:
                j.close()
