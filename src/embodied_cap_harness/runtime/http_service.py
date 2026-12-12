"""Authenticated loopback API; only pump() on the owner thread invokes handlers."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import queue
import secrets
import threading
import time

from embodied_cap_harness.runtime.execution_journal import encode


OPERATIONS = frozenset('workbench move_arm set_eef_orientation set_gripper move_base move_torso compliant_contact verify_effect check_success contact_status observe capture_view search_state find_target resolve_target node_output node_inputs request_target target_result wait_target target_state verify_recovery'.split())


class ExecutionHTTPService:
    def __init__(self, handler, journal=None):
        self.handler, self.journal = handler, journal
        self.token = secrets.token_urlsafe(32)
        self.owner = threading.get_ident()
        self.lock = threading.RLock()
        self.jobs = queue.Queue()
        self.records = {}
        self.active = None
        self.unresolved = False
        if journal:
            rows = journal.db.execute("SELECT command_id,kind,payload FROM events WHERE kind LIKE 'transport_%' ORDER BY seq")
            for rid, kind, data in rows:
                payload = json.loads(data)
                if kind == 'transport_accepted':
                    self.records[rid] = dict(id=rid, state='unknown', request=payload,
                        fingerprint=hashlib.sha256(encode(payload).encode()).hexdigest(),
                        cancel=threading.Event(), result=None,
                        error={'type': 'RecoveryRequired', 'message': 'transport_outcome_unknown; no replay'})
                elif rid in self.records and kind == 'transport_terminal':
                    self.records[rid].update(state='done', result=payload['result'], error=None)
                elif rid in self.records and kind == 'transport_fault':
                    self.records[rid].update(state='fault', error=payload)
            self.unresolved = any(r['state'] == 'unknown' for r in self.records.values())
        self.closed = False
        self.guard = lambda: True
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                try:
                    if self.headers.get('Authorization') != 'Bearer ' + outer.token:
                        self.send_error(403)
                        return
                    n = int(self.headers.get('Content-Length', 0))
                    if not 0 < n <= 1_000_000:
                        raise ValueError('invalid_request_size')
                    payload = json.loads(self.rfile.read(n))
                    result = outer.dispatch(self.path, payload)
                    data = encode(result).encode('utf-8')
                    status = 200
                except Exception as error:
                    data = encode({'error': str(error)}).encode()
                    status = 400
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.http = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.http.daemon_threads = True
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()
        self.url = 'http://127.0.0.1:' + str(self.http.server_port)

    def dispatch(self, path, payload):
        if not isinstance(payload, dict):
            raise ValueError('expected_object')
        if path == '/health':
            return {'closed': self.closed, 'owner_thread': self.owner}
        rid = payload.get('id')
        if not isinstance(rid, str) or not 1 <= len(rid) <= 128:
            raise ValueError('invalid_request_id')
        with self.lock:
            if self.closed:
                raise RuntimeError('service_closed')
            if path == '/submit':
                operation = payload.get('operation')
                if operation not in OPERATIONS:
                    raise ValueError('unsupported_operation')
                if not isinstance(payload.get('args', []), list) or not isinstance(payload.get('kwargs', {}), dict):
                    raise ValueError('invalid_arguments')
                fingerprint = hashlib.sha256(encode(payload).encode()).hexdigest()
                if rid in self.records:
                    if self.records[rid]['fingerprint'] != fingerprint:
                        raise ValueError('request_id_conflict')
                else:
                    if self.unresolved:
                        raise RuntimeError('prior_transport_outcome_unknown; no new requests')
                    if self.active is not None:
                        raise RuntimeError('service_busy')
                    if self.journal:
                        self.journal.event('transport_accepted', payload, rid)
                    self.records[rid] = dict(id=rid, state='queued', request=payload,
                        fingerprint=fingerprint, cancel=threading.Event(), result=None, error=None)
                    self.active = rid
                    self.jobs.put(rid)
            elif path == '/cancel':
                self.records[rid]['cancel'].set()
                if self.journal:
                    self.journal.event('transport_cancel_requested', {'id': rid}, rid)
            elif path != '/status':
                raise ValueError('unknown_endpoint')
            record = self.records[rid]
            return {key: record[key] for key in ('id', 'state', 'result', 'error')}

    def pump(self, timeout=.05):
        if threading.get_ident() != self.owner:
            raise RuntimeError('environment_owner_thread_required')
        try:
            rid = self.jobs.get(timeout=timeout)
        except queue.Empty:
            return False
        r = self.records[rid]
        from embodied_cap_harness.runtime.command_executor import external_command_scope, CommandStopped
        from embodied_cap_harness.runtime.policy_budget import link_scope
        def check():
            if not self.guard():
                raise CommandStopped('policy_worker_unavailable_or_deadline')
            if r['cancel'].is_set():
                raise CommandStopped('transport_cancel_requested')
        try:
            with self.lock:
                r['state'] = 'running'
            if self.journal:
                self.journal.event('transport_running', {'id': rid}, rid)
            check()
            with external_command_scope(check), link_scope({'transport_request_id': rid}):
                result = self.handler(r['request']['operation'], r['request'].get('args', []),
                                      r['request'].get('kwargs', {}))
            # Normalize before publishing; never send live objects over the wire.
            result = json.loads(encode(result))
            if self.journal:
                self.journal.event('transport_terminal', {'result': result}, rid)
            with self.lock:
                r.update(state='done', result=result)
        except BaseException as error:
            with self.lock:
                r.update(state='fault', error={'type': type(error).__name__, 'message': str(error),
                    'diagnostic':getattr(error,'diagnostic',None)})
            if self.journal:
                self.journal.event('transport_fault', r['error'], rid)
            if not isinstance(error, Exception):
                raise
        finally:
            with self.lock:
                self.active = None
        return True

    def cancel_active(self):
        with self.lock:
            if self.active:
                self.records[self.active]['cancel'].set()

    def close(self):
        self.cancel_active()
        self.closed = True
        self.http.shutdown()
        self.http.server_close()
        self.thread.join(timeout=2)
