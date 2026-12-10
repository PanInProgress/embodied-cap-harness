"""Generated-code child: public SDK over HTTP, no environment object or API key."""
import json
import sys
import time
import urllib.error
import urllib.request
from uuid import uuid4

from embodied_cap_harness.runtime.python_policy import (
    POLICY_BUILTINS, validate, public_record, CapabilityUnavailable, PolicyContractError)
from embodied_cap_harness.runtime.policy_budget import policy_scope, policy_checkpoint, PolicyBudgetExceeded
from embodied_cap_harness.runtime.http_service import OPERATIONS


class RemoteAPI:
    def __init__(self, url, token, public_operations=None):
        self.url, self.token = url, token
        self.operations = OPERATIONS if public_operations is None else frozenset(public_operations)
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(self, path, data):
        request = urllib.request.Request(self.url + path, data=json.dumps(data, allow_nan=False).encode(),
            headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + self.token})
        try:
            with self.http.open(request, timeout=15) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            raise RuntimeError('HTTP request rejected: ' + error.read().decode(errors='replace')) from None

    def __dir__(self):
        return sorted(op for op in self.operations if op != 'workbench')

    def __getattr__(self, name):
        if name not in self.operations:
            avail = ', '.join(sorted(op for op in self.operations if op != 'workbench'))
            raise AttributeError(f'unsupported api.{name}; available: {avail}')
        def call(*args, **kwargs):
            policy_checkpoint()
            rid = uuid4().hex
            payload = dict(id=rid, operation=name, args=list(args), kwargs=kwargs)
            # A lost acknowledgement is retried with the SAME ID, never a new motion.
            last = None
            for _ in range(3):
                try:
                    record = self.request('/submit', payload)
                    break
                except (OSError, urllib.error.URLError) as error:
                    last = error
            else:
                raise RuntimeError(f'outcome_unknown:{rid}:{last}')
            while record['state'] in ('queued', 'running'):
                time.sleep(.02)
                record = self.request('/status', {'id': rid})
            if record['error']:
                error = record['error']
                kind = {'CapabilityUnavailable': CapabilityUnavailable,
                        'PolicyContractError': PolicyContractError,
                        'ValueError': ValueError,'EvidenceDiagnostic':ValueError,'ContractDiagnostic':ValueError}.get(error['type'], RuntimeError)
                fault=kind(error['message']);fault.diagnostic=error.get('diagnostic')
                raise fault
            policy_checkpoint()
            return public_record(record['result'])
        return call


def main():
    request = json.load(sys.stdin)
    validate(request['source'])
    if sys.platform == 'linux':
        import ctypes
        import os
        import resource
        import signal
        # Worker death follows supervisor death; these limits do not replace an OS sandbox.
        parent = os.getppid()
        if ctypes.CDLL(None).prctl(1, signal.SIGKILL) != 0 or os.getppid() != parent or parent == 1:
            raise RuntimeError('parent_supervision_unavailable')
        resource.setrlimit(resource.RLIMIT_FSIZE, (4 * 1024**2, 4 * 1024**2))
        resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
        resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
        cpu = max(1, int(request['seconds']) + 5)
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
    namespace = {'__builtins__': dict(POLICY_BUILTINS)}
    budget = [30000]
    def trace(frame, event, arg):
        if frame.f_code.co_filename != 'model_policy.py':
            return None
        budget[0] -= 1
        policy_checkpoint()
        if budget[0] < 0:
            raise PolicyBudgetExceeded('policy_instruction_budget_exhausted')
        return trace
    try:
        with policy_scope(request['seconds'], {}):
            sys.settrace(trace)
            exec(compile(request['source'], 'model_policy.py', 'exec'), namespace)
            result = namespace['run'](RemoteAPI(request['url'], request['token']))
        response = {'result': result}
    except BaseException as error:
        response = {'error': {'type': type(error).__name__, 'message': str(error)}}
    finally:
        sys.settrace(None)
    sys.stdout.write(json.dumps(response, allow_nan=False))
    sys.stdout.flush()


if __name__ == '__main__':
    main()
