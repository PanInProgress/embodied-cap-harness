"""Supervise a policy child while pumping execution on the environment owner."""
from dataclasses import is_dataclass, asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from embodied_cap_harness.runtime.http_service import ExecutionHTTPService
from embodied_cap_harness.runtime.python_policy import CapabilityUnavailable, PolicyContractError
from embodied_cap_harness.runtime.policy_budget import PolicyBudgetExceeded, execution_links


def run_isolated(source, facade):
    api = facade._api
    journal = getattr(api, 'execution_journal', None)
    def handle(operation, args, kwargs):
        result = getattr(facade, operation)(*args, **kwargs)
        if is_dataclass(result):
            return dict(asdict(result), ok=getattr(result, 'ok', False))
        return result
    service = ExecutionHTTPService(handle, journal)
    seconds = float(os.environ.get('HARNESS_POLICY_MAX_SECONDS', '300'))
    grace = float(os.environ.get('HARNESS_POLICY_MOTION_GRACE_SECONDS', '180'))
    if not 0 < grace <= 3600:
        service.close()
        raise ValueError('invalid_policy_motion_grace')
    proc = None
    try:
        with tempfile.TemporaryDirectory(prefix='harness-policy-') as folder:
            root = str(Path(__file__).resolve().parents[2])
            env = {k: os.environ[k] for k in ('PATH', 'SYSTEMROOT', 'WINDIR', 'LANG') if k in os.environ}
            env.update(PYTHONPATH=root, PYTHONNOUSERSITE='1', PYTHONSAFEPATH='1',
                       HOME=folder, TMPDIR=folder, TEMP=folder, TMP=folder,
                       NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost')
            with open(Path(folder) / 'stdout.json', 'w+b') as output, open(Path(folder) / 'stderr.log', 'w+b') as errors:
                proc = subprocess.Popen([sys.executable, '-s', '-m', 'embodied_cap_harness.runtime.policy_worker'],
                    stdin=subprocess.PIPE, stdout=output, stderr=errors, cwd=folder, env=env)
                if journal:
                    journal.event('policy_worker_started', {'pid': proc.pid, 'links': execution_links(), 'transport': 'loopback_http',
                                                          'isolation': 'process_and_public_api;not_os_sandbox'})
                proc.stdin.write(json.dumps(dict(source=source, seconds=seconds,
                    url=service.url, token=service.token)).encode())
                proc.stdin.close()
                deadline = time.monotonic() + seconds + grace
                service.guard = lambda: proc.poll() is None and time.monotonic() < deadline
                while proc.poll() is None:
                    if time.monotonic() >= deadline:
                        service.cancel_active()
                        raise RuntimeError('policy_worker_deadline; active outcomes require review')
                    service.pump()
                if service.active is not None:
                    service.cancel_active()
                    raise RuntimeError('policy_worker_exited_with_pending_request; no replay')
                output.seek(0)
                data = output.read(1_000_001)
                if len(data) > 1_000_000:
                    raise RuntimeError('policy_worker_output_too_large')
                if proc.returncode != 0:
                    raise RuntimeError(f'policy_worker_exit:{proc.returncode}; no replay')
                response = json.loads(data)
                if 'error' in response:
                    error = response['error']
                    kind = {'PolicyBudgetExceeded': PolicyBudgetExceeded,
                            'CapabilityUnavailable': CapabilityUnavailable,
                            'PolicyContractError': PolicyContractError,
                            'ValueError': ValueError}.get(error['type'], RuntimeError)
                    raise kind(error['message'])
                return response['result']
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        service.close()
