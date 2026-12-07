"""In-process command lifecycle; execution remains on the simulator owner thread."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
import json
import threading
import time
from uuid import uuid4


class CommandStopped(RuntimeError):
    pass


_checkpoint = ContextVar('command_checkpoint', default=None)


def command_checkpoint():
    check = _checkpoint.get()
    if check is not None:
        check()


def _json_default(value):
    if type(value).__module__.startswith('numpy') and hasattr(value, 'tolist'):
        return value.tolist()
    raise TypeError('Command parameters must be JSON values')


@dataclass
class _Command:
    fingerprint: str
    operation: str
    parameters: dict
    action: object
    timeout_s: float | None
    state: str = 'queued'
    cancel_requested: bool = False
    result: object = None
    error: BaseException | None = None
    reason: str = ''
    steps: int = 0
    partial_execution: bool = False
    started: float | None = None
    ended: float | None = None


class CommandExecutor:
    """One reserved command per episode. No worker thread touches the simulator.

    submit reserves an ID; run is called by its owner. Status/cancel may be
    called from other threads. Completed IDs remain available for deduplication.
    This is intentionally an in-memory lifecycle, not crash recovery or RPC.
    """

    def __init__(self, episode_id=None, step_count=lambda: 0):
        self.episode_id = episode_id or uuid4().hex
        self._step_count = step_count
        self._owner = threading.get_ident()
        self._lock = threading.RLock()
        self._commands = {}
        self._active = None

    def submit(self, operation, parameters, action, *, command_id=None, timeout_s=None):
        if not isinstance(operation, str) or not operation or not callable(action):
            raise ValueError('Invalid operation or action')
        if timeout_s is not None:
            import math
            if not math.isfinite(timeout_s) or timeout_s <= 0:
                raise ValueError('timeout_s must be positive and finite')
        payload = json.dumps(dict(operation=operation, parameters=parameters,
                                  timeout_s=timeout_s), sort_keys=True,
                             allow_nan=False, default=_json_default)
        normalized = json.loads(payload)['parameters']
        if not isinstance(normalized, dict):
            raise ValueError('parameters must be an object')
        cid = command_id or uuid4().hex
        if not isinstance(cid, str) or not cid:
            raise ValueError('Invalid command ID')
        with self._lock:
            existing = self._commands.get(cid)
            if existing is not None:
                if existing.fingerprint != payload:
                    raise ValueError('command_id_conflict')
                return cid
            if self._active is not None:
                raise RuntimeError('executor_busy')
            self._commands[cid] = _Command(payload, operation, normalized,
                                           action, timeout_s)
            self._active = cid
        return cid

    def status(self, command_id):
        with self._lock:
            c = self._commands[command_id]
            return dict(episode_id=self.episode_id, command_id=command_id,
                        operation=c.operation, state=c.state,
                        cancel_requested=c.cancel_requested, reason=c.reason,
                        steps=c.steps, partial_execution=c.partial_execution,
                        started=c.started, ended=c.ended)

    def cancel(self, command_id):
        with self._lock:
            c = self._commands[command_id]
            if c.state in ('queued', 'running'):
                c.cancel_requested = True
            if c.state == 'queued':
                c.state, c.reason, c.ended = 'cancelled', 'cancel_requested', time.monotonic()
                c.action = None
                self._active = None
            return self.status(command_id)

    def run(self, command_id):
        if threading.get_ident() != self._owner:
            raise RuntimeError('simulator_owner_thread_required')
        with self._lock:
            c = self._commands[command_id]
            if c.state in ('succeeded', 'failed', 'cancelled', 'interrupted'):
                if c.error is not None:
                    raise c.error
                if c.state == 'cancelled':
                    raise CommandStopped(c.reason)
                return c.result
            if c.state != 'queued':
                raise RuntimeError('command_already_running')
            c.state, c.started = 'running', time.monotonic()
        start = self._step_count()

        def check():
            with self._lock:
                if c.cancel_requested:
                    raise CommandStopped('cancel_requested')
                if c.timeout_s is not None and time.monotonic()-c.started >= c.timeout_s:
                    raise CommandStopped('execution_timeout')

        token = _checkpoint.set(check)
        try:
            check()
            result = c.action()
            check()
            with self._lock:
                c.result = result
                c.state = 'succeeded' if getattr(result, 'ok', True) else 'failed'
                c.reason = getattr(result, 'reason', '')
            return result
        except BaseException as error:
            with self._lock:
                c.error, c.reason = error, str(error)
                c.state = ('cancelled' if isinstance(error, CommandStopped) else
                           'failed' if isinstance(error, Exception) else 'interrupted')
            raise
        finally:
            _checkpoint.reset(token)
            with self._lock:
                c.steps = self._step_count()-start
                c.partial_execution = bool(c.steps and c.state != 'succeeded')
                c.ended = time.monotonic()
                c.action = None
                self._active = None

