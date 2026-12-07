"""In-process command lifecycle; execution remains on the simulator owner thread."""
from __future__ import annotations

from contextvars import ContextVar
from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import threading
import time
from uuid import uuid4


class CommandStopped(RuntimeError):
    pass


class RecoveryRequired(RuntimeError):
    """Recorded commands are queryable, but never automatically replayed."""


_checkpoint = ContextVar('command_checkpoint', default=None)
_external_check = ContextVar('external_command_check', default=None)


@contextmanager
def external_command_scope(check):
    token = _external_check.set(check)
    try:
        yield
    finally:
        _external_check.reset(token)


def command_checkpoint():
    external = _external_check.get()
    if external is not None:
        external()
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
    links: dict = field(default_factory=dict)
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
    With a journal, command states are durable. Recovery never replays actions
    or assumes that a simulator survived process death. This is not RPC.
    """

    def __init__(self, episode_id=None, step_count=lambda: 0, journal=None):
        self.episode_id = episode_id or (journal.episode_id if journal else uuid4().hex)
        if journal is not None and journal.episode_id != self.episode_id:
            raise ValueError('journal_episode_mismatch')
        self._step_count = step_count
        self._owner = threading.get_ident()
        self._lock = threading.RLock()
        self._commands = {}
        self._active = None
        self.journal = journal
        self._recovered = {r['command_id']: r for r in journal.records()} if journal else {}
        if any(r['episode_id'] != self.episode_id for r in self._recovered.values()):
            raise ValueError('journal_episode_mismatch')
        self._uncertain = any(r.get('outcome_unknown') for r in self._recovered.values())

    def _persist(self, cid, kind):
        if self.journal is not None:
            c = self._commands[cid]
            self.journal.put({**self.status(cid), 'parameters': c.parameters,
                              'result': c.result, 'outcome_unknown': c.state == 'interrupted'},
                             c.fingerprint, kind)

    def submit(self, operation, parameters, action, *, command_id=None, timeout_s=None):
        from embodied_cap_harness.runtime.policy_budget import policy_checkpoint, execution_links
        policy_checkpoint()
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
            if cid in self._recovered:
                if self._recovered[cid]['fingerprint'] != payload:
                    raise ValueError('command_id_conflict')
                return cid
            existing = self._commands.get(cid)
            if existing is not None:
                if existing.fingerprint != payload:
                    raise ValueError('command_id_conflict')
                return cid
            if self._uncertain:
                raise RecoveryRequired('prior_command_outcome_unknown; review and start a new episode')
            if self._active is not None:
                raise RuntimeError('executor_busy')
            self._commands[cid] = _Command(payload, operation, normalized,
                                           action, timeout_s)
            self._commands[cid].links = execution_links()
            try:
                self._persist(cid, 'accepted')
            except BaseException:
                del self._commands[cid]
                raise
            self._active = cid
        return cid

    def status(self, command_id):
        with self._lock:
            if command_id in self._recovered:
                from copy import deepcopy
                return deepcopy(self._recovered[command_id])
            c = self._commands[command_id]
            return dict(episode_id=self.episode_id, command_id=command_id,
                        operation=c.operation, state=c.state,
                        cancel_requested=c.cancel_requested, reason=c.reason,
                        steps=c.steps, partial_execution=c.partial_execution,
                        started=c.started, ended=c.ended, links=dict(c.links))

    def cancel(self, command_id):
        with self._lock:
            if command_id in self._recovered:
                raise RecoveryRequired('recorded_command_cannot_be_cancelled')
            c = self._commands[command_id]
            if c.state in ('queued', 'running'):
                c.cancel_requested = True
                self._persist(command_id, 'cancel_requested')
            if c.state == 'queued':
                c.state, c.reason, c.ended = 'cancelled', 'cancel_requested', time.monotonic()
                c.action = None
                self._persist(command_id, 'terminal')
                self._active = None
            return self.status(command_id)

    def run(self, command_id):
        if threading.get_ident() != self._owner:
            raise RuntimeError('simulator_owner_thread_required')
        with self._lock:
            if command_id in self._recovered:
                raise RecoveryRequired('recorded_command_not_replayed; query status for evidence')
            if self._uncertain:
                raise RecoveryRequired('executor_outcome_unknown; execution blocked')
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
            try:
                self._persist(command_id, 'running')
            except BaseException:
                self._uncertain = True
                raise
        start = self._step_count()

        def check():
            with self._lock:
                c.steps = self._step_count()-start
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
                if c.state == 'interrupted':
                    self._uncertain = True
                c.ended = time.monotonic()
                c.action = None
                try:
                    self._persist(command_id, 'terminal')
                except BaseException:
                    self._uncertain = True
                    c.state, c.reason = 'interrupted', 'terminal_persistence_failed_outcome_unknown'
                    raise
                finally:
                    self._active = None

