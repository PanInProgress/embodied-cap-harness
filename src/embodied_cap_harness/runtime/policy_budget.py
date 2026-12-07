"""Policy computation budget, distinct from motion deadlines and cancellation."""
from contextlib import contextmanager
from contextvars import ContextVar
import math
import time


class PolicyBudgetExceeded(BaseException):
    """Cannot be swallowed by generated code's except Exception."""


_budget = ContextVar('policy_budget', default=None)
_links = ContextVar('execution_links', default=None)


def execution_links():
    return dict(_links.get() or {})


@contextmanager
def link_scope(links):
    token = _links.set({**execution_links(), **links})
    try:
        yield
    finally:
        _links.reset(token)


def policy_checkpoint():
    deadline = _budget.get()
    if deadline is not None and time.monotonic() >= deadline:
        raise PolicyBudgetExceeded('policy_deadline_reached; no new command submitted')


@contextmanager
def policy_scope(seconds, links):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('policy budget must be positive and finite')
    budget_token = _budget.set(time.monotonic() + seconds)
    links_token = _links.set(dict(links))
    try:
        yield
    finally:
        _links.reset(links_token)
        _budget.reset(budget_token)
