"""Load the user-authorized private project configuration without logging it."""
import os
from pathlib import Path
from contextvars import ContextVar
from contextlib import contextmanager

_temporary_key = ContextVar('temporary_model_key', default=None)


@contextmanager
def temporary_model_key(value):
    """Explicitly authorized process-memory credential; never put it in child env."""
    if not isinstance(value,str) or not value.strip():
        raise ValueError('empty temporary model credential')
    token=_temporary_key.set(value.strip())
    try:yield
    finally:_temporary_key.reset(token)


def model_key():
    temporary=_temporary_key.get()
    if temporary:return temporary
    existing = os.environ.get('DASHSCOPE_API_KEY', '').strip()
    if existing:
        return existing
    root = Path(__file__).resolve().parents[3]
    path = root / '.secrets' / 'dashscope.env'
    if path.exists():
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            name, sep, value = line.partition('=')
            if sep and name.strip() == 'DASHSCOPE_API_KEY' and value.strip():
                return value.strip()
    raise RuntimeError('model credential unavailable at authorized .secrets/dashscope.env')
