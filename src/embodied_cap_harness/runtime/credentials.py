"""Load the user-authorized private project configuration without logging it."""
import os
from pathlib import Path


def model_key():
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
