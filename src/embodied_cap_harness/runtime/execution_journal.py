"""Single-owner SQLite execution journal. Never replays physical commands."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
from enum import Enum
import json
from pathlib import Path
import sqlite3
import threading
import time


def json_value(value):
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return asdict(value)
    if type(value).__module__.startswith('numpy') and hasattr(value, 'tolist'):
        return value.tolist()
    raise TypeError(f'Unsupported journal value: {type(value).__name__}')


def encode(value):
    return json.dumps(value, default=json_value, sort_keys=True, allow_nan=False)


class ExecutionJournal:
    """One database per episode; FULL commits precede physical execution.

    An advisory OS lock prevents a second owner from treating live commands as
    crashed. The lock file is retained; closing or process death releases it.
    Database recovery is evidence recovery, never environment recovery.
    """

    def __init__(self, path, episode_id):
        self.episode_id = episode_id
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._file = open(str(self.path) + '.lock', 'a+b')
        self.db = None
        try:
            if self._file.seek(0, 2) == 0:
                self._file.write(b'0')
                self._file.flush()
            self._file.seek(0)
            if __import__('os').name == 'nt':
                import msvcrt
                msvcrt.locking(self._file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.db = sqlite3.connect(self.path, check_same_thread=False)
            self.db.row_factory = sqlite3.Row
            self.db.execute('PRAGMA journal_mode=DELETE')
            self.db.execute('PRAGMA synchronous=FULL')
            self.db.executescript('''
                CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS commands(
                    id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, record TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS events(
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, command_id TEXT,
                    kind TEXT NOT NULL, monotonic REAL NOT NULL, wall REAL NOT NULL,
                    payload TEXT NOT NULL);
            ''')
            with self.db:
                self.db.execute("INSERT OR IGNORE INTO metadata VALUES('episode_id', ?)", (episode_id,))
                stored = self.db.execute("SELECT value FROM metadata WHERE key='episode_id'").fetchone()[0]
                if stored != episode_id:
                    raise ValueError('journal_episode_mismatch')
            for row in self.records():
                if row['state'] in ('queued', 'running'):
                    running = row['state'] == 'running'
                    row.update(state='interrupted' if running else 'not_started',
                               reason='owner_lost_outcome_unknown' if running else 'owner_lost_before_start',
                               outcome_unknown=running)
                    self.put(row, row['fingerprint'], 'owner_recovered')
            self.event('journal_opened', {'episode_id': episode_id, 'schema': 1})
        except BaseException:
            self.close()
            raise

    def event(self, kind, payload, command_id=None):
        data = encode(payload)
        with self._lock, self.db:
            self.db.execute('INSERT INTO events(command_id,kind,monotonic,wall,payload) VALUES(?,?,?,?,?)',
                            (command_id, kind, time.monotonic(), time.time(), data))

    def put(self, record, fingerprint, event):
        data = encode({**record, 'fingerprint': fingerprint})
        with self._lock, self.db:
            self.db.execute('INSERT INTO commands VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET record=excluded.record',
                            (record['command_id'], fingerprint, data))
            self.db.execute('INSERT INTO events(command_id,kind,monotonic,wall,payload) VALUES(?,?,?,?,?)',
                            (record['command_id'], event, time.monotonic(), time.time(), data))

    def records(self):
        with self._lock:
            return [json.loads(row[0]) for row in self.db.execute('SELECT record FROM commands')]

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None
        if not self._file.closed:
            self._file.close()

