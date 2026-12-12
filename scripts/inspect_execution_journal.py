"""Inspect recorded outcomes without claiming ownership or changing recovery state."""
import argparse
import json
from pathlib import Path
import sqlite3
from contextlib import closing


def inspect(path, command_id=None):
    uri = Path(path).resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as db:
        if command_id is None:
            rows = db.execute('SELECT record FROM commands ORDER BY rowid')
        else:
            rows = db.execute('SELECT record FROM commands WHERE id=?', (command_id,))
        return [json.loads(row[0]) for row in rows]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('database')
    parser.add_argument('--command-id')
    args = parser.parse_args()
    print(json.dumps(inspect(args.database, args.command_id), indent=2))
