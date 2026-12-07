"""Read-only M0 inventory; no simulator, model API, or environment secrets."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import subprocess


def audit(root):
    root = Path(root)
    patterns = {
        'environment_step': r'\b(?:self\.)?env\.(?:step|take_action)\(',
        'environment_state': r'\benv\.(?:sim|robots|_get_observations|_check_success)',
        'world_mutation': r'\b(?:self\.)?world\.(?:ingest|record_\w+|save)\(',
        'task_graph_mutation': r'\bgraph\.(?:apply|complete|record|update)\(',
        'generated_python': r'\bexec\(',
    }
    matches = []
    hashes = {}
    for path in sorted((root / 'src').rglob('*.py')):
        relative = path.relative_to(root).as_posix()
        data = path.read_bytes()
        hashes[relative] = hashlib.sha256(data).hexdigest()
        for line, text in enumerate(data.decode('utf-8').splitlines(), 1):
            for category, pattern in patterns.items():
                if re.search(pattern, text):
                    matches.append(dict(path=relative, line=line, category=category))
    versions = {}
    for package in ('numpy', 'mujoco', 'robosuite', 'scipy', 'imageio'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    git = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'],
                         capture_output=True, text=True)
    return dict(schema=1, python=platform.python_version(),
                base_commit=git.stdout.strip() if git.returncode == 0 else None,
                dependencies=versions, source_sha256=hashes, matches=matches,
                note='Text inventory, not a proof of complete dependency isolation; no task success measured.')


if __name__ == '__main__':
    print(json.dumps(audit(Path(__file__).resolve().parents[1]), indent=2))
