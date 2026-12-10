"""Verify an acceptance snapshot before running it; never repair a mismatch silently."""
import argparse
import hashlib
import json
from pathlib import Path


def verify(root,cloud=False):
    root=Path(root);manifest=json.loads((root/'freeze.json').read_text())
    changed=[name for name,digest in manifest['files'].items() if not (root/name).is_file()
        or hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest]
    fingerprint=hashlib.sha256(json.dumps(dict(files=manifest['files'],config=manifest['config']),sort_keys=True).encode()).hexdigest()
    valid=not changed and fingerprint==manifest['fingerprint'] and not (cloud and (root/'.secrets').exists())
    return dict(valid=valid,changed=changed,fingerprint=fingerprint,files=len(manifest['files']),
        cloud_secret_directory=bool(cloud and (root/'.secrets').exists()))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root');parser.add_argument('--cloud',action='store_true')
    args=parser.parse_args();result=verify(args.root,args.cloud);print(json.dumps(result))
    raise SystemExit(0 if result['valid'] else 1)
