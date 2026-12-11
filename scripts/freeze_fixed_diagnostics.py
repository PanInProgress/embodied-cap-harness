"""Freeze only code and configuration for a post-episode fixed-evidence probe."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--name',required=True);args=parser.parse_args()
    if not args.name.replace('_','').isalnum():raise ValueError('invalid snapshot name')
    root=Path(__file__).resolve().parents[1];out=root/'docs/validation/localization_acceptance'/args.name
    out.mkdir(parents=True,exist_ok=False)
    files=sorted(p for d in ('src','scripts','tests') for p in (root/d).rglob('*.py'))
    files += [root/'pyproject.toml',root/'requirements.txt',root/'docs/r9_execution_plan.md']
    hashes={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    config=dict(phase='fixed_evidence_diagnostic',model='qwen3.8-flash',enable_thinking=False,max_tokens=6000,
        cases=dict(identity=3,coordinate_recovery=6,protocol_comparison=6),source_root='/root/r8_dev_20261211_07',
        source_fingerprint='2984fcf3d03c354a80d38a0a1c8d2c485770c290bf08062b6437798f0be22d79',
        entrypoint='scripts/fixed_evidence_diagnostics.py',credential_mode='stdin_process_memory',
        robot_actions=False,sam=False,truth_in_model_input=False,prompt_token_target=30000)
    fingerprint=hashlib.sha256(json.dumps(dict(files=hashes,config=config),sort_keys=True).encode()).hexdigest()
    manifest=out/'freeze.json';manifest.write_text(json.dumps(dict(fingerprint=fingerprint,files=hashes,config=config),indent=2))
    archive=root/(args.name+'.tar.gz')
    with tarfile.open(archive,'w:gz') as tar:
        for p in files:tar.add(p,arcname=p.relative_to(root).as_posix())
        tar.add(manifest,arcname='freeze.json')
    print(json.dumps(dict(fingerprint=fingerprint,files=len(files),archive=str(archive),sha256=hashlib.sha256(archive.read_bytes()).hexdigest())))
