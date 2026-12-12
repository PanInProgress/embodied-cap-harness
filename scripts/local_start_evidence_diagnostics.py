"""Authorized fixed-evidence owner launch; credential goes only through SSH stdin."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
from embodied_cap_harness.runtime.credentials import model_key

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--host',default='pankj-24c1');parser.add_argument('--root',required=True)
    parser.add_argument('--source',required=True);parser.add_argument('--receipt',required=True)
    parser.add_argument('--script',choices=('fixed_evidence_diagnostics.py','fixed_evidence_followups.py'),default='fixed_evidence_diagnostics.py');args=parser.parse_args()
    command='cd '+shlex.quote(args.root)+' && PYTHONPATH=src:. /root/miniconda3/envs/robocasa/bin/python '+shlex.quote('scripts/'+args.script)+' --detach --source '+shlex.quote(args.source)+' --output '+shlex.quote(args.root+'/outputs/fixed')
    result=subprocess.run(['ssh','-o','ConnectTimeout=45',args.host,command],input=model_key()+'\n',
        text=True,capture_output=True,timeout=90,env={k:v for k,v in os.environ.items() if k!='DASHSCOPE_API_KEY'})
    if result.returncode:raise RuntimeError('fixed evidence launch failed: '+result.stderr[-900:])
    receipt=json.loads(result.stdout)
    if receipt.get('credential_mode')!='stdin_process_memory':raise ValueError('unexpected credential transport')
    Path(args.receipt).write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
