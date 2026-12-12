"""Send an authorized local credential once via SSH stdin, never in argv or env."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess

from embodied_cap_harness.runtime.credentials import model_key


def start(host,root,python,phase='formal'):
    command='cd '+shlex.quote(root)+' && '+shlex.quote(python)+' scripts/run_cloud_direct.py --detach --phase '+shlex.quote(phase)
    result=subprocess.run(['ssh','-o','ConnectTimeout=45',host,command],
        input=model_key()+'\n',text=True,capture_output=True,timeout=90,
        env={k:v for k,v in os.environ.items() if k!='DASHSCOPE_API_KEY'})
    if result.returncode:
        raise RuntimeError('cloud direct launch failed: '+result.stderr[-1200:])
    receipt=json.loads(result.stdout)
    if receipt.get('credential_mode')!='stdin_process_memory':raise RuntimeError('unexpected cloud receipt')
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--host',default='pankj-24c1')
    parser.add_argument('--root',required=True)
    parser.add_argument('--python',default='/root/miniconda3/envs/robocasa/bin/python')
    parser.add_argument('--receipt',required=True)
    parser.add_argument('--phase',choices=('diagnostic','formal'),default='formal')
    args=parser.parse_args();receipt=start(args.host,args.root,args.python,args.phase)
    Path(args.receipt).write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))
