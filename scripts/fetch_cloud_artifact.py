"""Resumable read-only SSH artifact transfer; validate the complete SHA before publishing."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time
import os


def main():
    p=argparse.ArgumentParser();p.add_argument('--host',default='pankj-24c1')
    p.add_argument('--remote',required=True);p.add_argument('--local',required=True);p.add_argument('--sha256',required=True)
    args=p.parse_args();target=Path(args.local);target.parent.mkdir(parents=True,exist_ok=True)
    partial=target.with_suffix(target.suffix+'.resuming')
    def ssh(command):
        r=subprocess.run(['ssh','-o','ConnectTimeout=45',args.host,command],capture_output=True,timeout=120)
        if r.returncode:raise RuntimeError('artifact read failed: '+r.stderr.decode(errors='replace')[-300:])
        return r.stdout
    size=int(ssh('stat -c %s '+shlex.quote(args.remote)))
    offset=partial.stat().st_size if partial.exists() else 0
    if (offset!=size and offset%65536) or offset>size:raise RuntimeError('unaligned partial; preserve it and use a new destination')
    for attempt in range(4):
        if offset==size:break
        process=subprocess.Popen(['ssh','-o','ConnectTimeout=45','-o','ServerAliveInterval=15',
            '-o','ServerAliveCountMax=3',args.host,'tail -c +'+str(offset+1)+' '+shlex.quote(args.remote)],
            stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
            env={k:v for k,v in os.environ.items() if k!='DASHSCOPE_API_KEY'})
        try:
            with partial.open('ab') as out:
                while offset<size:
                    expected=min(65536,size-offset);data=process.stdout.read(expected)
                    if len(data)!=expected:break # never append an unaligned interrupted block
                    out.write(data);out.flush();offset+=len(data)
                    if offset%524288==0 or offset==size:print(json.dumps(dict(downloaded=offset,total=size)),flush=True)
        finally:
            if process.poll() is None:process.terminate()
            process.wait(timeout=10);process.stdout.close()
        if offset<size:time.sleep(2)
    if offset!=size:raise RuntimeError('artifact interrupted; aligned partial retained for resume')
    digest=hashlib.sha256(partial.read_bytes()).hexdigest()
    if digest!=args.sha256:raise RuntimeError('artifact SHA mismatch; do not extract')
    partial.replace(target);print('Artifact verified '+digest,flush=True)


if __name__=='__main__':main()
