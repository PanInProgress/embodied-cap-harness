"""Record reproducibility metadata only; never dump environment variables or credentials."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


def versions():
    result={}
    for name in ('numpy','scipy','mujoco','robosuite','robocasa','Pillow','requests','torch','sam3'):
        try:result[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:result[name]='not_registered'
    return result


if __name__=='__main__':
    result=dict(python=sys.version,platform=platform.platform(),packages=versions())
    checkpoint=os.environ.get('SAM3_CHECKPOINT')
    if checkpoint and Path(checkpoint).is_file():
        digest=hashlib.sha256()
        with open(checkpoint,'rb') as stream:
            for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
        result['sam_checkpoint']=dict(name=Path(checkpoint).name,bytes=Path(checkpoint).stat().st_size,sha256=digest.hexdigest())
    worker=os.environ.get('HARNESS_WORKER_PYTHON')
    if worker:
        query=subprocess.run([worker,'-c',"import json,sys,importlib.metadata as m;print(json.dumps({'python':sys.version,'packages':{n:m.version(n) for n in ('torch','numpy')}}))"],capture_output=True,text=True,timeout=60)
        result['sam_worker']=json.loads(query.stdout) if query.returncode==0 else dict(status='version_query_failed')
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2))
