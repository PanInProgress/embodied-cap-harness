"""Process-owned persistent CUDA worker; file payloads never cross a network."""
import atexit
import sys
import json
import subprocess
import tempfile
import threading
from pathlib import Path
import numpy as np

_processes={}
_locks={'geometry':threading.Lock(),'semantic':threading.Lock()}

def close():
    for kind,lock in _locks.items():
        with lock:
            process=_processes.pop(kind,None)
            if process is not None:
                process.terminate();process.wait(timeout=10)

atexit.register(close)

def call(operation, arrays, **parameters):
    kind='semantic' if operation=='semantic' else 'geometry'
    with _locks[kind], tempfile.TemporaryDirectory() as folder:
        process=_processes.get(kind)
        if process is None or process.poll() is not None:
            import os
            env=os.environ.copy()
            device=env.get('HARNESS_'+kind.upper()+'_GPU')
            if device is None:
                inventory=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free',
                    '--format=csv,noheader,nounits'],text=True)
                available=[tuple(map(int,line.split(','))) for line in inventory.strip().splitlines()]
                device=str(max(available,key=lambda item:item[1])[0])
            env['CUDA_VISIBLE_DEVICES']=device
            process=subprocess.Popen([env.get('HARNESS_WORKER_PYTHON',sys.executable),
                str(Path(__file__).resolve().parents[1]/'workers'/'gpu_geometry_service.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)
            _processes[kind]=process
        source=Path(folder)/'input.npz';target=Path(folder)/'output.npz'
        np.savez(source,**arrays)
        process.stdin.write(json.dumps(dict(operation=operation,source=str(source),target=str(target),**parameters))+'\n')
        process.stdin.flush()
        import select
        if not select.select([process.stdout],[],[],180)[0]:
            process.kill();process.wait();_processes.pop(kind,None)
            raise RuntimeError(kind+'_worker_timeout')
        response=process.stdout.readline()
        if not response:raise RuntimeError('GPU geometry worker exited')
        result=json.loads(response)
        if not result.get('ok'):raise RuntimeError(result.get('error','GPU worker failed'))
        with np.load(target) as values:return {key:values[key].copy() for key in values.files}
