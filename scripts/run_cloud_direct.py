"""Run cloud acceptance with an explicitly authorized credential supplied by pipe."""
import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys


def child_environment():
    env={k:v for k,v in os.environ.items() if k not in {'DASHSCOPE_API_KEY','HARNESS_MODEL_MAILBOX'}}
    # The dynamic linker reads this at interpreter startup, not at first import.
    env.update(LD_LIBRARY_PATH='/root/projects/nvidia_egl_550_40_07/extracted',
        MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',
        __EGL_VENDOR_LIBRARY_FILENAMES='/root/projects/nvidia_egl_550_40_07/vendor.json',
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    return env


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--detach',action='store_true')
    parser.add_argument('--output',default='outputs/localization')
    parser.add_argument('--phase',choices=('diagnostic','formal'),default='formal')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    os.chdir(root)
    sys.path.insert(0,str(root/'src'))
    key=sys.stdin.readline(8192).strip()
    if not key:raise SystemExit('missing stdin credential')
    if args.detach:
        with open(root/'render_preflight.log','ab',buffering=0) as log:
            subprocess.run([sys.executable,'-c',
                'import mujoco; c=mujoco.GLContext(16,16); c.make_current(); c.free(); print("EGL preflight passed")'],
                stdout=log,stderr=log,env=child_environment(),check=True,timeout=60)
        (root/'.direct_owner').mkdir() # no automatic duplicate launch after uncertainty
        with open(root/'direct.log','ab',buffering=0) as log:
            worker=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),
                '--output',args.output,'--phase',args.phase],stdin=subprocess.PIPE,stdout=log,stderr=log,
                env=child_environment(),start_new_session=True)
            try:
                worker.stdin.write((key+'\n').encode());worker.stdin.close()
            finally:key=None
        receipt=dict(pid=worker.pid,transport='cloud_direct',credential_mode='stdin_process_memory',
                     output=args.output,phase=args.phase)
        (root/'direct_start_receipt.json').write_text(json.dumps(receipt))
        print(json.dumps(receipt),flush=True)
        return
    os.environ.pop('DASHSCOPE_API_KEY',None)
    os.environ.pop('HARNESS_MODEL_MAILBOX',None)
    os.environ.update(PYTHONPATH=str(root/'src')+':'+str(root),
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
        LD_LIBRARY_PATH='/root/projects/nvidia_egl_550_40_07/extracted',
        MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',
        __EGL_VENDOR_LIBRARY_FILENAMES='/root/projects/nvidia_egl_550_40_07/vendor.json',
        HARNESS_WORKER_PYTHON='/root/miniconda3/envs/hexa/bin/python',
        SAM3_CHECKPOINT='/root/projects/sam3_checkpoints/sam3.pt',
        HARNESS_POLICY_MAX_SECONDS='900')
    from embodied_cap_harness.runtime.credentials import temporary_model_key
    from verify_acceptance import verify
    result=verify(root,cloud=True)
    if not result['valid']:raise RuntimeError('frozen cloud source mismatch')
    manifest=json.loads((root/'freeze.json').read_text())
    if manifest['config'].get('phase')!=args.phase:raise RuntimeError('phase differs from frozen configuration')
    (root/'freeze_verification.json').write_text(json.dumps(result))
    def environment(path):
        subprocess.run([sys.executable,'scripts/record_acceptance_environment.py',path],check=True,env=child_environment())
    environment('environment_before.json')
    with temporary_model_key(key):
        key=None
        sys.argv=['scripts/validate_localization_only.py','--tasks','CloseDrawer','OpenMicrowave',
            'TurnOnSinkFaucet','--seed','3','--rounds','18','--repeats',
            str(manifest['config']['repeats']),'--model',manifest['config']['model'],'--output',args.output]
        try:
            runpy.run_path(str(root/'scripts/validate_localization_only.py'),run_name='__main__')
        finally:
            environment('environment_after.json')
            (root/'freeze_verification_after.json').write_text(json.dumps(verify(root,cloud=True)))
            subprocess.run([sys.executable,'scripts/export_acceptance_review.py',args.output],env=child_environment())
            subprocess.run([sys.executable,'scripts/evaluate_acceptance_gate.py',args.output],env=child_environment())


if __name__=='__main__':main()
