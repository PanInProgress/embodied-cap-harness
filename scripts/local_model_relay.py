"""Local-only model credentials; SSH file relay carries observations and responses only."""
import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path
from pathlib import PurePosixPath
import urllib.request
import hashlib
import shlex
import queue
import threading
import os
from contextlib import contextmanager

from embodied_cap_harness.runtime.credentials import model_key


def ssh_environment():
    # Even a permissive SendEnv configuration must not forward the local model key.
    return {k:v for k,v in os.environ.items() if k!='DASHSCOPE_API_KEY'}


def cached_response(cache,uid,payload,generate):
    """Commit response locally before SSH upload; never regenerate after upload failure."""
    if len(uid)!=32 or any(c not in '0123456789abcdef' for c in uid):raise ValueError('invalid request ID')
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    path=cache/(uid+'.json')
    fingerprint=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    if path.exists():
        saved=json.loads(path.read_text())
        if saved['fingerprint']!=fingerprint:raise ValueError('request ID reused with different payload')
        return saved['response']
    response=generate(payload)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(fingerprint=fingerprint,response=response)),encoding='utf8')
    temporary.replace(path)
    return response


def generate_response(payload):
    request=urllib.request.Request('https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions',
        data=json.dumps(payload).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+model_key()})
    try:
        with urllib.request.urlopen(request,timeout=120) as response:body=json.load(response)
        return {'content':body['choices'][0]['message']['content'],'usage':body.get('usage')}
    except Exception as error:return {'error':type(error).__name__}


@contextmanager
def relay_owner(cache,host,mailbox):
    root=Path(cache);root.mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256((host+'\n'+mailbox).encode()).hexdigest()
    stream=open(root/(key+'.lock'),'a+b')
    if stream.seek(0,2)==0:stream.write(b'0');stream.flush()
    stream.seek(0)
    try:
        if __import__('os').name=='nt':
            import msvcrt
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        stream.close();raise RuntimeError('another relay owns this mailbox; do not start a second client')
    try:yield
    finally:stream.close()


def stream_relay(args,deadline):
    command='cd '+shlex.quote(str(PurePosixPath(args.mailbox).parent))+' && '+shlex.quote(args.remote_python)+\
        ' -u scripts/mailbox_stream_bridge.py --mailbox '+shlex.quote(args.mailbox)+' --expected-runs '+str(args.expected_runs)
    while time.monotonic()<deadline:
        process=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=90',
            '-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3',args.host,command],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf8',
            env=ssh_environment(),
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        lines=queue.Queue()
        def read(p=process,q=lines):
            try:
                for line in p.stdout:q.put(line)
            finally:q.put(None)
        reader=threading.Thread(target=read,daemon=True);reader.start()
        try:
            while time.monotonic()<deadline:
                try:line=lines.get(timeout=1)
                except queue.Empty:continue
                if line is None:break
                item=json.loads(line)
                if item.get('type')=='occupied':raise RuntimeError('another cloud stream owns this mailbox')
                if item.get('type')=='finished':
                    print('Remote batch '+item['reason'],flush=True);return
                if item.get('type')!='request':continue
                response=cached_response(args.cache_dir,item['uid'],item['payload'],generate_response)
                process.stdin.write(json.dumps(dict(uid=item['uid'],response=response))+'\n');process.stdin.flush()
                print('Streamed model result '+item['uid'],flush=True)
        except (OSError,EOFError,json.JSONDecodeError) as error:
            print('Stream interrupted '+type(error).__name__+'; cached responses retained',flush=True)
        finally:
            if process.poll() is None:
                if __import__('os').name=='nt':
                    subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True)
                else:process.terminate()
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:process.kill();process.wait()
            reader.join(timeout=2)
            process.stdin.close();process.stdout.close()
        time.sleep(2)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--host',default='pankj-24c1')
    parser.add_argument('--mailbox',default='/root/coding_alignment_candidate/model_mailbox')
    parser.add_argument('--seconds',type=int,default=1200)
    parser.add_argument('--cache-dir',default='outputs/local_model_relay_cache')
    parser.add_argument('--transport',choices=('files','stream'),default='files')
    parser.add_argument('--expected-runs',type=int,default=0)
    parser.add_argument('--remote-python',default='/root/miniconda3/envs/robocasa/bin/python')
    args=parser.parse_args()
    deadline=time.monotonic()+args.seconds
    with relay_owner(args.cache_dir,args.host,args.mailbox):
        if args.transport=='stream':stream_relay(args,deadline)
        else:file_relay(args,deadline)


def file_relay(args,deadline):
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        while time.monotonic()<deadline:
            try:
                query=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=20',args.host,
                    'find '+args.mailbox+' -maxdepth 1 -name "*.request.json" 2>/dev/null'],capture_output=True,text=True,timeout=45,env=ssh_environment())
            except subprocess.TimeoutExpired:
                print('SSH mailbox query timed out; preserving cached results',flush=True)
                continue
            for remote in query.stdout.splitlines():
                uid=Path(remote).name.removesuffix('.request.json')
                request_file=root/'request.json'
                try:
                    subprocess.run(['scp','-q','-o','ConnectTimeout=20',args.host+':'+remote,str(request_file)],check=True,timeout=60,env=ssh_environment())
                    payload=json.loads(request_file.read_text())
                    result=cached_response(args.cache_dir,uid,payload,generate_response)
                    reply=root/'reply.json'
                    reply.write_text(json.dumps(result))
                    target=args.mailbox+'/'+uid+'.response.json'
                    subprocess.run(['scp','-q','-o','ConnectTimeout=20',str(reply),args.host+':'+target+'.tmp'],check=True,timeout=60,env=ssh_environment())
                    subprocess.run(['ssh','-o','ConnectTimeout=20',args.host,'mv '+target+'.tmp '+target+'; rm '+remote],check=True,timeout=30,env=ssh_environment())
                    print('Relayed model result '+uid,flush=True)
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                    print('Transient SSH/SCP error for '+uid+': '+str(error)+'; retrying',flush=True)
                    time.sleep(2)
            time.sleep(1)


if __name__=='__main__':
    main()
