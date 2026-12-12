"""Credential-free mailbox transport over one SSH stdin/stdout connection."""
import argparse
import json
from pathlib import Path
import re
import sys
import time


def finished(folder,expected):
    path=Path(folder).parent/'outputs/localization/latest_summary.json'
    if not path.exists():return None
    try:rows=json.loads(path.read_text())
    except (OSError,json.JSONDecodeError):return None
    if any(r.get('program_status')=='interrupted' and 'local_model_relay' in r.get('error','') for r in rows):return 'interrupted'
    if expected and len(rows)>=expected:return 'batch_finished'
    return None


def exchange(path,input_stream,output_stream):
    uid=path.name.removesuffix('.request.json')
    if not re.fullmatch('[0-9a-f]{32}',uid):raise ValueError('invalid request ID')
    payload=json.loads(path.read_text())
    state_path=path.parent/(uid+'.state.json')
    def cancelled():
        return state_path.exists() and json.loads(state_path.read_text()).get('status')=='cancelled'
    if cancelled():
        path.unlink(missing_ok=True)
        return
    output_stream.write(json.dumps(dict(type='request',uid=uid,payload=payload))+'\n');output_stream.flush()
    line=input_stream.readline()
    if not line:raise EOFError('client disconnected; request retained')
    reply=json.loads(line)
    if reply.get('uid')!=uid or not isinstance(reply.get('response'),dict):raise ValueError('reply ID or response mismatch')
    if cancelled():
        # Keep late output for audit, but never publish it as an executable reply.
        (path.parent/(uid+'.late_response.json')).write_text(json.dumps(reply['response']),encoding='utf8')
        path.unlink(missing_ok=True)
        output_stream.write(json.dumps(dict(type='discarded',uid=uid,reason='request_cancelled'))+'\n');output_stream.flush()
        return
    temporary=path.parent/(uid+'.response.tmp')
    temporary.write_text(json.dumps(reply['response']),encoding='utf8')
    temporary.replace(path.parent/(uid+'.response.json'))
    path.unlink(missing_ok=True)
    output_stream.write(json.dumps(dict(type='ack',uid=uid))+'\n');output_stream.flush()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mailbox',required=True);parser.add_argument('--expected-runs',type=int,default=0)
    args=parser.parse_args();folder=Path(args.mailbox);folder.mkdir(parents=True,exist_ok=True)
    import fcntl
    with open(folder/'.stream_owner.lock','a+b') as owner:
        try:fcntl.flock(owner.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps(dict(type='occupied')),flush=True);return
        while True:
            stop=finished(folder,args.expected_runs)
            if stop:
                print(json.dumps(dict(type='finished',reason=stop)),flush=True);return
            for path in sorted(folder.glob('*.request.json')):exchange(path,sys.stdin,sys.stdout)
            time.sleep(.2)


if __name__=='__main__':main()
