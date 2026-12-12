"""Durable host-side evidence journal. Never an Agent tool or a replay executor."""
import base64
import hashlib
import io
import json
import math
import os
import re
import threading
import time
from functools import wraps
from pathlib import Path
from uuid import uuid4
from dataclasses import asdict, is_dataclass
from enum import Enum

import numpy as np


class EvidenceTraceUnavailable(RuntimeError):
    pass


def durable(method):
    @wraps(method)
    def guarded(self,*args,**kwargs):
        try:return method(self,*args,**kwargs)
        except Exception as error:
            if self.recording_failure is None:
                self.recording_failure=dict(operation=method.__name__,error_type=type(error).__name__,message=str(error))
            raise EvidenceTraceUnavailable('evidence_trace_unavailable: '+method.__name__+'; '+str(error)+'; review committed effects, never replay') from error
    return guarded


class EpisodeTrace:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.round_id = None
        self.round_requests={}
        self.observation_ids=set()
        self.recording_failure=None

    def ensure_healthy(self):
        if self.recording_failure is not None:
            raise EvidenceTraceUnavailable('evidence_trace_unavailable: episode recording failed; no further inference or tool execution; review committed effects, never replay')

    @durable
    def asset(self, data, suffix):
        digest = hashlib.sha256(data).hexdigest()
        relative = 'assets/' + digest + suffix
        path = self.root / relative
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.root / ('pending_' + uuid4().hex + '.tmp')
            with temporary.open('xb') as stream:
                stream.write(data); stream.flush(); os.fsync(stream.fileno())
            temporary.replace(path)
        return {'$asset': relative, 'sha256': digest, 'bytes': len(data)}

    def pack(self, value):
        # Match the public HTTP journal encoder, including real motion receipts.
        if isinstance(value,Enum):return self.pack(value.value)
        if is_dataclass(value):return self.pack(asdict(value))
        if isinstance(value, np.ndarray):
            buffer = io.BytesIO(); np.save(buffer, value, allow_pickle=False)
            return dict(self.asset(buffer.getvalue(), '.npy'), encoding='numpy')
        if isinstance(value, np.generic):
            return self.pack(value.item())
        if isinstance(value, float) and not math.isfinite(value):
            return {'$float': repr(value)}
        if isinstance(value, str) and value.startswith('data:') and ';base64,' in value:
            prefix, encoded = value.split(',', 1)
            return dict(self.asset(base64.b64decode(encoded, validate=True), '.bin'), encoding='data_url', prefix=prefix)
        if isinstance(value, dict):
            if value.get('type') == 'image' and isinstance(value.get('data'), str):
                return {k: (dict(self.asset(base64.b64decode(v, validate=True), '.bin'), encoding='base64')
                            if k == 'data' else self.pack(v)) for k, v in value.items()}
            return {str(k): self.pack(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.pack(v) for v in value]
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        raise TypeError('trace cannot serialize ' + type(value).__name__)

    def unpack(self, value):
        if isinstance(value, dict) and set(value) == {'$float'}:
            return float(value['$float'])
        if isinstance(value, dict) and '$asset' in value:
            path = (self.root / value['$asset']).resolve()
            if not path.is_relative_to(self.root.resolve()):
                raise ValueError('asset outside episode')
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != value['sha256']:
                raise ValueError('evidence asset hash mismatch')
            if value['encoding'] == 'numpy':
                return np.load(io.BytesIO(data), allow_pickle=False)
            if value['encoding']=='binary':return data
            encoded = base64.b64encode(data).decode('ascii')
            return value['prefix'] + ',' + encoded if value['encoding'] == 'data_url' else encoded
        if isinstance(value, dict): return {k: self.unpack(v) for k, v in value.items()}
        if isinstance(value, list): return [self.unpack(v) for v in value]
        return value

    @staticmethod
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                         separators=(',', ':'), allow_nan=False).encode('utf8')).hexdigest()

    @durable
    def write(self, relative, value):
        with self.lock:
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            packed = self.pack(value)
            temporary = self.root / ('pending_' + uuid4().hex + '.tmp')
            with temporary.open('x', encoding='utf8') as stream:
                json.dump(packed, stream, ensure_ascii=False, allow_nan=False)
                stream.flush(); os.fsync(stream.fileno())
            temporary.replace(path)

    @durable
    def text(self,relative,value):
        path=self.root/relative;path.parent.mkdir(parents=True,exist_ok=True)
        temporary=self.root/('pending_'+uuid4().hex+'.tmp')
        with temporary.open('x',encoding='utf8') as stream:
            stream.write(value);stream.flush();os.fsync(stream.fileno())
        temporary.replace(path)

    @durable
    def event(self, kind, **data):
        with self.lock:
            record = self.pack(dict(event=kind, round_id=self.round_id, time=time.time(), **data))
            with (self.root / 'events.jsonl').open('a', encoding='utf8') as stream:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush(); os.fsync(stream.fileno())
            relative=None
            if kind.startswith('model_attempt_') and data['attempt'].get('request_id'):
                relative='requests/'+data['attempt']['request_id']+'/attempts.jsonl'
            elif kind.startswith('tool_') and self.round_id is not None:
                relative=f'rounds/{self.round_id:04d}/tool_calls.jsonl'
            if relative:self.append(relative,record)

    @durable
    def append(self,relative,value):
        path=self.root/relative;path.parent.mkdir(parents=True,exist_ok=True)
        with self.lock,path.open('a',encoding='utf8') as stream:
            stream.write(json.dumps(self.pack(value),ensure_ascii=False,allow_nan=False)+'\n')
            stream.flush();os.fsync(stream.fileno())

    @durable
    def sync_world(self,world):
        world.flush_evidence()
        for uid,meta in world._observations.items():
            if uid in self.observation_ids:continue
            blob=meta.get('blob')
            if not blob:raise ValueError('observation lacks durable source: '+uid)
            data=(world.evidence_root/blob).read_bytes()
            source=dict(self.asset(data,'.npz'),encoding='binary')
            self.append('observations.jsonl',dict(meta,observation_id=uid,source_blob=source))
            self.observation_ids.add(uid)

    def request(self, request_id, payload, purpose, *, sent=True, projection=None):
        self.ensure_healthy()
        self.write('requests/' + request_id + '/request.json', payload)
        self.write('requests/' + request_id + '/input_manifest.json', dict(
            request_id=request_id, parent_round=self.round_id, purpose=purpose,
            payload_sha256=self.digest(payload), hash_kind='canonical payload, not HTTP entity bytes',
            projection=projection, send_permitted=sent,
            transmission='prepared; consult attempts and provider response' if sent else 'not_sent'))
        self.event('request_prepared' if sent else 'request_not_sent', request_id=request_id, purpose=purpose)
        if self.round_id is not None:
            requests=self.round_requests.setdefault(self.round_id,[])
            requests.append(dict(request_id=request_id,purpose=purpose,send_permitted=sent))
            self.write(f'rounds/{self.round_id:04d}/round.json',dict(round_id=self.round_id,requests=requests))

    def response(self, request_id, body):
        self.write('requests/' + request_id + '/response.json', body)
        content=(body.get('choices') or [{}])[0].get('message',{}).get('content',body.get('content'))
        if isinstance(content,str):
            self.text('requests/'+request_id+'/response.txt',content)
        self.event('response_saved', request_id=request_id)

    def attempt(self, phase, entry):
        # No headers, credential, exception text or process environment enters this API.
        self.event('model_attempt_' + phase, attempt=dict(entry))

    def tool(self, operation, args, kwargs, callback,after=None):
        self.ensure_healthy()
        call_id = uuid4().hex
        self.event('tool_started', tool_call_id=call_id, operation=operation, args=args, kwargs=kwargs)
        completed=False
        try:
            try:
                value = callback()
                completed=True
            finally:
                if after:after()
            self.write('tools/' + call_id + '.json', value)
        except BaseException as error:
            if completed and self.recording_failure is None:
                self.recording_failure=dict(operation='record_tool_result',error_type=type(error).__name__,message=str(error))
            self.event('tool_failed', tool_call_id=call_id, error_type=type(error).__name__,
                       error=str(error), partial_effects_may_exist=True,
                       failure_phase='record_result' if completed or self.recording_failure else 'callback')
            raise
        self.event('tool_finished', tool_call_id=call_id, result='tools/' + call_id + '.json')
        return value

    def round_output(self, number, raw, parsed):
        root = self.root / 'rounds' / f'{number:04d}'
        root.mkdir(parents=True, exist_ok=True)
        if isinstance(raw, str):
            fence = re.search(r'```(?:python|py)?[ \t]*\r?\n(.*?)```', raw, re.DOTALL)
            decision = raw[:fence.start()] + raw[fence.end():] if fence else raw
            if not fence:
                try:
                    structured=json.loads(raw)
                    if isinstance(structured,dict):decision=json.dumps({k:v for k,v in structured.items() if k!='code'},ensure_ascii=False)
                except ValueError:pass
        elif isinstance(raw,dict):
            decision = json.dumps({k: v for k, v in raw.items() if k != 'code'}, ensure_ascii=False)
        else:decision=json.dumps(raw,ensure_ascii=False)
        self.text(f'rounds/{number:04d}/decision.md',decision)
        self.text(f'rounds/{number:04d}/code.py',parsed.get('code',''))
        self.write(f'rounds/{number:04d}/parsed.json', parsed)

    def audit(self):
        failures = []
        for path in self.root.rglob('*.json'):
            try: self.unpack(json.loads(path.read_text(encoding='utf8')))
            except Exception as error: failures.append(dict(path=str(path), error=str(error)))
        for manifest in (self.root/'requests').glob('*/input_manifest.json'):
            try:
                info=json.loads(manifest.read_text(encoding='utf8'))
                payload=self.unpack(json.loads(manifest.with_name('request.json').read_text(encoding='utf8')))
                if self.digest(payload)!=info['payload_sha256']:raise ValueError('request canonical payload hash mismatch')
            except Exception as error:failures.append(dict(path=str(manifest),error=str(error)))
        events = []
        for journal in self.root.rglob('*.jsonl'):
            for line in journal.read_text(encoding='utf8').splitlines():
                try:
                    record=json.loads(line);self.unpack(record)
                    if journal.name=='events.jsonl':events.append(record)
                except Exception as error:failures.append(dict(path=str(journal),error=str(error)))
        starts = {e['tool_call_id'] for e in events if e['event'] == 'tool_started'}
        ends = {e['tool_call_id'] for e in events if e['event'] in {'tool_finished', 'tool_failed'}}
        pending_attempts = {(e['attempt'].get('request_id'), e['attempt']['attempt']) for e in events
                            if e['event'] == 'model_attempt_started'} - {
                           (e['attempt'].get('request_id'), e['attempt']['attempt']) for e in events
                            if e['event'] == 'model_attempt_finished'}
        prepared={e['request_id'] for e in events if e['event']=='request_prepared'}
        responded={e['request_id'] for e in events if e['event']=='response_saved'}
        rounds={e['round_id'] for e in events if e['event']=='round_started'}
        closed_rounds={e['round_id'] for e in events if e['event'] in {'round_finished','round_aborted'}}
        stored_failure=None
        stored=self.root/'integrity.json'
        if stored.exists():
            try:stored_failure=json.loads(stored.read_text(encoding='utf8')).get('recording_failure')
            except ValueError:pass
        return dict(assets_complete=not failures, failures=failures,
                    recording_failure=self.recording_failure or stored_failure,
                    failed_tool_records=[e['tool_call_id'] for e in events if e['event']=='tool_failed' and e.get('failure_phase')=='record_result'],
                    pending_writes=[p.name for p in self.root.glob('pending_*.tmp')],
                    pending_tools=sorted(starts - ends), pending_attempts=sorted(pending_attempts),
                    pending_rounds=sorted(rounds-closed_rounds),
                    episode_closed=any(e['event']=='episode_closed' for e in events),
                    requests_without_response=sorted(prepared-responded))
