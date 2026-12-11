"""Persistent Python worker with explicit displays and HTTP-only robot access.

Process separation is not an OS security sandbox. No model credentials are sent.
"""
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time


class CodingSession:
    def __init__(self, handler, seconds=60, journal=None):
        from embodied_cap_harness.runtime.http_service import ExecutionHTTPService
        self.service = ExecutionHTTPService(handler,journal)
        self.seconds = seconds
        self.responses = queue.Queue()
        env = {k: os.environ[k] for k in ('PATH', 'SYSTEMROOT', 'WINDIR', 'LANG') if k in os.environ}
        env.update(PYTHONPATH=str(Path(__file__).resolve().parents[2]), PYTHONNOUSERSITE='1')
        self.worker = subprocess.Popen([sys.executable, '-s', '-m', __name__,
            self.service.url, self.service.token], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding='utf-8', env=env)
        def read():
            for line in self.worker.stdout:
                self.responses.put(line)
            self.responses.put(None)
        self.reader = threading.Thread(target=read, daemon=True)
        self.reader.start()
        self.closed = False

    def execute(self, source, cell_id=None):
        if self.closed or self.worker.poll() is not None:
            raise RuntimeError('coding session closed; do not replay uncertain actions')
        self.worker.stdin.write(json.dumps({'source': source,'cell_id':cell_id})+'\n')
        self.worker.stdin.flush()
        deadline = time.monotonic()+self.seconds
        self.service.guard = lambda: time.monotonic() < deadline and self.worker.poll() is None
        while time.monotonic() < deadline:
            self.service.pump()
            try:
                line = self.responses.get(timeout=.01)
            except queue.Empty:
                continue
            if line is None:
                self.close()
                raise RuntimeError('worker exited; action outcomes require review')
            return json.loads(line)
        self.service.cancel_active()
        self.close()
        raise TimeoutError('coding cell deadline; no automatic replay')

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.worker.poll() is None:
            self.worker.terminate()
            try:
                self.worker.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.worker.kill()
                self.worker.wait(timeout=3)
        self.worker.stdin.close()
        self.reader.join(timeout=3)
        self.worker.stdout.close()
        self.service.close()


def main():
    import base64
    import contextlib
    import io
    import traceback
    import numpy as np
    from PIL import Image
    from embodied_cap_harness.runtime.policy_worker import RemoteAPI
    from embodied_cap_harness.planning.episode_plan import EpisodePlan, Subgoal
    from embodied_cap_harness.runtime.python_policy import PublicRecord
    class ImagePayload(PublicRecord):
        """Preserve the wire image and expose its clean pixels to Python/NumPy."""
        def __array__(self,dtype=None,copy=None):
            with Image.open(io.BytesIO(base64.b64decode(self['data']))) as image:
                array=np.asarray(image.convert('RGB'),dtype=dtype)
            if copy is True:return array.copy()
            array.setflags(write=False)
            return array
        def __repr__(self):
            return repr({k:v for k,v in self.items() if k!='data'})+' [image pixels: np.asarray(value)]'
    class ImageResult(PublicRecord):
        def __repr__(self):
            summary={k:v for k,v in self.items() if k not in {'rgb','depth','overlay','detail','candidate_gallery','data','points','mask','support_mask','component_labels'}}
            summary['display_hint']='Image not displayed by print(). Call display(result) to inspect actual RGB/masks before review.'
            return repr(summary)
    class MeasurementResult(PublicRecord):
        def __repr__(self):
            summary={k:v for k,v in self.items() if k not in {'points','source_pixels','mask'}}
            if 'points' in self:summary['point_count']=len(self['points'])
            return repr(summary)
        def get(self,key,default=None):
            if key not in self:
                print('Unknown measurement field '+repr(key)+'; available fields: '+', '.join(sorted(self)))
            return super().get(key,default)
    class RecordList(list):
        def __getitem__(self,key):
            if isinstance(key,str):
                error=TypeError('world.query returns a LIST, even with record_id. Use rows[0]["payload"] after checking rows; get_hypothesis instead returns one dict or None.')
                error.diagnostic={'failure_code':'record_list_indexed_as_record',
                    'actual_type':'list','record_count':len(self),'requested_field':key,
                    'recovery':'rows = world.query(...); record = rows[0] if rows else None; then inspect record["payload"]'}
                raise error
            return super().__getitem__(key)
    from embodied_cap_harness.runtime.workbench import Workbench
    api = RemoteAPI(sys.argv[1], sys.argv[2],public_operations=Workbench.MOTION_METHODS|{'workbench'})
    class EvidenceAPI:
        def __init__(self, domain):
            self.domain = domain
        def __getattr__(self, method):
            from embodied_cap_harness.runtime.workbench import Workbench
            if method not in Workbench.METHODS[self.domain]:
                raise AttributeError('unsupported '+self.domain+'.'+method+'; available: '+', '.join(Workbench.METHODS[self.domain]))
            def call(**kwargs):
                if self.domain=='perception' and method=='derive_region':
                    from embodied_cap_harness.runtime.mask_wire import pack_mask
                    kwargs['mask']=pack_mask(kwargs.get('mask'))
                value=api.workbench(domain=self.domain, method=method, **kwargs)
                if self.domain=='perception' and method=='region':
                    for field in ('mask','support_mask','component_labels'):
                        if field in value:
                            value[field]=np.asarray(value[field],dtype=int if field=='component_labels' else bool);value[field].setflags(write=False)
                    return ImageResult(value)
                if isinstance(value,dict):
                    for field in ('rgb','overlay','detail','candidate_gallery'):
                        if isinstance(value.get(field),dict) and value[field].get('type')=='image':
                            value[field]=ImagePayload(value[field])
                    if value.get('type')=='image':return ImagePayload(value)
                if self.domain=='world' and method=='query' and isinstance(value,list):
                    return RecordList(value)
                if self.domain=='perception' and method in {'measure','triangulate','intersect_plane'}:
                    return MeasurementResult(value)
                if isinstance(value,dict) and (value.get('type')=='image' or 'overlay' in value or 'rgb' in value):
                    return ImageResult(value)
                return value
            return call
        def __dir__(self):
            from embodied_cap_harness.runtime.workbench import Workbench
            return list(Workbench.METHODS[self.domain])
    displays = []
    def display(value):
        if isinstance(value,dict) and value.get('type') == 'image':
            displays.append(dict(value))
            metadata={k:v for k,v in value.items() if k not in {'type','mime','data'}}
            if metadata:displays.append(dict(type='text',text=repr(metadata)))
            return
        if isinstance(value,dict) and isinstance(value.get('rgb'),dict):
            displays.append(dict(value['rgb']))
            displays.append(dict(type='text',text=repr({k:value[k] for k in
                ('observation_id','camera_id','step','timestamp','current','width','height') if k in value})))
            return
        if isinstance(value,dict) and isinstance(value.get('overlay'),dict):
            displays.append(dict(value['overlay']))
            if isinstance(value.get('detail'),dict):displays.append(dict(value['detail']))
            if isinstance(value.get('candidate_gallery'),dict):displays.append(dict(value['candidate_gallery']))
            displays.append(dict(type='text',text=repr({k:v for k,v in value.items() if k not in {'overlay','detail','candidate_gallery'}})[:12000]))
            return
        if isinstance(value,dict):
            summary={k:v for k,v in value.items() if k not in {'points','source_pixels','depth','mask','support_mask','component_labels','rgb'}}
            if 'points' in value:summary['point_count']=len(value['points'])
            displays.append(dict(type='text',text=repr(summary)[:12000]))
            return
        if isinstance(value, np.ndarray):
            value = Image.fromarray(value)
        if isinstance(value, Image.Image):
            buffer = io.BytesIO()
            value.save(buffer, format='PNG')
            displays.append(dict(type='image', mime='image/png', data=base64.b64encode(buffer.getvalue()).decode()))
        else:
            displays.append(dict(type='text', text=repr(value)[:12000]))
    namespace = dict(api=api, np=np, Image=Image, display=display,
                     world=EvidenceAPI('world'), perception=EvidenceAPI('perception'),
                     plan=EpisodePlan(clock=lambda: api.workbench(domain='world',method='clock')['timestamp'],
                         evidence_validator=lambda evidence: api.workbench(domain='world',
                         method='validate_evidence',evidence=evidence)['valid'],
                         on_change=lambda snapshot: api.workbench(domain='world',
                         method='append',kind='PlanRecord',payload=snapshot)),
                     EpisodePlan=EpisodePlan, Subgoal=Subgoal)
    function_versions={};cell_number=0
    for line in sys.stdin:
        displays.clear()
        output = io.StringIO()
        phase='protocol';cell_number+=1;before_functions={k:id(v) for k,v in namespace.items() if callable(v)}
        try:
            request = json.loads(line)
            phase='compile'
            compiled=compile(request['source'], '<coding-cell>', 'exec')
            phase='execute'
            with contextlib.redirect_stdout(output):
                exec(compiled, namespace)
            response = dict(ok=True, stdout=output.getvalue()[:16000], displays=list(displays))
        except Exception as error:
            response = dict(ok=False, stdout=output.getvalue()[:16000], displays=list(displays), error=traceback.format_exc())
            response['failure_phase']=phase
            response['diagnostic']=getattr(error,'diagnostic',None)
            if phase=='compile' and isinstance(error,SyntaxError):
                response['diagnostic']=dict(failure_code='python_syntax_error',message=error.msg,
                    line=error.lineno,column=error.offset,end_line=error.end_lineno,
                    source_line=error.text,code_executed=False,
                    recovery='No statements in this cell ran. Write a complete incremental Python cell correcting this syntax; prior successful variables and committed records remain. Do not replay prior motion or geometry setup.')
            response['available_sdk']=['world','perception','api','plan','EpisodePlan','Subgoal','np','Image','display']
        response['python_state']={k:{'type':type(v).__name__} for k,v in namespace.items()
            if not k.startswith('_') and k not in {'api','world','perception','np','Image','display','plan','EpisodePlan','Subgoal'}}
        response['cell_id']=request.get('cell_id') or cell_number
        for name,state in response['python_state'].items():
            if state['type']=='function':
                if before_functions.get(name)!=id(namespace[name]):
                    function_versions[name]={'round_number':request.get('cell_id') or cell_number,
                        'code_sha256':__import__('hashlib').sha256(request['source'].encode()).hexdigest()}
                state['source_query']=function_versions.get(name)
        sys.stdout.write(json.dumps(response)+'\n')
        sys.stdout.flush()


if __name__ == '__main__':
    main()
