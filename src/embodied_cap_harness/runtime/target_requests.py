"""Bounded, deduplicated asynchronous target recognition requests."""
from concurrent.futures import ThreadPoolExecutor,TimeoutError
import threading

class TargetRequests:
    def __init__(self,worker,capacity=6):
        self.worker=worker;self.capacity=capacity;self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='target')
        self.requests={};self.keys={};self.lock=threading.Lock();self.counter=0
    def submit(self,query,frame,parent_id=None):
        key=(query.strip().casefold(),frame.observation_id,parent_id)
        return self.submit_job(key,lambda:self.worker(query,frame,parent_id))

    def submit_job(self,key,work):
        with self.lock:
            if key in self.keys:return self.keys[key]
            if sum(not future.done() for future in self.requests.values())>=self.capacity:
                raise RuntimeError('target_request_queue_full')
            self.counter+=1;rid='request-'+str(self.counter)
            self.requests[rid]=self.executor.submit(work)
            self.keys[key]=rid
            if len(self.requests)>128:
                for old in list(self.requests):
                    if old!=rid and self.requests[old].done():
                        del self.requests[old]
                        self.keys={k:v for k,v in self.keys.items() if v!=old}
                        if len(self.requests)<=128:break
            return rid
    def result(self,rid,timeout=0):
        if rid not in self.requests:return dict(status='backend_error',reason='unknown_request_id')
        if not isinstance(timeout,(int,float)) or not 0<=timeout<=60:raise ValueError('wait timeout must be 0..60 seconds')
        try:return dict(self.requests[rid].result(timeout=timeout))
        except TimeoutError:return dict(status='pending',reason='recognition_in_progress',request_id=rid)
        except Exception as error:return dict(status='backend_error',reason=type(error).__name__)
    def close(self):self.executor.shutdown(wait=True,cancel_futures=True)
