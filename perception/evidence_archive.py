"""Bounded asynchronous evidence writer; failures surface on submit/flush."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import numpy as np

class EvidenceArchive:
    def __init__(self,capacity=6):
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='evidence')
        self.pending=deque();self.capacity=capacity;self.backpressure_count=0
    def submit(self,path,frame):
        while self.pending and self.pending[0].done():self.pending.popleft().result()
        if len(self.pending)>=self.capacity:
            self.backpressure_count+=1
            self.pending.popleft().result()
        def write():
            temporary=path.with_suffix('.tmp.npz')
            np.savez_compressed(temporary,depth=frame.depth,world_to_pixel=frame.world_to_pixel,
                self_mask=frame.self_mask,uncertain_mask=frame.uncertain_mask,
                rgb=frame.rgb if frame.rgb is not None else np.empty((0,),dtype=np.uint8))
            temporary.replace(path)
        self.pending.append(self.executor.submit(write))
    def flush(self):
        while self.pending:self.pending.popleft().result()
    def close(self):
        try:self.flush()
        finally:self.executor.shutdown(wait=True)
