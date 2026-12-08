"""Bounded visual working memory for model-directed search, not a second map."""
from io import BytesIO
import math
import numpy as np
from PIL import Image


class SearchSession:
    def __init__(self, capacity=8):
        from embodied_cap_harness.runtime.search_progress import SearchProgress
        self.progress = SearchProgress()
        self.capacity=capacity
        self.nodes={}
        self.presented={}

    def capture(self,node_id,frame,robot_state,note='',camera_mount=None):
        if frame.rgb is None:return dict(ok=False,reason='missing_rgb')
        entries=self.nodes.setdefault(node_id,[])
        existing=next((x for x in entries if x['observation_id']==frame.observation_id),None)
        if existing:return dict(existing['metadata'],ok=True,reason='already_captured')
        h,w=frame.rgb.shape[:2]
        inverse=np.linalg.inv(frame.world_to_pixel)
        ray=inverse[:3,:3]@np.array([w/2,h/2,1.])
        ray=ray/max(1e-12,np.linalg.norm(ray))
        meta=dict(observation_id=frame.observation_id,camera_id=frame.camera_id,step=frame.step,
            camera_position=inverse[:3,3].tolist(),optical_axis=ray.tolist(),
            heading_rad=math.atan2(float(ray[1]),float(ray[0])),
            base_pose=robot_state.get('base_pose'),note=str(note)[:240],
            camera_mount=camera_mount or {},evidence_role='historical_search_view_not_motion_permission')
        buffer=BytesIO();Image.fromarray(frame.rgb).save(buffer,format='JPEG',quality=90)
        entries.append(dict(observation_id=frame.observation_id,metadata=meta,image=buffer.getvalue()))
        del entries[:-self.capacity]
        return dict(meta,ok=True,reason='captured')

    def readout(self,node_id):
        entries=self.nodes.get(node_id,[])
        headings=[x['metadata']['heading_rad'] for x in entries]
        bins=sorted({int((angle%(2*math.pi))/(math.pi/3))%6 for angle in headings})
        return dict(ok=True,reason='',node_id=node_id,views=[dict(x['metadata']) for x in entries],
            progress=self.progress.readout(node_id),
            sampled_heading_bins_60deg=bins,capacity=self.capacity,
            note='Heading bins are samples, not a proof of complete visible coverage.')

    def select(self,node_id,observation_ids=None):
        entries=self.nodes.get(node_id,[])
        if observation_ids is None:return entries
        if not isinstance(observation_ids,list) or not observation_ids:
            raise ValueError('search_views_ready requires a nonempty observation_ids list')
        lookup={x['observation_id']:x for x in entries}
        if any(not isinstance(uid,str) or uid not in lookup for uid in observation_ids):
            raise ValueError('search view ID was not captured in the active node')
        return [lookup[uid] for uid in dict.fromkeys(observation_ids)]

    def handoff(self,node_id,observation_ids):
        entries=self.select(node_id,observation_ids)
        if all(e['observation_id'] in self.presented.get(node_id,set()) for e in entries):
            raise ValueError('all submitted search images were already shown to the planner; choose a checked viewpoint motion or report its concrete blocker, not repeated capture')
        return entries

    def mark_presented(self,node_id,entries):
        self.presented.setdefault(node_id,set()).update(e['observation_id'] for e in entries)
