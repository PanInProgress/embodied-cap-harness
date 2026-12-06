"""Calibrated geometry sampling; raw observations remain untouched."""
import numpy as np
from embodied_cap_harness.world.world_types import Observation

def geometry_view(frame):
    h,w=frame.depth.shape
    if (h,w)!=(480,640):return frame
    # HarnessVLN samples original pixel centres 2,6,10,... .
    transform=np.eye(4)
    transform[0,0]=transform[1,1]=.25
    transform[0,2]=transform[1,2]=-.5
    return Observation(frame.observation_id,frame.camera_id,frame.step,frame.timestamp,
        frame.depth[2::4,2::4],transform@frame.world_to_pixel,
        frame.self_mask[2::4,2::4],frame.uncertain_mask[2::4,2::4],
        None if frame.rgb is None else frame.rgb[2::4,2::4])
