"""Read-only spatial mask descriptors, never semantic instance certificates."""
import numpy as np
from scipy.ndimage import label,find_objects

def describe_components(frame,mask,position=None):
    mask=np.asarray(mask,bool);labels,count=label(mask)
    areas=np.bincount(labels.ravel(),minlength=count+1);rows=[]
    for uid,window in enumerate(find_objects(labels),1):
        if window is None:continue
        part=labels[window]==uid;depth=frame.depth[window][part]
        valid=np.isfinite(depth)&(depth>.05)&(depth<5)
        rows.append(dict(component_id=uid,area_pixels=int(areas[uid]),
            box=[window[1].start,window[0].start,window[1].stop,window[0].stop],
            valid_depth_fraction=float(valid.mean()),
            median_depth_m=float(np.median(depth[valid])) if valid.any() else None,
            robot_fraction=float(frame.self_mask[window][part].mean()),
            uncertain_fraction=float(frame.uncertain_mask[window][part].mean())))
    selected=None
    if position is not None:
        uv,_,inside=frame.project([position])
        if inside[0]:selected=int(labels[uv[0,1],uv[0,0]]) or None
    y,x=np.where(mask);bbox_area=int((x.max()-x.min()+1)*(y.max()-y.min()+1)) if len(x) else 0
    return labels,dict(connectivity=4,component_count=count,components=rows,
        point_component_id=selected,bbox_fill_ratio=float(mask.sum()/bbox_area) if bbox_area else 0.,
        semantic_status='unknown; component membership and point location do not prove object or part identity')
