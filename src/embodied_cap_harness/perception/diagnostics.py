"""Explicit projection diagnostics; candidates never become contact points automatically."""
import numpy as np


class EvidenceDiagnostic(ValueError):
    def __init__(self,diagnostic):
        import json
        self.diagnostic=diagnostic
        super().__init__('interaction point must project inside clean source part mask: '+json.dumps(diagnostic))


def diagnose(frame,mask,position):
    p=np.asarray(position,float)
    if p.shape!=(3,) or not np.isfinite(p).all():raise ValueError('finite world position required')
    q=frame.world_to_pixel@np.r_[p,1.]
    uv=q[:2]/q[2] if q[2]>0 else np.array([-1.,-1.])
    u,v=np.rint(uv).astype(int);h,w=mask.shape
    inside=bool(q[2]>0 and 0<=u<w and 0<=v<h)
    clean=mask&~frame.self_mask&~frame.uncertain_mask
    y,x=np.where(clean)
    flags=dict(inside_image=inside,inside_mask=bool(inside and mask[v,u]),
        robot_self_mask=bool(inside and frame.self_mask[v,u]),uncertain_boundary=bool(inside and frame.uncertain_mask[v,u]))
    failure=None if flags['inside_mask'] and not flags['robot_self_mask'] and not flags['uncertain_boundary'] else (
        'outside_image' if not inside else 'outside_mask' if not flags['inside_mask'] else
        'robot_self_mask' if flags['robot_self_mask'] else 'uncertain_boundary')
    return dict(failure_code=failure,reason=failure,projected_uv=uv.tolist(),pixel=[int(u),int(v)],
        observation_id=frame.observation_id,frame='world',position=p.tolist(),**flags,
        clean_mask_bbox=[int(x.min()),int(y.min()),int(x.max()),int(y.max())] if len(x) else None,
        clean_mask_bbox_convention='inclusive integer pixel centers',
        recovery='query perception.measure source_pixels/points, compute and display another supported point; or reobserve')
