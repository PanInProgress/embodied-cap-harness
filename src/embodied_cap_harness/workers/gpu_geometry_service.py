"""Persistent CUDA geometry RPC. Geometry cells index surfaces, not occupancy."""
import json
import os
from pathlib import Path
import sys
import traceback
import numpy as np
import torch

def cloud(data,resolution):
    z=torch.as_tensor(data['depth'],device='cuda',dtype=torch.float64)
    mask=torch.as_tensor(data['mask'],device='cuda',dtype=torch.bool)
    transform=torch.as_tensor(data['inverse'],device='cuda',dtype=torch.float64)
    h,w=z.shape
    stride=1 if (h,w)==(120,160) else 3
    yy,xx=torch.meshgrid(torch.arange(1,h-1,stride,device='cuda'),torch.arange(1,w-1,stride,device='cuda'),indexing='ij')
    depth=z[yy,xx]
    def back(u,v,d):return (torch.stack((u*d,v*d,d,torch.ones_like(d)),dim=-1)@transform.T)[...,:3]
    points=back(xx,yy,depth)
    left,right,up,down=z[yy,xx-1],z[yy,xx+1],z[yy-1,xx],z[yy+1,xx]
    normals=torch.linalg.cross(back(xx+1,yy,right)-back(xx-1,yy,left),back(xx,yy+1,down)-back(xx,yy-1,up))
    norm=torch.linalg.vector_norm(normals,dim=-1)
    smooth=torch.stack(((left-depth).abs(),(right-depth).abs(),(up-depth).abs(),(down-depth).abs())).amax(dim=0)<.03
    valid=torch.isfinite(depth)&(depth>.05)&(depth<5)&~mask[yy,xx]&smooth&torch.isfinite(norm)&(norm>1e-9)
    normals=normals/torch.clamp(norm[...,None],min=1e-9)
    normals[torch.sum(normals*(transform[:3,3]-points),dim=-1)<0]*=-1
    points,normals=points[valid],normals[valid]
    # Select an actual measured point per spatial cell and normal octant.
    # Do not average across corners or manufacture unobserved surface points.
    keys=torch.cat((torch.floor(points/resolution).long(),(normals>=0).long()),dim=1)
    _,groups=torch.unique(keys,dim=0,return_inverse=True)
    first=torch.full((int(groups.max())+1 if len(groups) else 0,),len(points),device='cuda',dtype=torch.long)
    first.scatter_reduce_(0,groups,torch.arange(len(points),device='cuda'),reduce='amin')
    return dict(points=points[first].cpu().numpy(),normals=normals[first].cpu().numpy())

for line in sys.stdin:
    try:
        request=json.loads(line)
        with np.load(request['source']) as data:
            if request['operation']=='cloud':result=cloud(data,request['resolution'])
            elif request['operation']=='semantic':
                import runpy,contextlib
                if os.environ.get('SAM3_REPO'):sys.path.insert(0,os.environ['SAM3_REPO'])
                with contextlib.redirect_stdout(sys.stderr):
                    sys.argv=request['argv']
                    if request['kind']!='sam':raise ValueError('Only SAM is enabled for semantic segmentation')
                    runpy.run_path(str(Path(__file__).resolve().with_name('sam3_box_infer.py')),run_name='__main__')
                result=dict(completed=np.array(True))
            elif request['operation']=='labels':
                import runpy,tempfile
                from pathlib import Path
                with tempfile.TemporaryDirectory() as folder:
                    source=Path(folder)/'depth.npy';target=Path(folder)/'labels.npy'
                    np.save(source,data['depth'])
                    sys.argv=['gpu_depth_labels.py',str(source),str(target),*map(str,request['parameters'])]
                    runpy.run_path(str(Path(__file__).resolve().with_name('gpu_depth_labels.py')),run_name='gpu_labels')
                    result=dict(labels=np.load(target))
            else:raise ValueError('unknown operation')
        np.savez(request['target'],**result)
        print(json.dumps(dict(ok=True)),flush=True)
    except Exception as error:
        traceback.print_exc(file=sys.stderr)
        print(json.dumps(dict(ok=False,error=str(error))),flush=True)

