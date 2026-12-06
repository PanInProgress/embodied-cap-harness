"""One query interface for live consumers and pinned historical snapshots."""
import numpy as np


def state_summary(states):
    states=np.asarray(states)
    occupied=int((states==2).sum());unknown=int((states==0).sum())
    return dict(state='blocked' if occupied else 'unknown' if unknown else 'clear',
                samples=len(states),unknown=unknown,occupied=occupied)


def corridor_samples(start,end,radius=.025):
    start,end=np.asarray(start,float),np.asarray(end,float);delta=end-start;length=np.linalg.norm(delta)
    if length<1e-9:return end.reshape(1,3)
    direction=delta/length;side=np.cross(direction,np.eye(3)[np.argmin(np.abs(direction))]);side/=np.linalg.norm(side)
    other=np.cross(direction,side)
    offsets=[np.zeros(3)]+[radius*(np.cos(a)*side+np.sin(a)*other) for a in np.arange(8)*np.pi/4]
    points=start+np.linspace(min(length,2*radius),length,max(2,int(length/.012)+1))[:,None]*direction
    return (points[:,None,:]+offsets).reshape(-1,3)


class WorldQueries:
    def __init__(self,service,snapshot=None):self._service=service;self._pinned=snapshot
    def snapshot(self):return self._pinned if self._pinned is not None else self._service.snapshot()
    @property
    def views(self):return self.snapshot().current
    @property
    def robot_spheres(self):return ()

    def evidence_snapshot(self):return WorldQueries(self._service,self.snapshot())

    def capture_dependency(self,**kwargs):
        from embodied_cap_harness.contracts.execution_contract import capture_dependency
        return capture_dependency(self.snapshot(),**kwargs)

    def validate_dependency(self,dependency):
        from embodied_cap_harness.contracts.execution_contract import validate_dependency
        return validate_dependency(dependency,self.snapshot())

    def get_changes(self,dependency):
        snap=self.snapshot()
        changes=snap.changes[dependency.change_count:]
        if dependency.region:
            low,high=np.asarray(dependency.region)
            changes=tuple(c for c in changes if np.all(np.asarray(c.high)>=low)
                          and np.all(np.asarray(c.low)<=high))
        from dataclasses import asdict
        return dict(world_revision=snap.version,changes=[asdict(c) for c in changes],
                    applicability=self.validate_dependency(dependency))

    def classify_points(self,points,step=None,use_history=True,use_self_memory=True):
        result=self._service.query_points(points,self.snapshot(),allow_remembered=use_history and use_self_memory)
        return np.asarray(result.states,dtype=np.uint8),result.as_dict()

    def corridor(self,start,end,step=None,use_history=True):
        import copy
        snap=self.snapshot()
        cache=getattr(self._service,'_corridor_cache',None)
        key=(id(snap),np.asarray(start,float).tobytes(),np.asarray(end,float).tobytes(),use_history)
        if cache is not None and key in cache:
            self._service.performance['corridor_hits']+=1
            return copy.deepcopy(cache[key][1])
        points=corridor_samples(start,end)
        result=self._service.query_points(points,snap,allow_remembered=use_history)
        states=np.asarray(result.states)
        dependency=self.capture_dependency(support_ids=result.support_ids,
            region=(tuple(points.min(axis=0)),tuple(points.max(axis=0))))
        answer=dict(state='blocked' if result.verdict=='violated' else 'unknown' if result.verdict=='insufficient' else 'clear',
            samples=len(states),unknown=int((states==0).sum()),occupied=int((states==2).sum()),
            observed_step=self.snapshot().step,world_revision=result.revision,
            knowledge=list(result.knowledge),support_ids=list(result.support_ids),
            validity_conditions=list(result.conditions),query_backend='persistent_world',
            applicability='evaluated_at_snapshot',dependency=dependency.as_dict(),
            execution_status='blocked' if result.verdict=='violated' else 'evidence_insufficient' if result.verdict=='insufficient' else 'geometry_supported',
            authorization_scope='sampled_corridor_only;not_full_robot_motion')
        if cache is not None:
            cache[key]=(snap,copy.deepcopy(answer))
            while len(cache)>64:cache.pop(next(iter(cache)))
        return answer

    def audit_corridor(self,start,end,step=None):return self.audit_points(corridor_samples(start,end),step)

    def audit_points(self,points,step=None,include_free=False):
        points=np.asarray(points,float).reshape(-1,3);snap=self.snapshot()
        result=self._service.query_points(points,snap)
        records=[]
        for i,state in enumerate(result.states):
            if state==1 and not include_free:continue
            records.append(dict(index=i,state=state,point=points[i].tolist(),knowledge=result.knowledge[i],
                views=[dict(f.explain(points[i:i+1])[0],age_steps=snap.step-f.step) for f in snap.current]))
        return dict(summary=dict(state='blocked' if result.verdict=='violated' else 'unknown' if result.verdict=='insufficient' else 'clear',
            samples=len(points),unknown=len(result.missing_indices),occupied=result.states.count(2),
            world_revision=snap.version,support_ids=list(result.support_ids)),
            unknown_points=[p for p in records if p['state']==0],occupied_points=[p for p in records if p['state']==2],
            free_points=[p for p in records if p['state']==1],query=result.as_dict())

    def ray_evidence(self,origin,target,step=None,spacing=.02):
        origin,target=np.asarray(origin),np.asarray(target)
        count=max(2,int(np.ceil(np.linalg.norm(target-origin)/spacing)))
        points=origin+(target-origin)*np.linspace(.02,.98,count)[:,None]
        result=self._service.query_points(points,self.snapshot());states=np.asarray(result.states)
        return dict(state='blocked' if (states==2).any() else 'unknown' if (states==0).any() else 'clear',
                    unknown_fraction=float(np.mean(states==0)),unknown_cells=int((states==0).sum()),
                    occupied_cells=int((states==2).sum()),samples=count,support_ids=list(result.support_ids))

    def query_region(self,low,high):
        snap=self.snapshot();low,high=np.asarray(low),np.asarray(high)
        from embodied_cap_harness.world.grid_surfaces import region_surfaces
        return dict(world_revision=snap.version,
            surfaces=tuple(region_surfaces(snap.surfaces,low,high)),
            entities=tuple(e for e in snap.entities.values() if np.all(np.asarray(e.position)+np.asarray(e.size)/2>=low)&np.all(np.asarray(e.position)-np.asarray(e.size)/2<=high)))

    def navigation_view(self,low,high,resolution=.05,height_band=(.05,1.2)):
        """Derived sparse 2-D obstacle view; unlisted cells remain unobserved."""
        region=self.query_region(low,high);cells=set()
        for surface in region['surfaces']:
            if height_band[0]<=surface.position[2]<=height_band[1]:
                cells.add(tuple(np.floor(np.asarray(surface.position[:2])/resolution).astype(int)))
        return dict(world_revision=region['world_revision'],resolution=resolution,
                    occupied_cells=tuple(sorted(cells)),unlisted='not_certified_free')

    def navigation_grid(self,center_xy,size=480,resolution=.05,height_band=(.05,1.2)):
        """On-demand 24m square obstacle projection. Unknown is never free."""
        center=np.asarray(center_xy,float)
        if center.shape!=(2,) or size<=0 or resolution<=0:raise ValueError('invalid navigation grid')
        origin=center-size*resolution/2
        low=np.r_[origin,height_band[0]];high=np.r_[origin+size*resolution,height_band[1]]
        region=self.query_region(low,high)
        grid=np.zeros((size,size),dtype=np.uint8)
        if region['surfaces']:
            points=np.array([s.position for s in region['surfaces']])
            cells=np.floor((points[:,:2]-origin)/resolution).astype(int)
            valid=np.all((cells>=0)&(cells<size),axis=1);cells=cells[valid]
            grid[cells[:,1],cells[:,0]]=2
        return dict(world_revision=region['world_revision'],origin_xy=origin,
                    resolution=resolution,grid=grid,states={0:'unknown',2:'observed_surface'},
                    applicability='obstacle_projection_not_traversability_certificate')
