"""Part references read the unified world; no private image tracker is run."""
import numpy as np


class PartHandle:
    def __init__(self,world,part_id):self.world=world;self.part_id=part_id
    @property
    def record(self):return self.world.read_part(self.part_id)
    @property
    def point(self):return np.asarray(self.record.position)
    @property
    def normal(self):return np.asarray(self.record.normal)
    @property
    def covariance(self):return np.eye(3)*self.record.uncertainty**2
    @property
    def observed_step(self):return self.record.observed_step
    @property
    def visible(self):return self.record.status=='tracked'
    @property
    def revision(self):return self.record.revision
    @property
    def normal_samples(self):return len(self.record.support_ids)
    @property
    def normal_uncertainty_rad(self):return .05 if self.record.status in ('tracked','remembered') else float('inf')
    @property
    def velocity(self):
        e=self.world.read_entity(self.record.parent_id)
        return np.asarray(e.velocity if e else (0,0,0))
    def update(self,views=None):return self.world.resolve_part(self.part_id)['verdict']=='supported'
    def geometry_snapshot(self,offset=.12):
        result=self.world.resolve_part(self.part_id);p=result['part']
        point=np.asarray(p.position);normal=np.asarray(p.normal)
        return dict(revision=p.revision,world_revision=result['world_revision'],
            observed_step=p.observed_step,visible=self.visible,point=point,normal=normal,
            covariance=np.eye(3)*result['uncertainty']**2,normal_uncertainty_rad=self.normal_uncertainty_rad,
            ready=result['verdict']=='supported',preapproach=point+offset*normal,
            support_ids=p.support_ids,part_id=p.part_id,parent_id=p.parent_id)


class MeasuredPartHandle(PartHandle):
    """A measured location on a part, not the part's coarse fusion anchor."""
    def __init__(self,world,part_id,target_ref):
        super().__init__(world,part_id);self.target_ref=target_ref
    def _measurement(self):
        from embodied_cap_harness.perception.target_measurements import resolve_measurement
        return resolve_measurement(self.world,self.target_ref)
    @property
    def point(self):return np.asarray(self._measurement()['position'])
    @property
    def normal(self):return np.asarray(self._measurement()['normal'])
    def update(self,views=None):return self._measurement()['status']=='localized'
    def geometry_snapshot(self,offset=.12):
        result=super().geometry_snapshot(offset);measurement=self._measurement()
        point=np.asarray(measurement['position']);normal=np.asarray(measurement['normal'])
        result.update(point=point,normal=normal,preapproach=point+offset*normal,
            ready=result['ready'] and measurement['status']=='localized',target_ref=self.target_ref)
        return result
