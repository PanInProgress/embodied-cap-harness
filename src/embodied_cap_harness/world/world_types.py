"""Immutable records for the replacement world model. No simulator dependency."""
from dataclasses import dataclass, field
from types import MappingProxyType
import numpy as np


def immutable_array(value):
    array=np.ascontiguousarray(value)
    return np.frombuffer(array.tobytes(),dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True)
class Observation:
    observation_id: str
    camera_id: str
    step: int
    timestamp: float
    depth: np.ndarray
    world_to_pixel: np.ndarray
    self_mask: np.ndarray
    uncertain_mask: np.ndarray
    rgb: object = None
    calibration_revision: str = 'integer_centers_v2'

    def __post_init__(self):
        for name in ('depth','world_to_pixel','self_mask','uncertain_mask'):
            value=np.asarray(getattr(self,name),dtype=bool) if name in ('self_mask','uncertain_mask') else getattr(self,name)
            object.__setattr__(self,name,immutable_array(value))
        if self.rgb is not None:object.__setattr__(self,'rgb',immutable_array(self.rgb))
        if self.depth.ndim!=2 or self.world_to_pixel.shape!=(4,4):raise ValueError('invalid camera geometry')
        if self.self_mask.shape!=self.depth.shape or self.uncertain_mask.shape!=self.depth.shape:raise ValueError('invalid masks')
        if not np.all(np.isfinite(self.world_to_pixel)) or abs(np.linalg.det(self.world_to_pixel))<1e-12:raise ValueError('invalid calibration')
        if not np.isfinite(self.timestamp):raise ValueError('invalid timestamp')

    def project(self,points):
        xyz=np.asarray(points,float).reshape(-1,3)
        projected=np.c_[xyz,np.ones(len(xyz))]@self.world_to_pixel.T
        z=projected[:,2];uv=projected[:,:2]/np.where(z>0,z,1)[:,None]
        uv=np.rint(uv).astype(int);h,w=self.depth.shape
        valid=(z>0)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
        return uv,z,valid

    def measurements(self,points,margin=.015):
        uv,z,inside=self.project(points);n=len(z)
        measured=np.full(n,np.nan);own=np.zeros(n,bool);ambiguous=own.copy()
        indices=np.flatnonzero(inside);u,v=uv[inside].T
        measured[indices]=self.depth[v,u];own[indices]=self.self_mask[v,u]
        ambiguous[indices]=self.uncertain_mask[v,u]
        valid=inside&np.isfinite(measured)&(measured>.05)&(measured<5)
        free=valid&(z<measured-margin)&~ambiguous
        surface=valid&(np.abs(z-measured)<=margin)&~own&~ambiguous
        hidden=valid&(z>measured+margin)
        states=np.where(surface,2,np.where(free,1,0)).astype(np.uint8)
        return states,dict(uv=uv,z=z,measured=measured,inside=inside,valid=valid,
                           self_hit=own,ambiguous=ambiguous,hidden=hidden)

    def classify(self,points,depth_margin=.015):
        return self.measurements(points,depth_margin)[0]

    def explain(self,points,depth_margin=.015):
        states,data=self.measurements(points,depth_margin);rows=[]
        for i,state in enumerate(states):
            reason=('outside_fov' if not data['inside'][i] else 'invalid_depth' if not data['valid'][i]
                else 'self_occluded' if data['self_hit'][i] and state!=1
                else 'measurement_conflict' if data['ambiguous'][i]
                else 'surface' if state==2 else 'free' if state==1 else 'external_occluded')
            rows.append(dict(observation_id=self.observation_id,camera_id=self.camera_id,step=self.step,
                pixel=data['uv'][i].tolist(),camera_depth_m=float(data['z'][i]),
                measured_depth_m=float(data['measured'][i]) if data['valid'][i] else None,
                reason=reason,occluder_source='robot_model' if data['self_hit'][i] else 'unresolved'))
        return rows

    def robot_surface_mask(self,points):
        return self.measurements(points)[1]['self_hit']


@dataclass(frozen=True)
class Surface:
    surface_id: int
    position: tuple
    normal: tuple
    weight: int
    support_ids: tuple
    last_seen_step: int
    uncertainty: float = .004
    owner_id: object = None


@dataclass(frozen=True)
class Entity:
    entity_id: int
    position: tuple
    size: tuple
    points: tuple
    appearance: tuple
    support_ids: tuple
    first_seen_step: int
    last_seen_step: int
    visibility: str = 'observed'
    identity_revision: int = 1
    label: str = 'unknown'
    velocity: tuple = (0.,0.,0.)
    uncertainty: float = .01
    status: str = 'tracked'
    absent_confirmations: int = 0
    kind: str = 'geometric_instance'


@dataclass(frozen=True)
class Part:
    part_id: int
    parent_id: object
    surface_id: int
    local_offset: tuple
    position: tuple
    normal: tuple
    support_ids: tuple
    observed_step: int
    uncertainty: float
    status: str
    revision: int = 1


@dataclass(frozen=True)
class Change:
    step: int
    timestamp: float
    low: tuple
    high: tuple
    reason: str
    entity_id: object = None


@dataclass(frozen=True)
class Detection:
    observation_id: str
    points: tuple
    appearance: tuple = ()

    def __post_init__(self):
        points=np.asarray(self.points,float)
        if points.size==0:points=np.empty((0,3))
        if points.ndim!=2 or points.shape[1]!=3 or not np.all(np.isfinite(points)):raise ValueError('invalid detection points')
        object.__setattr__(self,'points',tuple(map(tuple,points.tolist())))
        object.__setattr__(self,'appearance',tuple(float(x) for x in self.appearance))


@dataclass(frozen=True)
class RobotRecord:
    step: int
    timestamp: float
    values: tuple
    source: str = 'proprioception'


@dataclass(frozen=True)
class SemanticAssertion:
    assertion_id: int
    entity_id: int
    identity_revision: int
    label: str
    support_ids: tuple
    step: int
    source: str = 'asynchronous_semantic_model'


@dataclass(frozen=True)
class Relation:
    relation_id: int
    kind: str
    subject: str
    object: str
    support_ids: tuple
    step: int
    status: str = 'hypothesis'


@dataclass(frozen=True)
class InteractionRecord:
    action_id: int
    node_id: str
    operation: str
    arguments_json: str
    step: int
    status: str
    reason: str
    motion_steps: int
    support_ids: tuple


@dataclass(frozen=True)
class QueryResult:
    verdict: str
    states: tuple
    knowledge: tuple
    support_ids: tuple
    revision: int
    missing_indices: tuple
    conditions: tuple = ()
    uncertainty: tuple = ()

    def as_dict(self):
        return dict(verdict=self.verdict,states=list(self.states),knowledge=list(self.knowledge),
                    support_ids=list(self.support_ids),world_revision=self.revision,
                    missing_indices=list(self.missing_indices),validity_conditions=list(self.conditions),
                    uncertainty_m=list(self.uncertainty))


@dataclass(frozen=True)
class WorldSnapshot:
    version: int
    step: int
    timestamp: float
    observations: object
    surfaces: object
    entities: object
    parts: object
    keyframes: tuple
    current: tuple
    changes: tuple
    events: tuple
    robot: object = None
    semantic_assertions: tuple = ()
    relations: tuple = ()
    interactions: tuple = ()
    change_index: object = None

    @property
    def slots(self):
        # Read-only DTO projection for existing execution clients; no old
        # updater, lifecycle machine or geometry state is kept behind it.
        from embodied_cap_harness.contracts.types import Slot,Pose6D,Lifecycle
        return MappingProxyType({e.entity_id:Slot(e.entity_id,
            Pose6D(immutable_array(e.position),immutable_array(np.eye(3)),
                   immutable_array(np.eye(6)*e.uncertainty**2)),immutable_array(e.size),
            lifecycle=Lifecycle.RETIRED if e.status=='removed' else Lifecycle.ACTIVE,
            label=e.label,last_seen_step=e.last_seen_step,n_points=len(e.points),
            surface_points=e.points,centroid_var=e.uncertainty**2,confirm_frames=len(e.support_ids))
            for e in self.entities.values()})

    def get(self,entity_id):return self.slots.get(entity_id)
