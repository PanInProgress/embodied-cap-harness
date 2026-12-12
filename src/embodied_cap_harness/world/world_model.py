"""Persistent surface/coverage world, single writer and snapshot-based queries.

Surface hash cells index measured surface patches, NOT occupied/free voxels.
Current images update a world; they do not replace the world at each action.
"""
import json
import hashlib
import threading
from pathlib import Path
from dataclasses import asdict,replace
from types import MappingProxyType
from collections import defaultdict
from contextlib import contextmanager
import numpy as np
from embodied_cap_harness.world.world_types import (Observation,Surface,Entity,Part,Change,Detection,
                          QueryResult,WorldSnapshot)
from embodied_cap_harness.contracts.types import Event
from embodied_cap_harness.world.world_types import RobotRecord,SemanticAssertion,Relation,InteractionRecord
from embodied_cap_harness.world.world_queries import WorldQueries
from embodied_cap_harness.contracts.execution_contract import capture_dependency
from embodied_cap_harness.world.world_memory import WorldMemory


class WorldService(WorldQueries,WorldMemory):
    def __init__(self,evidence_root=None,surface_resolution=.015,process_noise=.002,archive_all=False,max_keyframes=24):
        WorldQueries.__init__(self,self)
        self.evidence_root=Path(evidence_root) if evidence_root else None
        self.resolution=surface_resolution;self.process_noise=process_noise
        self._lock=threading.RLock();self._version=0;self._step=-1;self._time=0.
        from embodied_cap_harness.world.grid_surfaces import GridSurfaces
        self._observations={};self._raw={};self._surfaces=GridSurfaces(surface_resolution);self._cells=defaultdict(list)
        self._entities={};self._parts={};self._keyframes={};self._current=()
        self._changes=[];self._events=[];self._next_surface=1;self._next_entity=1;self._next_part=1
        self._token=object();self.observation_rejections=[]
        self._robot=None;self._semantic_assertions=[];self._relations=[];self._interactions=[]
        self._archive_writer=None
        self.archive_all=archive_all;self.max_keyframes=max_keyframes
        self._init_memory()
        self.target_measurements={};self._next_measurement=0
        self._subgoal_machines={}
        from embodied_cap_harness.world.episode_records import EpisodeRecords
        self.episode_records=EpisodeRecords(lambda oid:oid in self._observations)
        self.semantic_query_history=[]
        self._snapshot_cache=None;self._corridor_cache={}
        self.performance={'snapshot_builds':0,'snapshot_hits':0,'corridor_hits':0,'association_updates':0}

    def latest_observations(self):
        """Immutable current synchronized frames; historical frames stay historical."""
        with self._lock:return tuple(self._current)

    def register_subgoal(self,subgoal_id,*,goal,states,initial,transitions,terminal=()):
        from embodied_cap_harness.planning.subgoal_machine import SubgoalMachine
        with self._lock:
            if not subgoal_id or subgoal_id in self._subgoal_machines:
                raise ValueError('subgoal ID must be nonempty and unique')
            machine=SubgoalMachine(goal,states,initial,transitions,terminal)
            self._subgoal_machines[subgoal_id]=machine
            return machine.snapshot()

    def advance_subgoal(self,subgoal_id,event,verdict,evidence_ids=(),*,reason):
        with self._lock:
            return self._subgoal_machines[subgoal_id].advance(
                event,verdict,evidence_ids,reason=reason,
                evidence_check=lambda oid:oid in self._observations)

    def subgoal_records(self):
        with self._lock:
            return {key:machine.snapshot() for key,machine in self._subgoal_machines.items()}

    def record_semantic_proposals(self,frame,records):
        with self._lock:
            self._snapshot_cache=None
            self.semantic_query_history=(self.semantic_query_history+records)[-64:]
            self._keyframes[frame.observation_id]=frame
            while len(self._keyframes)>self.max_keyframes:self._keyframes.pop(next(iter(self._keyframes)))
            self._raw[frame.observation_id]=frame
            if self.evidence_root:
                self.evidence_root.mkdir(parents=True,exist_ok=True)
                with (self.evidence_root/'semantic_proposals.jsonl').open('a',encoding='utf8') as output:
                    for record in records:output.write(json.dumps(record,ensure_ascii=False)+'\n')

    def snapshot(self):
        with self._lock:
            if self._snapshot_cache is not None and self._snapshot_cache.version==self._version:
                self.performance['snapshot_hits']+=1;return self._snapshot_cache
            self.performance['snapshot_builds']+=1
            from embodied_cap_harness.world.grid_surfaces import SurfaceView
            changes=tuple(self._changes)
            bounds=np.asarray([tuple(c.low)+tuple(c.high)+(c.timestamp,) for c in changes],dtype=float).reshape(-1,7)
            bounds.setflags(write=False)
            snapshot=WorldSnapshot(self._version,self._step,self._time,
                MappingProxyType(dict(self._observations)),SurfaceView(self._surfaces.copy()),
                MappingProxyType(dict(self._entities)),MappingProxyType(dict(self._parts)),
                tuple(self._keyframes.values()),self._current,changes,tuple(self._events),
                self._robot,tuple(self._semantic_assertions),tuple(self._relations),tuple(self._interactions),
                (changes,bounds))
            self._snapshot_cache=snapshot
            return snapshot

    def read_part(self,part_id):
        with self._lock:return self._parts[part_id]

    def read_entity(self,entity_id):
        with self._lock:return self._entities.get(entity_id)

    @contextmanager
    def _transaction(self):
        with self._lock:
            self._snapshot_cache=None;self._corridor_cache.clear()
            names=('_observations','_raw','_surfaces','_entities','_parts','_keyframes')
            backup={name:getattr(self,name).copy() for name in names}
            backup['_cells']=defaultdict(list,{k:list(v) for k,v in self._cells.items()})
            backup.update(places=self.places.copy(),observation_memory=list(self.observation_memory),
                failure_memory=list(self.failure_memory),current_place_id=self.current_place_id)
            backup.update({name:list(getattr(self,name)) for name in
                ('_changes','_events','_semantic_assertions','_relations','_interactions')})
            backup.update({name:getattr(self,name) for name in
                ('_current','_robot','_version','_step','_time','_next_surface','_next_entity','_next_part')})
            try:yield
            except Exception:
                for name,value in backup.items():setattr(self,name,value)
                raise
            finally:self._snapshot_cache=None

    def _event(self,kind,ids=(),detail=''):
        self._events.append(Event(self._step,kind,tuple(ids),detail,self._version))

    @property
    def views(self):return self.snapshot().current
    @property
    def robot_spheres(self):return ()

    def _archive(self,frame):
        record=dict(observation_id=frame.observation_id,camera_id=frame.camera_id,step=frame.step,
            timestamp=frame.timestamp,calibration_revision=frame.calibration_revision)
        synchronized=(self._robot is not None and self._robot.step==frame.step
                      and self._robot.timestamp==frame.timestamp)
        record['robot_state']=asdict(self._robot) if synchronized else None
        if self.evidence_root and self.archive_all:
            folder=self.evidence_root/'observations';folder.mkdir(parents=True,exist_ok=True)
            name=hashlib.sha256(frame.observation_id.encode()).hexdigest()+'.npz'
            path=folder/name
            if self._archive_writer is None:
                from embodied_cap_harness.world.evidence_archive import EvidenceArchive
                self._archive_writer=EvidenceArchive()
            self._archive_writer.submit(path,frame)
            record['blob']='observations/'+name
        else:self._raw[frame.observation_id]=frame
        self._observations[frame.observation_id]=MappingProxyType(record)

    def flush_evidence(self):
        if self._archive_writer is not None:self._archive_writer.flush()

    def retain_episode_evidence(self):
        """Retain observations before RAM eviction, without changing measured state."""
        if self.evidence_root is None:raise ValueError('episode evidence directory required')
        retained=dict(self._raw)
        retained.update({f.observation_id:f for f in self._current})
        retained.update(self._keyframes)
        self.archive_all=True
        for uid,frame in retained.items():
            prior=dict(self._observations.get(uid,{}))
            self._archive(frame)
            if prior:
                prior['blob']=self._observations[uid]['blob']
                self._observations[uid]=MappingProxyType(prior)
        self.flush_evidence()

    def close(self):
        if self._archive_writer is not None:self._archive_writer.close()

    @staticmethod
    def _cloud(frame,stride=3):
        h,w=frame.depth.shape
        yy,xx=np.mgrid[1:h-1:stride,1:w-1:stride];z=frame.depth[yy,xx]
        valid=np.isfinite(z)&(z>.05)&(z<5)&~frame.self_mask[yy,xx]&~frame.uncertain_mask[yy,xx]
        inverse=np.linalg.inv(frame.world_to_pixel)
        def back(u,v,depth):
            return np.stack([u*depth,v*depth,depth,np.ones_like(depth)],axis=-1)@inverse.T
        points=back(xx,yy,z)[...,:3]
        left,right=frame.depth[yy,xx-1],frame.depth[yy,xx+1]
        up,down=frame.depth[yy-1,xx],frame.depth[yy+1,xx]
        tang1=back(xx+1,yy,right)[...,:3]-back(xx-1,yy,left)[...,:3]
        tang2=back(xx,yy+1,down)[...,:3]-back(xx,yy-1,up)[...,:3]
        normals=np.cross(tang1,tang2);norm=np.linalg.norm(normals,axis=-1)
        smooth=np.maximum.reduce([np.abs(left-z),np.abs(right-z),np.abs(up-z),np.abs(down-z)])<.03
        valid &= smooth & np.isfinite(norm)&(norm>1e-9)
        normals=normals/np.maximum(norm[...,None],1e-9)
        toward=inverse[:3,3]-points
        normals[np.sum(normals*toward,axis=-1)<0]*=-1
        return points[valid],normals[valid]

    def ingest(self,frames,detections=(),robot_state=None,update_entities=True):
        """One atomic multi-camera update; observations must share a timestamp."""
        frames=tuple(frames)
        detections=tuple(detections)
        if not frames:raise ValueError('empty observation batch')
        if len({f.step for f in frames})!=1 or len({f.timestamp for f in frames})!=1:
            raise ValueError('unsynchronized observation batch')
        if len({f.camera_id for f in frames})!=len(frames):raise ValueError('duplicate camera')
        with self._transaction():
            if frames[0].step<self._step:raise ValueError('out of order observation')
            if frames[0].step==self._step:return self.snapshot()
            if frames[0].timestamp<self._time:raise ValueError('out of order timestamp')
            ids={f.observation_id for f in frames}
            if len(ids)!=len(frames) or ids&self._observations.keys():raise ValueError('reused observation id')
            if any(d.observation_id not in ids for d in detections):raise ValueError('detection references unknown frame')
            if robot_state is not None and (robot_state.step!=frames[0].step or robot_state.timestamp!=frames[0].timestamp):
                raise ValueError('robot state and camera times differ')
            self._step=frames[0].step;self._time=frames[0].timestamp;self._version+=1
            self._current=frames
            if robot_state is not None:self._robot=robot_state
            for frame in frames:
                if frame.observation_id in self._observations:raise ValueError('reused observation id')
                self._archive(frame)
                previous=[f for f in self._keyframes.values() if f.camera_id==frame.camera_id]
                # Initially compact only exactly equivalent geometry. Do not
                # discard small view changes unless coverage redundancy is
                # actually proven; raw evidence is always archived.
                if previous:
                    old=previous[-1]
                    if (old.depth.shape==frame.depth.shape and
                        np.array_equal(old.world_to_pixel,frame.world_to_pixel) and
                        np.array_equal(old.depth,frame.depth,equal_nan=True) and
                        np.array_equal(old.self_mask,frame.self_mask) and
                        np.array_equal(old.uncertain_mask,frame.uncertain_mask)):
                        self._keyframes.pop(old.observation_id)
                selected=(not previous or self._step-previous[-1].step>=15)
                if previous and not selected:
                    a=np.linalg.inv(previous[-1].world_to_pixel);b=np.linalg.inv(frame.world_to_pixel)
                    va=a[:3,:3]@np.array([0.,0.,1.]);vb=b[:3,:3]@np.array([0.,0.,1.])
                    cosine=np.dot(va,vb)/max(1e-12,np.linalg.norm(va)*np.linalg.norm(vb))
                    selected=np.linalg.norm(a[:3,3]-b[:3,3])>.15 or cosine<np.cos(np.deg2rad(20))
                if selected:self._keyframes[frame.observation_id]=frame
            # A surface is removed only by positive free observations, never by
            # lack of visibility. Conflicting views keep it unresolved.
            before_surface_id=self._next_surface
            if self._surfaces:
                keys=list(self._surfaces);xyz=np.array([self._surfaces[k].position for k in keys])
                evidence=np.array([f.classify(xyz) for f in frames])
                removed=np.any(evidence==1,axis=0)&~np.any(evidence==2,axis=0)
                for i in np.flatnonzero(removed):
                    patch=self._surfaces.pop(keys[i]);p=np.asarray(patch.position)
                    self._changes.append(Change(self._step,self._time,tuple(p-.02),tuple(p+.02),'surface_removed',patch.owner_id))
                if removed.any():self._event('geometry_cleared',(),str(int(removed.sum())))
            ownership=self._associate(tuple(detections),frames) if update_entities else {}
            if update_entities:self.performance['association_updates']+=1
            for frame in frames:
                from embodied_cap_harness.perception.mapping_resolution import geometry_view
                geometry_frame=geometry_view(frame)
                if __import__('os').environ.get('HARNESS_GPU_PERCEPTION')=='1':
                    from embodied_cap_harness.runtime.gpu_client import call
                    geometry=call('cloud',dict(depth=geometry_frame.depth,
                        mask=geometry_frame.self_mask|geometry_frame.uncertain_mask,
                        inverse=np.linalg.inv(geometry_frame.world_to_pixel)),resolution=self.resolution)
                    points,normals=geometry['points'],geometry['normals']
                else:
                    points,normals=self._cloud(geometry_frame,stride=1 if geometry_frame is not frame else 3)
                # Preserve first matching detection, but evaluate bounds in batches.
                # This avoids a Python point-by-entity loop at camera resolution.
                owners=np.full(len(points),-1,dtype=np.int64)
                for entity_id,low,high in ownership.get(frame.observation_id,[]):
                    inside=(owners<0)&np.all(points>=low-.005,axis=1)&np.all(points<=high+.005,axis=1)
                    owners[inside]=entity_id
                from embodied_cap_harness.world.grid_surfaces import fuse
                fuse(self,frame,points,normals,owners)
            self._refresh_parts()
            while len(self._keyframes)>self.max_keyframes:self._keyframes.pop(next(iter(self._keyframes)))
            retained=set(self._keyframes)|{f.observation_id for f in frames}
            self._raw={oid:f for oid,f in self._raw.items() if oid in retained}
            self._remember_observation(frames)
            self._refresh_graph_relations()
            return self.snapshot()

    def _associate(self,detections,frames):
        by_id={f.observation_id:f for f in frames};groups=[]
        # Detections are observations, not objects. Preserve IDs on fragments;
        # ambiguous merges retain old identities instead of retiring them.
        for detection in detections:
            frame=by_id.get(detection.observation_id)
            if frame is None:raise ValueError('detection references unknown frame')
            points=np.asarray(detection.points,float).reshape(-1,3)
            points=points[frame.classify(points)==2]
            if not len(points):continue
            points=points[np.linspace(0,len(points)-1,min(96,len(points)),dtype=int)]
            groups.append((detection,points,points.mean(axis=0),np.ptp(points,axis=0)))
        assigned=defaultdict(list);ownership=defaultdict(list);seen=set()
        for detection,points,center,size in groups:
            possible=[]
            for e in self._entities.values():
                if e.status=='removed':continue
                old=np.asarray(e.points);distance=float(np.min(np.linalg.norm(points[:,None,:]-old[None,:,:],axis=2)))
                overlap=np.all(np.abs(center-np.asarray(e.position)) <= (size+np.asarray(e.size))/2+.025)
                appearance=(bool(e.appearance and detection.appearance) and
                    np.linalg.norm(np.asarray(e.appearance)-detection.appearance)<.12)
                if (distance<.03 and overlap) or (appearance and np.linalg.norm(center-e.position)<.20):
                    possible.append(e.entity_id)
            if not possible:
                for uid,items in assigned.items():
                    pending=np.concatenate([p for d,p in items])
                    if np.min(np.linalg.norm(points[:,None,:]-pending[None,:,:],axis=2))<.025:
                        possible.append(uid)
            if len(possible)>1:
                for uid in possible:
                    if uid in self._entities:
                        old=self._entities[uid]
                        self._entities[uid]=replace(old,status='ambiguous',visibility='ambiguous',
                            identity_revision=old.identity_revision+int(old.status!='ambiguous'))
                self._event('association_ambiguous',possible);seen.update(possible);continue
            uid=possible[0] if possible else self._next_entity
            if not possible:self._next_entity+=1
            assigned[uid].append((detection,points));seen.add(uid)
            ownership[detection.observation_id].append((uid,points.min(axis=0),points.max(axis=0)))
        for uid,observed in assigned.items():
            points=np.concatenate([p for d,p in observed]);center=points.mean(axis=0);size=np.ptp(points,axis=0)
            points=points[np.linspace(0,len(points)-1,min(128,len(points)),dtype=int)]
            support=tuple(dict.fromkeys(d.observation_id for d,p in observed));appearance=observed[0][0].appearance
            old=self._entities.get(uid)
            velocity=(0.,0.,0.);uncertainty=.01
            if old:
                delta=center-np.asarray(old.position)
                if np.linalg.norm(delta)>.04:
                    low=np.minimum(np.asarray(old.position)-np.asarray(old.size)/2,center-size/2)-.03
                    high=np.maximum(np.asarray(old.position)+np.asarray(old.size)/2,center+size/2)+.03
                    self._changes.append(Change(self._step,self._time,tuple(low),tuple(high),'entity_geometry_changed',uid))
                    self._event('geometry_changed',(uid,),'motion hypothesis, not verified rigid pose')
                    for sid in [s.surface_id for s in self._surfaces.values() if s.owner_id==uid]:self._surfaces.pop(sid)
                    velocity=tuple(delta/max(.05,self._time-self._observations[old.support_ids[-1]]['timestamp']))
                    uncertainty=.02
            self._entities[uid]=Entity(uid,tuple(center),tuple(size),tuple(map(tuple,points)),tuple(appearance),
                tuple(dict.fromkeys((old.support_ids if old else ())+support))[-64:],
                old.first_seen_step if old else self._step,self._step,
                label=old.label if old else 'unknown',identity_revision=old.identity_revision if old else 1,
                velocity=velocity,uncertainty=uncertainty)
            if not old:self._event('appear',(uid,))
        for uid,e in list(self._entities.items()):
            if uid in seen or e.status=='removed':continue
            values=np.array([f.classify(np.asarray(e.points)) for f in frames])
            cleared=float(np.mean(np.any(values==1,axis=0)&~np.any(values==2,axis=0)))>.7
            count=e.absent_confirmations+1 if cleared else 0
            status='removed' if count>=2 else 'remembered'
            self._entities[uid]=replace(e,visibility='not_currently_observed',status=status,
                                        absent_confirmations=count)
            if status=='removed':
                p=np.asarray(e.position);half=np.asarray(e.size)/2+.02
                self._changes.append(Change(self._step,self._time,tuple(p-half),tuple(p+half),'entity_removed',uid))
                self._event('disappear',(uid,),'positive free-space support')
        return ownership

    def _nearby(self,point,radius=.035):
        cell=np.floor(np.asarray(point)/self.resolution).astype(int);count=int(np.ceil(radius/self.resolution))
        result=[]
        for x in range(-count,count+1):
            for y in range(-count,count+1):
                for z in range(-count,count+1):
                    for uid in self._cells.get(tuple(cell+[x,y,z]),()):
                        patch=self._surfaces.get(uid)
                        if patch and np.linalg.norm(np.asarray(patch.position)-point)<=radius:result.append(patch)
        return result

    def create_part(self,point,parent_id=None):
        with self._lock:
            patches=[s for s in self._nearby(point) if parent_id is None or s.owner_id in (None,parent_id)]
            if not patches:raise ValueError('no_supported_surface_for_part')
            surface=min(patches,key=lambda s:np.linalg.norm(np.asarray(s.position)-point))
            uid=self._next_part;self._next_part+=1
            parent=self._entities.get(parent_id);offset=np.asarray(surface.position)-(parent.position if parent else np.zeros(3))
            self._parts[uid]=Part(uid,parent_id,surface.surface_id,tuple(offset),surface.position,surface.normal,
                surface.support_ids,surface.last_seen_step,surface.uncertainty,'tracked')
            self._refresh_graph_relations()
            self._version+=1;self._event('part_created',(parent_id,) if parent_id else (),str(uid))
            from embodied_cap_harness.world.world_parts import PartHandle
            return PartHandle(self,uid)

    def register_observed_part(self, surface_id, parent_id, expected_revision):
        with self._lock:
            if self._version != expected_revision:
                return None
            surface = self._surfaces.get(surface_id)
            parent = self._entities.get(parent_id)
            if (surface is None or surface.owner_id != parent_id or parent is None
                    or parent.status in ("removed", "ambiguous")):
                return None
            return self.create_part(surface.position, parent_id)

    def _refresh_parts(self):
        for uid,p in list(self._parts.items()):
            parent=self._entities.get(p.parent_id)
            if parent and parent.status in ('removed','ambiguous'):
                self._parts[uid]=replace(p,status='invalid');continue
            predicted=np.asarray(parent.position)+p.local_offset if parent else np.asarray(p.position)
            candidates=[s for s in self._nearby(predicted,.025) if
                (s.surface_id==p.surface_id or s.owner_id in (None,p.parent_id))
                and np.dot(s.normal,p.normal)>np.cos(np.radians(20))]
            if candidates:
                s=min(candidates,key=lambda s:np.linalg.norm(np.asarray(s.position)-predicted))
                self._parts[uid]=replace(p,surface_id=s.surface_id,position=s.position,normal=s.normal,
                    support_ids=s.support_ids,observed_step=s.last_seen_step,uncertainty=s.uncertainty,
                    status='tracked' if s.last_seen_step==self._step else 'remembered',
                    revision=p.revision+int(np.linalg.norm(np.asarray(p.position)-s.position)>.002
                        or np.dot(p.normal,s.normal)<np.cos(.05)))
            else:self._parts[uid]=replace(p,status='unsupported')

    @staticmethod
    def _invalidated(points,frame,snapshot,changes=None):
        invalid=np.zeros(len(points),bool)
        for change in snapshot.changes if changes is None else changes:
            if change.timestamp>frame.timestamp:
                invalid |= np.all(points>=change.low,axis=1)&np.all(points<=change.high,axis=1)
        return invalid

    def query_points(self,points,snapshot=None,max_uncertainty=.02,allow_remembered=True):
        snap=snapshot or self.snapshot();points=np.asarray(points,float).reshape(-1,3);n=len(points)
        changes=snap.changes
        if n and snap.change_index is not None and snap.change_index[0] is snap.changes:
            bounds=snap.change_index[1];low=points.min(axis=0);high=points.max(axis=0)
            relevant=np.all(bounds[:,3:6]>=low,axis=1)&np.all(bounds[:,:3]<=high,axis=1)
            changes=tuple(snap.changes[i] for i in np.flatnonzero(relevant))
        states=np.zeros(n,dtype=np.uint8);knowledge=np.full(n,'unobserved',dtype=object);supports=set()
        uncertainty=[None]*n
        current_ids={f.observation_id for f in snap.current}
        frames={f.observation_id:f for f in snap.keyframes+snap.current};groups=defaultdict(list)
        for frame in frames.values():groups[frame.timestamp].append(frame)
        external=np.zeros(n,bool);conflicted=np.zeros(n,bool);conditions=set()
        for stamp,views in sorted(groups.items(),reverse=True):
            pending=np.flatnonzero(states==0)
            if not len(pending):break
            values=[];valid_support=[]
            for frame in views:
                value,data=frame.measurements(points[pending]);invalid=self._invalidated(points[pending],frame,snap,changes)
                value[invalid]=0
                remembered=frame.observation_id not in current_ids
                if remembered:
                    sigma=.004+self.process_noise*max(0,snap.timestamp-stamp)
                    if sigma>max_uncertainty or not allow_remembered:value[:]=0
                    value[external[pending]|conflicted[pending]]=0
                else:
                    external[pending] |= data['hidden']&~data['self_hit']
                values.append(value);valid_support.append(frame)
            matrix=np.array(values);free=np.any(matrix==1,axis=0);occupied=np.any(matrix==2,axis=0)
            conflict=free&occupied;conflicted[pending[conflict]]=True
            knowledge[pending[conflict]]='conflicted'
            for j,idx in enumerate(pending):
                if conflict[j]:continue
                value=2 if occupied[j] else 1 if free[j] else 0
                if not value:continue
                states[idx]=value
                is_current=any(f.observation_id in current_ids and matrix[k,j]==value for k,f in enumerate(views))
                knowledge[idx]='observed' if is_current else 'remembered'
                uncertainty[idx]=.004+self.process_noise*max(0,snap.timestamp-stamp)
                supports.update(f.observation_id for k,f in enumerate(views) if matrix[k,j]==value)
                if not is_current:conditions.add('no_unobserved_change;uncertainty_within_request')
        missing=tuple(int(i) for i in np.flatnonzero(states==0))
        for idx in missing:
            if knowledge[idx]=='unobserved':
                had_support=any(f.classify(points[idx:idx+1])[0]!=0 for f in snap.keyframes)
                knowledge[idx]='requires_revalidation' if had_support else 'unobserved'
        verdict='violated' if np.any(states==2) else 'insufficient' if missing else 'supported'
        return QueryResult(verdict,tuple(map(int,states)),tuple(knowledge),tuple(sorted(supports)),snap.version,missing,tuple(sorted(conditions)),tuple(uncertainty))

    def resolve_part(self,part_id,snapshot=None,max_uncertainty=.02):
        snap=snapshot or self.snapshot();p=snap.parts.get(part_id)
        if p is None:return dict(verdict='insufficient',reason='unknown_part',world_revision=snap.version)
        sigma=p.uncertainty+self.process_noise*max(0,snap.timestamp-snap.observations[p.support_ids[-1]]['timestamp'])
        parent=snap.entities.get(p.parent_id) if p.parent_id is not None else None
        parent_valid=p.parent_id is None or (parent is not None and parent.status not in ('removed','ambiguous'))
        if parent is not None:
            sigma+=.2*np.linalg.norm(parent.velocity)*max(0,snap.timestamp-snap.observations[p.support_ids[-1]]['timestamp'])
        ok=p.status in ('tracked','remembered') and sigma<=max_uncertainty and parent_valid
        reason=('' if ok else 'part_'+p.status if p.status not in ('tracked','remembered')
            else 'part_parent_invalid' if not parent_valid else 'part_uncertainty_exceeded')
        return dict(verdict='supported' if ok else 'insufficient',reason=reason,
            part=p,uncertainty=sigma,world_revision=snap.version,support_ids=p.support_ids,
            applicability='evaluated_at_snapshot',current_motion_authorized=False,
            dependency=capture_dependency(snap,part_ids=(part_id,),support_ids=p.support_ids).as_dict(),
            max_uncertainty_m=max_uncertainty)

    def resolve_entity(self,entity_id,snapshot=None,max_uncertainty=.03):
        snap=snapshot or self.snapshot();e=snap.entities.get(entity_id)
        if e is None:return dict(verdict='insufficient',reason='unknown_entity',world_revision=snap.version)
        age=max(0,snap.timestamp-snap.observations[e.support_ids[-1]]['timestamp'])
        sigma=e.uncertainty+(self.process_noise+.2*np.linalg.norm(e.velocity))*age
        ok=e.status not in ('removed','ambiguous') and sigma<=max_uncertainty
        return dict(verdict='supported' if ok else 'insufficient',reason='' if ok else 'entity_'+e.status,
                      entity=e,uncertainty=sigma,world_revision=snap.version,support_ids=e.support_ids,
                      applicability='evaluated_at_snapshot',current_motion_authorized=False,
                      dependency=capture_dependency(snap,entity_ids=(entity_id,),support_ids=e.support_ids).as_dict(),
                      max_uncertainty_m=max_uncertainty)

    def read_context(self,query='',snapshot=None):
        snap=snapshot or self.snapshot();words=set(query.lower().split())
        entities=sorted(snap.entities.values(),key=lambda e:-(len(words&set(e.label.lower().split()))))
        summaries=[]
        for e in entities:
            item=asdict(e);item.pop('points');item['shape_ref']='entity_'+str(e.entity_id)
            item['n_points']=len(e.points);item['support_ids']=e.support_ids[-4:];summaries.append(item)
        edges=[dict(type='observed_from',source='entity_'+str(e.entity_id),target=oid)
               for e in entities for oid in e.support_ids[-4:]]
        return dict(world_revision=snap.version,timestamp=snap.timestamp,
            entities=summaries,parts=[asdict(p) for p in snap.parts.values()],
            geometry=dict(surfaces=len(snap.surfaces),coverage_keyframes=len(snap.keyframes)),
            changes=[asdict(c) for c in snap.changes[-20:]],
            semantic_assertions=[asdict(s) for s in snap.semantic_assertions],
              relations=[dict(asdict(r),applicability='historical_hypothesis',current_motion_authorized=False) for r in snap.relations],
              recent_interactions=[dict(asdict(a),applicability='historical_event',current_motion_authorized=False) for a in snap.interactions[-10:]],
            graph_edges=edges+[dict(type='part_of',source='part_'+str(p.part_id),target='entity_'+str(p.parent_id))
                         for p in snap.parts.values() if p.parent_id is not None])

    def writer_token(self):return self._token

    def attach_label(self,token,step,entity_id,label,label_version,current_position,position_tol,
                     identity_revision=None,support_ids=None):
        with self._lock:
            if token is not self._token:raise PermissionError('invalid writer')
            e=self._entities.get(entity_id)
            if e is None or e.status in ('removed','ambiguous') or label_version>self._version:return False
            if identity_revision is not None and identity_revision!=e.identity_revision:return False
            support=tuple(support_ids or e.support_ids[-3:])
            if not support or any(oid not in self._observations for oid in support):return False
            if np.linalg.norm(np.asarray(e.position)-current_position)>position_tol:return False
            self._entities[entity_id]=replace(e,label=str(label));self._version+=1
            self._semantic_assertions.append(SemanticAssertion(len(self._semantic_assertions)+1,entity_id,
                e.identity_revision,str(label),support,self._step))
            self._event('label',(entity_id,),str(label));return True

    def propose_relation(self,kind,subject,object_ref,support_ids):
        """Store a hypothesis. Physical confirmation requires an evaluator."""
        with self._lock:
            references={'entity_'+str(e) for e in self._entities}|{'part_'+str(p) for p in self._parts}
            if subject not in references or object_ref not in references:raise ValueError('unknown relation reference')
            if not support_ids or any(s not in self._observations for s in support_ids):raise ValueError('unsupported relation')
            for index,old in enumerate(self._relations):
                if (old.kind,old.subject,old.object)==(kind,subject,object_ref):
                    relation=replace(old,support_ids=tuple(support_ids),step=self._step)
                    self._relations[index]=relation;self._version+=1;return relation
            relation=Relation(max([0]+[r.relation_id for r in self._relations])+1,kind,subject,object_ref,tuple(support_ids),self._step)
            self._relations.append(relation);self._version+=1;return relation

    def record_interaction(self,node_id,operation,arguments,status,reason,motion_steps):
        with self._lock:
            record=InteractionRecord(len(self._interactions)+1,node_id,operation,
                json.dumps(arguments,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)),
                self._step,status,reason,motion_steps,tuple(f.observation_id for f in self._current))
            self._interactions.append(record);self._version+=1
            if status!='holds':
                self.failure_memory.append(dict(node_id=node_id,operation=operation,reason=reason,
                    step=self._step,place_id=self.current_place_id))
                self.failure_memory=self.failure_memory[-64:]
            self._event('action_result',(),str(record.action_id));return record

    def save(self,directory=None,snapshot=None):
        """Checkpoint references shared keyframe blobs; copy their pool to relocate."""
        self.flush_evidence()
        root=Path(directory or self.evidence_root);root.mkdir(parents=True,exist_ok=True)
        import shutil
        snap=snapshot or self.snapshot();observations=[]
        retained=dict(self._raw)
        retained.update({f.observation_id:f for f in (*snap.keyframes,*snap.current)})
        import os
        shared=(self.evidence_root/'keyframe_blobs') if self.evidence_root else (root.parent/'world_keyframe_blobs')
        shared.mkdir(parents=True,exist_ok=True)
        for oid,meta in snap.observations.items():
            meta=dict(meta)
            if oid not in retained:
                blob=meta.get('blob')
                if blob and self.evidence_root:
                    import os
                    source=self.evidence_root/blob
                    if not source.is_file():raise FileNotFoundError('archived observation missing: '+oid)
                    meta['blob']=os.path.relpath(source,root)
                    meta['image_retained']=True
                else:meta.pop('blob',None);meta['image_retained']=False
                observations.append(meta);continue
            name=hashlib.sha256(oid.encode()).hexdigest()+'.npz'
            relative=os.path.relpath(shared/name,root)
            target=root/relative;target.parent.mkdir(exist_ok=True)
            if not target.exists():
                f=retained[oid];np.savez_compressed(target,depth=f.depth,world_to_pixel=f.world_to_pixel,
                    self_mask=f.self_mask,uncertain_mask=f.uncertain_mask,
                    rgb=f.rgb if f.rgb is not None else np.empty((0,),dtype=np.uint8))
            meta['blob']=relative;observations.append(meta)
        payload=dict(schema='persistent_world_v1',version=snap.version,step=snap.step,timestamp=snap.timestamp,
            resolution=self.resolution,process_noise=self.process_noise,observations=observations,
            surfaces=[],entities=[asdict(e) for e in snap.entities.values()],
            parts=[asdict(p) for p in snap.parts.values()],changes=[asdict(c) for c in snap.changes],
            events=[asdict(e) for e in snap.events],keyframes=[f.observation_id for f in snap.keyframes],
            current=[f.observation_id for f in snap.current])
        payload.update(robot=asdict(snap.robot) if snap.robot else None,
            semantic_assertions=[asdict(x) for x in snap.semantic_assertions],
            relations=[asdict(x) for x in snap.relations],interactions=[asdict(x) for x in snap.interactions])
        payload['memory']=dict(places=[asdict(p) for p in self.places.values()],
            current_place_id=self.current_place_id,observations=self.observation_memory,failures=self.failure_memory)
        payload['target_measurements']=list(self.target_measurements.values())
        payload['semantic_query_history']=self.semantic_query_history
        payload['next_measurement']=self._next_measurement
        payload['episode_records']=dict(rows=self.episode_records.rows,
            invalid=self.episode_records.invalid, rejected=list(self.episode_records.rejected))
        (root/'world_graph.json').write_text(json.dumps(self.world_graph()),encoding='utf8')
        surfaces=list(snap.surfaces.values())
        width=max([1]+[len(oid) for s in surfaces for oid in s.support_ids[-4:]])
        support=np.full((len(surfaces),4),'',dtype=f'<U{width}')
        for i,s in enumerate(surfaces):
            ids=s.support_ids[-4:];support[i,:len(ids)]=ids
        np.savez_compressed(root/'geometry.npz',ids=np.array([s.surface_id for s in surfaces],dtype=np.int64),
            points=np.asarray([s.position for s in surfaces],dtype=np.float64).reshape(-1,3),
            normals=np.asarray([s.normal for s in surfaces],dtype=np.float64).reshape(-1,3),
            weights=np.array([s.weight for s in surfaces]),steps=np.array([s.last_seen_step for s in surfaces]),
            owners=np.array([-1 if s.owner_id is None else s.owner_id for s in surfaces],dtype=np.int64),
            uncertainty=np.array([s.uncertainty for s in surfaces]),support_ids=support)
        payload['geometry_blob']='geometry.npz'
        temporary=root/'world.json.tmp';temporary.write_text(json.dumps(payload),encoding='utf8')
        temporary.replace(root/'world.json')
        return root/'world.json'

    @classmethod
    def load(cls,directory):
        root=Path(directory);data=json.loads((root/'world.json').read_text(encoding='utf8'))
        if data['schema']!='persistent_world_v1':raise ValueError('unknown world schema')
        world=cls(root,data['resolution'],data['process_noise'])
        data['keyframes']=data['keyframes'][-world.max_keyframes:]
        world._version=data['version'];world._step=data['step'];world._time=data['timestamp']
        for meta in data['observations']:world._observations[meta['observation_id']]=MappingProxyType(meta)
        frames={}
        for oid in set(data['keyframes']+data['current']):
            meta=world._observations[oid]
            with np.load(root/meta['blob'],allow_pickle=False) as a:
                frames[oid]=Observation(oid,meta['camera_id'],meta['step'],meta['timestamp'],a['depth'],
                    a['world_to_pixel'],a['self_mask'],a['uncertain_mask'],a['rgb'] if a['rgb'].size else None,
                    meta['calibration_revision'])
        def freeze(value):
            if isinstance(value,list):return tuple(freeze(x) for x in value)
            return value
        if data.get('geometry_blob'):
            with np.load(root/data['geometry_blob'],allow_pickle=False) as g:
                g={key:g[key] for key in g.files}
                for i,uid in enumerate(g['ids']):
                    world._surfaces[int(uid)]=Surface(int(uid),tuple(g['points'][i]),tuple(g['normals'][i]),
                        int(g['weights'][i]),tuple(x for x in g['support_ids'][i] if x),int(g['steps'][i]),
                        float(g['uncertainty'][i]),None if g['owners'][i]<0 else int(g['owners'][i]))
        for key,kind,target,idfield in [('surfaces',Surface,world._surfaces,'surface_id'),
                ('entities',Entity,world._entities,'entity_id'),('parts',Part,world._parts,'part_id')]:
            for row in data[key]:target[row[idfield]]=kind(**{k:freeze(v) for k,v in row.items()})
        world._changes=[Change(**{k:freeze(v) for k,v in r.items()}) for r in data['changes']]
        world._events=[Event(**{k:freeze(v) for k,v in r.items()}) for r in data['events']]
        world._robot=RobotRecord(**{k:freeze(v) for k,v in data['robot'].items()}) if data.get('robot') else None
        world._semantic_assertions=[SemanticAssertion(**{k:freeze(v) for k,v in r.items()}) for r in data.get('semantic_assertions',[])]
        world._relations=[Relation(**{k:freeze(v) for k,v in r.items()}) for r in data.get('relations',[])]
        world._interactions=[InteractionRecord(**{k:freeze(v) for k,v in r.items()}) for r in data.get('interactions',[])]
        from embodied_cap_harness.world.world_memory import PlaceRecord
        memory=data.get('memory',{})
        world.places={p['place_id']:PlaceRecord(**{k:freeze(v) for k,v in p.items()}) for p in memory.get('places',[])}
        world.current_place_id=memory.get('current_place_id')
        world.observation_memory=memory.get('observations',[]);world.failure_memory=memory.get('failures',[])
        world.target_measurements={r['target_ref']:r for r in data.get('target_measurements',[])}
        world.semantic_query_history=data.get('semantic_query_history',[])
        world._next_measurement=data.get('next_measurement',0)
        episode=data.get('episode_records',{})
        world.episode_records.rows=episode.get('rows',[])
        world.episode_records.invalid={int(k):v for k,v in episode.get('invalid',{}).items()}
        world.episode_records.rejected=set(episode.get('rejected',[]))
        world._keyframes={oid:frames[oid] for oid in data['keyframes']};world._current=tuple(frames[oid] for oid in data['current'])
        for s in world._surfaces.values():world._cells[tuple(np.floor(np.asarray(s.position)/world.resolution).astype(int))].append(s.surface_id)
        world._next_surface=max(world._surfaces,default=0)+1;world._next_entity=max(world._entities,default=0)+1;world._next_part=max(world._parts,default=0)+1
        return world

