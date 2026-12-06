"""Flat semantic records and ID-only edges, independent of point samples."""
from dataclasses import dataclass,asdict
import numpy as np

@dataclass(frozen=True)
class PlaceRecord:
    place_id:str
    position:tuple
    first_seen_step:int
    last_seen_step:int
    visit_count:int=1
    summary:str=''

class WorldMemory:
    def _init_memory(self):
        self.places={};self.current_place_id=None;self._place_visits=[]
        self.observation_memory=[];self.failure_memory=[]

    def _refresh_graph_relations(self):
        from embodied_cap_harness.world.world_types import Relation
        from dataclasses import replace
        structural={'PART_OF','LOCATED_NEAR'}
        previous={(r.kind,r.subject,r.object):r for r in self._relations if r.kind in structural}
        relations=[r for r in self._relations if r.kind not in structural]
        next_id=max([0]+[r.relation_id for r in self._relations])+1
        def put(kind,source,destination,support,status):
            nonlocal next_id
            old=previous.get((kind,source,destination))
            if old:relations.append(replace(old,support_ids=tuple(support),step=self._step,status=status))
            else:
                relations.append(Relation(next_id,kind,source,destination,tuple(support),self._step,status));next_id+=1
        for p in self._parts.values():
            if p.parent_id in self._entities:
                put('PART_OF','part_'+str(p.part_id),'entity_'+str(p.parent_id),p.support_ids,
                    'supported' if p.status in {'tracked','remembered'} else 'requires_revalidation')
        for e in self._entities.values():
            if e.status=='removed' or not self.places:continue
            place=min(self.places.values(),key=lambda p:np.linalg.norm(np.asarray(p.position)-e.position))
            if np.linalg.norm(np.asarray(place.position)-e.position)<2.:
                put('LOCATED_NEAR','entity_'+str(e.entity_id),place.place_id,e.support_ids,'geometric_proximity')
        self._relations=relations

    def _remember_observation(self,frames):
        frame=frames[0];inverse=np.linalg.inv(frame.world_to_pixel)
        camera_position=tuple(inverse[:3,3])
        position=camera_position
        if self._robot:
            for key,value,shape in self._robot.values:
                if key=='robot0_base_pos':position=tuple(value[:3]);break
        candidates=[p for p in self.places.values() if np.linalg.norm(np.asarray(p.position)-position)<.5]
        if candidates:
            place=min(candidates,key=lambda p:np.linalg.norm(np.asarray(p.position)-position))
            from dataclasses import replace
            place=replace(place,last_seen_step=self._step,
                visit_count=place.visit_count+int(self.current_place_id!=place.place_id))
        else:place=PlaceRecord('place-'+str(len(self.places)+1),position,self._step,self._step)
        self.places[place.place_id]=place;self.current_place_id=place.place_id
        self.observation_memory.append(dict(step=self._step,place_id=place.place_id,
            views=[dict(observation_id=f.observation_id,camera_id=f.camera_id,
                camera_position=np.linalg.inv(f.world_to_pixel)[:3,3].tolist(),
                optical_axis=(np.linalg.inv(f.world_to_pixel)[:3,:3]@np.array([0.,0.,1.])).tolist()) for f in frames]))
        self.observation_memory=self.observation_memory[-128:]

    def world_graph(self):
        """Current nodes/edges; relationships never carry object pointers."""
        from dataclasses import asdict
        snap=self.snapshot()
        edges=[dict(type=r.kind,src=r.subject,dst=r.object,status=r.status,step=r.step,
            evidence_ids=list(r.support_ids)) for r in snap.relations]
        return dict(version=snap.version,places=[asdict(p) for p in self.places.values()],
            entities=[dict(id='entity_'+str(e.entity_id),entity_id=e.entity_id,category=e.label,
                position=e.position,size=e.size,status=e.status,visibility=e.visibility,
                identity_revision=e.identity_revision,last_seen_step=e.last_seen_step) for e in snap.entities.values()],
            parts=[dict(asdict(p),id='part_'+str(p.part_id)) for p in snap.parts.values()],edges=edges,
            observation_memory=list(self.observation_memory),failure_memory=list(self.failure_memory),
            geometry=dict(kind='downsampled_surface_cells',count=len(snap.surfaces),resolution=self.resolution))

    def record_navigable(self,source,destination,support_ids):
        """Requires an explicit checked-path caller; proximity is not navigability."""
        if source not in self.places or destination not in self.places:raise ValueError('unknown place')
        if not support_ids or any(x not in self._observations for x in support_ids):raise ValueError('missing path evidence')
        from embodied_cap_harness.world.world_types import Relation
        for r in self._relations:
            if r.kind=='NAVIGABLE_TO' and {r.subject,r.object}=={source,destination}:return r
        r=Relation(max([0]+[r.relation_id for r in self._relations])+1,'NAVIGABLE_TO',source,destination,tuple(support_ids),self._step,'requires_live_path_revalidation')
        self._relations.append(r);self._version+=1;return r

    def memory_readout(self):
        graph=self.world_graph()
        graph['entities']=sorted(graph['entities'],key=lambda e:e['last_seen_step'],reverse=True)[:16]
        ids={e['id'] for e in graph['entities']}|{p['id'] for p in graph['parts']}|{p['place_id'] for p in graph['places']}
        graph['edges']=[e for e in graph['edges'] if e['src'] in ids and e['dst'] in ids][-48:]
        graph['observation_memory']=graph['observation_memory'][-8:]
        graph['failure_memory']=graph['failure_memory'][-8:]
        graph['targets']=[{key:r[key] for key in ('target_ref','query','position','normal','uncertainty_m','observation_id','step','association')}
            for r in list(self.target_measurements.values())[-16:]]
        return graph
